"""统一四层脱敏与双向还原引擎（Core Orchestrator）。

串联：
1. 第 1 层：确定性校验位规则（cn_rules）
2. 第 2 层：企业私有客户/项目词库（watchlist）
3. 第 3 层：可插拔本地中文语境 NER / GLiNER / Local Small LLM（cn_ner）
4. 第 4 层：会话记忆锁死回扫 + 纯内存金库 + Fail-Closed 熔断守卫（vault）
"""
from __future__ import annotations

import copy
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .cn_ner import (
    detect_builtin_cn_ner,
    detect_via_gliner_http,
    detect_via_local_llm,
)
from .cn_rules import EntitySpan, detect_rule_entities
from .config import GatewaySettings
from .media_redactor import extract_pdf_pages, sanitize_image_data_uri
from .onnx_ner import OnnxFinPIINer, discover_default_model_dir
from .vault import PLACEHOLDER_RE, SessionVault, VaultManager
from .watchlist import EnterpriseWatchlist

# 优先级：确定性规则 & 企业词库 > 微调 ONNX 中文金融小模型 > 内置语境 NER > 外部小模型
_SOURCE_PRIORITY = {
    "watchlist": 5,
    "rule": 4,
    "onnx_macbert": 3,
    "ner": 2,
    "gliner": 2,
    "local_llm": 1,
    "session_mem": 4,
}

PLACEHOLDER_SYSTEM_HINT = (
    "[Privacy Gateway Notice] Tokens formatted like <<TYPE_1.xxxx>> are anonymized privacy placeholders. "
    "Keep every placeholder character-for-character intact in your answer (do not translate, alter brackets, or drop suffixes)."
)


class FailClosedError(RuntimeError):
    """本地脱敏引擎不可用时触发 Fail-Closed 硬拦截，严禁放行明文至公网。"""


@dataclass
class MaskResult:
    masked_text: str
    entities: list[dict[str, Any]] = field(default_factory=list)
    counts_by_label: dict[str, int] = field(default_factory=dict)
    latency_ms: float = 0.0
    engines_used: list[str] = field(default_factory=list)


def _priority_of(source: str) -> int:
    prefix = source.split(":")[0]
    return _SOURCE_PRIORITY.get(prefix, 1)


def _resolve_overlaps(spans: list[EntitySpan], existing_placeholders: list[tuple[int, int]]) -> list[EntitySpan]:
    """合并与消解重叠区间：避开已有占位符，长区间优先、高优先级来源优先。"""
    def hits_existing(s: int, e: int) -> bool:
        return any(not (e <= ps or s >= pe) for ps, pe in existing_placeholders)

    valid = [sp for sp in spans if sp.end > sp.start and not hits_existing(sp.start, sp.end)]
    # 排序：先按区间长度降序、再按来源优先级降序、再按起始位置升序
    valid.sort(key=lambda sp: (-(sp.end - sp.start), -_priority_of(sp.source), sp.start))

    chosen: list[EntitySpan] = []
    for cand in valid:
        if any(not (cand.end <= c.start or cand.start >= c.end) for c in chosen):
            continue
        chosen.append(cand)
    chosen.sort(key=lambda sp: sp.start)
    return chosen


class FinPIIEngine:
    """四层双向脱敏主引擎。"""

    def __init__(
        self,
        settings: GatewaySettings,
        watchlist: EnterpriseWatchlist,
        vault_manager: VaultManager,
    ) -> None:
        self.settings = settings
        self.watchlist = watchlist
        self.vault_manager = vault_manager
        model_dir = settings.onnx_model_dir or discover_default_model_dir()
        self.onnx_ner: OnnxFinPIINer | None = (
            OnnxFinPIINer(model_dir, min_confidence=settings.onnx_min_confidence)
            if model_dir
            else None
        )

    def onnx_info(self) -> dict[str, Any]:
        if self.onnx_ner is None:
            return {"available": False, "loaded": False, "size_mb": 0.0}
        return self.onnx_ner.info()

    def _collect_spans(self, text: str, vault: SessionVault) -> tuple[list[EntitySpan], list[str]]:
        spans: list[EntitySpan] = []
        engines: list[str] = []

        # Layer 1: 中国金融数学校验与格式规则
        spans.extend(detect_rule_entities(text, mask_amounts=self.settings.mask_amounts))
        engines.append("L1:cn_rules")

        # Layer 2: 企业私有客户词库
        wl_spans = self.watchlist.detect(text)
        if not self.settings.mask_organizations:
            wl_spans = [s for s in wl_spans if s.label != "CORP"]
        spans.extend(wl_spans)
        engines.append("L2:watchlist")

        # Layer 3A: 内置零依赖中文金融语境 NER
        spans.extend(detect_builtin_cn_ner(text, mask_organizations=self.settings.mask_organizations))
        engines.append("L3A:cn_builtin_ner")

        # Layer 3B-ONNX: 微调中国金融 PII 轻量小模型 (FinPII-MacBERT-CN INT8 ONNX, ~103MB 纯CPU)
        wants_onnx = self.settings.ner_backend in ("auto", "onnx_macbert", "hybrid")
        if wants_onnx:
            if self.onnx_ner and self.onnx_ner.is_available():
                try:
                    spans.extend(self.onnx_ner.detect(text, mask_organizations=self.settings.mask_organizations))
                    engines.append("L3B:onnx_macbert_int8")
                except Exception as exc:
                    if self.settings.fail_closed and self.settings.ner_backend == "onnx_macbert":
                        raise FailClosedError(f"本地 ONNX 金融小模型推理异常（Fail-Closed 已阻断出网）：{exc}") from exc
            elif self.settings.ner_backend == "onnx_macbert" and self.settings.fail_closed:
                raise FailClosedError("已指定 onnx_macbert 强制模式，但本地未找到 model_int8.onnx 模型文件（Fail-Closed 已阻断出网）")

        # Layer 3B-HTTP: 可选 GLiNER HTTP 守护进程
        if self.settings.ner_backend in ("gliner_http", "hybrid"):
            try:
                spans.extend(detect_via_gliner_http(text, self.settings))
                engines.append("L3B:gliner_http")
            except Exception as exc:
                if self.settings.fail_closed and self.settings.ner_backend == "gliner_http":
                    raise FailClosedError(f"本地 GLiNER 脱敏服务不可用（Fail-Closed 已阻断出网）：{exc}") from exc

        # Layer 3C: 可选本地轻量 LLM（如 Ollama qwen3:1.7b / 4b）深度语义兜底
        if self.settings.local_llm_enabled or self.settings.ner_backend in ("local_llm", "hybrid"):
            if self.settings.local_llm_enabled or self.settings.ner_backend == "local_llm":
                try:
                    spans.extend(detect_via_local_llm(text, self.settings))
                    engines.append(f"L3C:local_llm({self.settings.local_llm_model})")
                except Exception as exc:
                    if self.settings.fail_closed and self.settings.ner_backend == "local_llm":
                        raise FailClosedError(
                            f"本地语义小模型 ({self.settings.local_llm_model}) 不可用（Fail-Closed 已阻断出网）：{exc}"
                        ) from exc

        # Layer 4: 会话记忆回扫（“一处识别，全会话锁死”）
        for known_val, known_ph in vault.known_values_sorted():
            rec = vault.ph_to_rec.get(known_ph)
            if not rec:
                continue
            for m in re.finditer(re.escape(known_val), text):
                spans.append(
                    EntitySpan(
                        start=m.start(),
                        end=m.end(),
                        text=m.group(0),
                        label=rec.label,
                        source="session_mem",
                        score=1.0,
                        canonical=rec.canonical_key,
                    )
                )
        engines.append("L4:session_memory")
        return spans, engines

    def mask_text(self, text: str, vault: SessionVault) -> MaskResult:
        t0 = time.perf_counter()
        if not text:
            return MaskResult(masked_text="", latency_ms=0.0)

        # 已存在的占位符区间绝不重复打码
        existing_ph = [(m.start(), m.end()) for m in PLACEHOLDER_RE.finditer(text)]
        raw_spans, engines = self._collect_spans(text, vault)
        chosen = _resolve_overlaps(raw_spans, existing_ph)

        parts: list[str] = []
        cursor = 0
        entities_log: list[dict[str, Any]] = []
        counts: dict[str, int] = {}

        for sp in chosen:
            # 保护 Markdown 表格竖线，绝不跨 `|` 替换
            if "|" in sp.text:
                continue
            parts.append(text[cursor:sp.start])
            ph = vault.get_or_create_placeholder(
                original=sp.text,
                label=sp.label,
                source=sp.source,
                canonical=sp.canonical,
            )
            parts.append(ph)
            cursor = sp.end
            counts[sp.label] = counts.get(sp.label, 0) + 1
            entities_log.append(
                {
                    "text": sp.text,
                    "placeholder": ph,
                    "label": sp.label,
                    "source": sp.source,
                    "start": sp.start,
                    "end": sp.end,
                }
            )

        parts.append(text[cursor:])
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return MaskResult(
            masked_text="".join(parts),
            entities=entities_log,
            counts_by_label=counts,
            latency_ms=latency_ms,
            engines_used=engines,
        )

    def unmask_text(self, text: str, vault: SessionVault) -> str:
        if not text:
            return text
        return PLACEHOLDER_RE.sub(lambda m: vault.resolve(m.group(0)) or m.group(0), text)

    def mask_messages(
        self,
        messages: list[dict[str, Any]],
        vault: SessionVault,
    ) -> tuple[list[dict[str, Any]], dict[str, int], int, float, list[dict[str, Any]]]:
        """对完整 OpenAI Chat Completions `messages` 数组执行双向一致性脱敏。

        支持：
        - 普通字符串 `content`
        - 多模态数组 `content: [{"type":"text",...}, {"type":"image_url",...}]`（自动清 EXIF）
        - `tool_calls` 参数与 `tool` 角色返回内容
        - 自动注入 1 行占位符原样保留提示（防止云端模型改写尖括号格式）
        """
        t0 = time.perf_counter()
        masked_msgs = copy.deepcopy(messages)
        total_counts: dict[str, int] = {}
        total_entities = 0
        all_entities: list[dict[str, Any]] = []

        for msg in masked_msgs:
            content = msg.get("content")
            if isinstance(content, str) and content:
                res = self.mask_text(content, vault)
                msg["content"] = res.masked_text
                for k, c in res.counts_by_label.items():
                    total_counts[k] = total_counts.get(k, 0) + c
                total_entities += len(res.entities)
                all_entities.extend(res.entities)
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type")
                    if ptype == "text" and isinstance(part.get("text"), str):
                        res = self.mask_text(part["text"], vault)
                        part["text"] = res.masked_text
                        for k, c in res.counts_by_label.items():
                            total_counts[k] = total_counts.get(k, 0) + c
                        total_entities += len(res.entities)
                        all_entities.extend(res.entities)
                    elif ptype == "image_url":
                        img_obj = part.get("image_url")
                        if isinstance(img_obj, dict) and isinstance(img_obj.get("url"), str):
                            if img_obj["url"].startswith("data:image/"):
                                img_obj["url"] = sanitize_image_data_uri(img_obj["url"])

            # 若历史消息含 reasoning_content 或 tool_calls，同样脱敏防漏
            if isinstance(msg.get("reasoning_content"), str) and msg["reasoning_content"]:
                res = self.mask_text(msg["reasoning_content"], vault)
                msg["reasoning_content"] = res.masked_text

            if isinstance(msg.get("tool_calls"), list):
                for tc in msg["tool_calls"]:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                        res = self.mask_text(fn["arguments"], vault)
                        fn["arguments"] = res.masked_text

        # 若确实发生了脱敏且开启提示注入，附加 1 行不打扰业务语义的系统指令
        if total_entities > 0 and self.settings.inject_placeholder_hint:
            has_sys = any(m.get("role") == "system" for m in masked_msgs)
            if has_sys:
                for m in masked_msgs:
                    if m.get("role") == "system" and isinstance(m.get("content"), str):
                        if PLACEHOLDER_SYSTEM_HINT not in m["content"]:
                            m["content"] = m["content"].rstrip() + "\n\n" + PLACEHOLDER_SYSTEM_HINT
                        break
            else:
                masked_msgs.insert(0, {"role": "system", "content": PLACEHOLDER_SYSTEM_HINT})

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return masked_msgs, total_counts, total_entities, latency_ms, all_entities

    def mask_pdf_bytes(self, pdf_bytes: bytes, session_id: str | None = None, max_pages: int = 100) -> dict[str, Any]:
        """全页 PDF 解析与逐页脱敏（突破原版仅前 2 页硬编码限制）。"""
        sid = session_id or f"pdf-{int(time.time())}"
        vault = self.vault_manager.get_or_create(sid)
        raw_pages = extract_pdf_pages(pdf_bytes, max_pages=max_pages)
        out_pages: list[dict[str, Any]] = []
        total_counts: dict[str, int] = {}
        total_entities = 0
        for p in raw_pages:
            res = self.mask_text(p["text"], vault)
            for k, c in res.counts_by_label.items():
                total_counts[k] = total_counts.get(k, 0) + c
            total_entities += len(res.entities)
            out_pages.append(
                {
                    "page": p["page"],
                    "masked_text": res.masked_text,
                    "entities_found": len(res.entities),
                    "counts_by_label": res.counts_by_label,
                }
            )
        return {
            "session_id": sid,
            "pages_processed": len(out_pages),
            "total_entities_masked": total_entities,
            "counts_by_label": total_counts,
            "pages": out_pages,
            "vault_summary": vault.mapping_summary(reveal=False),
        }
