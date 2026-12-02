"""第 3B 层：原生纯 CPU ONNX Runtime 中文金融 PII 轻量小模型引擎（FinPII-MacBERT-CN）。

核心优势：
- 基于 Apache-2.0 开源底座 `hfl/chinese-macbert-base` (102M) 经中国金融口语/反绕过语料微调 + INT8 动态量化；
- 推理期**零 PyTorch、零 Transformers 依赖**（仅需 ~25MB 的 `onnxruntime` + `tokenizers` + `numpy`）；
- 模型磁盘体积 ~103 MB，常驻内存 ~260 MB，普通办公电脑纯 CPU 单次推理仅需 20~60 ms；
- 采用滑动窗口分段（window=220, stride=180），支持任意长度授信报告/尽调纪要无截断扫描；
- 确定性字符级 BIO 解码，绝不产生生成式小模型的幻觉、截断或非法 JSON 风险。
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .cn_ner import _EN_IGNORE, _NON_ENTITY_MACRO_TERMS
from .cn_rules import EntitySpan

# 模型标签到统一网关占位符标签的映射
_MODEL_TO_GATEWAY_LABEL = {
    "PERSON": "PERSON",
    "CORP": "CORP",
    "ADDRESS": "ADDRESS",
    "PROJECT": "PROJECT",
    "CONTACT": "PHONE",
    "ID_ACCT": "BANK_ACCOUNT",
}

# 泛指词/技术词兜底保护，避免小模型极端边界误杀
_GENERIC_ALLOWLIST = {
    "微信", "电话", "手机", "邮箱", "客户", "借款人", "担保人", "保证人", "实控人", "实际控制人",
    "法定代表人", "法人代表", "客户经理", "财务总监", "项目经理", "风控部", "合规部", "审批会",
    "贷审会", "不动产中心", "甲公司", "乙公司", "乙银行", "某国有大行", "某上市公司", "某民营企业",
    "购贷", "并购贷", "贷款", "项目", "计划", "方案", "资产包", "专项债", "并购案",
    "SQL", "SELECT", "JSON", "API", "HTTP", "HTTPS", "FastAPI", "PostgreSQL", "Docker", "Cherry Studio",
}


def discover_default_model_dir() -> Path | None:
    """自动搜寻本地已就绪的 INT8 ONNX 小模型目录。"""
    candidates: list[Path] = []
    env_dir = os.getenv("FINPII_ONNX_MODEL_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    pkg_root = Path(__file__).resolve().parent.parent.parent
    candidates.extend(
        [
            pkg_root / "models" / "finpii_macbert_cn_int8",
            pkg_root.parent / "models" / "finpii_macbert_cn_int8",
            Path.cwd() / "models" / "finpii_macbert_cn_int8",
        ]
    )
    for d in candidates:
        if (d / "model_int8.onnx").exists() and (d / "tokenizer.json").exists():
            return d
    return None


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class OnnxFinPIINer:
    """线程安全的纯 CPU INT8 ONNX 中文金融实体识别器（支持滑窗长文本）。"""

    def __init__(self, model_dir: str | Path, min_confidence: float = 0.55) -> None:
        self.model_dir = Path(model_dir)
        self.min_confidence = min_confidence
        self._lock = threading.RLock()
        self._session: ort.InferenceSession | None = None
        self._tokenizer: Tokenizer | None = None
        self._id2label: dict[int, str] = {}
        self._max_len: int = 256
        self._meta: dict[str, Any] = {}

    def is_available(self) -> bool:
        return (self.model_dir / "model_int8.onnx").exists() and (self.model_dir / "tokenizer.json").exists()

    def _ensure_loaded(self) -> None:
        if self._session is not None:
            return
        with self._lock:
            if self._session is not None:
                return
            onnx_path = self.model_dir / "model_int8.onnx"
            tok_path = self.model_dir / "tokenizer.json"
            lbl_path = self.model_dir / "label_map.json"
            if not onnx_path.exists() or not tok_path.exists():
                raise FileNotFoundError(f"ONNX 模型文件缺失：{self.model_dir}")

            lbl_data = json.loads(lbl_path.read_text(encoding="utf-8"))
            self._id2label = {int(k): v for k, v in lbl_data["id2label"].items()}
            self._max_len = int(lbl_data.get("max_len", 256))

            metrics_path = self.model_dir / "train_metrics.json"
            if metrics_path.exists():
                self._meta = json.loads(metrics_path.read_text(encoding="utf-8"))

            self._tokenizer = Tokenizer.from_file(str(tok_path))
            self._tokenizer.enable_truncation(max_length=self._max_len)

            sess_opts = ort.SessionOptions()
            # 限制单次推理线程数为 2，避免占满普通办公电脑或 2C 服务器 CPU
            sess_opts.intra_op_num_threads = max(1, min(4, int(os.getenv("FINPII_ONNX_THREADS", "2"))))
            sess_opts.inter_op_num_threads = 1
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                str(onnx_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )

    def info(self) -> dict[str, Any]:
        avail = self.is_available()
        size_mb = round((self.model_dir / "model_int8.onnx").stat().st_size / 1e6, 1) if avail else 0.0
        return {
            "available": avail,
            "loaded": self._session is not None,
            "model_dir": str(self.model_dir),
            "size_mb": size_mb,
            "base_model": self._meta.get("base_model", "hfl/chinese-macbert-base"),
            "int8_val_f1": self._meta.get("int8_onnx_val", {}).get("f1"),
        }

    def _predict_chunk(self, chunk: str, base_offset: int, mask_organizations: bool) -> list[EntitySpan]:
        assert self._session is not None and self._tokenizer is not None
        enc = self._tokenizer.encode(chunk)
        input_ids = np.array([enc.ids], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask], dtype=np.int64)
        token_type_ids = np.array([enc.type_ids], dtype=np.int64)

        logits = self._session.run(
            ["logits"],
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            },
        )[0][0]

        probs = _softmax(logits)
        pred_ids = np.argmax(logits, axis=-1).tolist()
        offsets = enc.offsets

        spans: list[EntitySpan] = []
        cur_label: str | None = None
        cur_start = -1
        cur_end = -1
        cur_scores: list[float] = []

        def flush_cur() -> None:
            nonlocal cur_label, cur_start, cur_end, cur_scores
            if cur_label is None:
                return
            avg_score = sum(cur_scores) / max(1, len(cur_scores))
            if avg_score >= self.min_confidence and cur_end > cur_start:
                val = chunk[cur_start:cur_end].strip()
                min_len = 3 if cur_label in ("PROJECT", "ADDRESS") else 2
                # 同步微调首尾空白坐标
                if (
                    len(val) >= min_len
                    and val not in _GENERIC_ALLOWLIST
                    and val not in _NON_ENTITY_MACRO_TERMS
                    and val not in _EN_IGNORE
                ):
                    gw_label = _MODEL_TO_GATEWAY_LABEL.get(cur_label, cur_label)
                    if gw_label == "CORP" and not mask_organizations:
                        pass
                    else:
                        lead = len(chunk[cur_start:cur_end]) - len(chunk[cur_start:cur_end].lstrip())
                        s_abs = base_offset + cur_start + lead
                        e_abs = s_abs + len(val)
                        spans.append(
                            EntitySpan(
                                start=s_abs,
                                end=e_abs,
                                text=val,
                                label=gw_label,
                                source=f"onnx_macbert:{cur_label}",
                                score=round(float(avg_score), 4),
                            )
                        )
            cur_label = None
            cur_start = -1
            cur_end = -1
            cur_scores = []

        for idx, ((os_, oe_), pid) in enumerate(zip(offsets, pred_ids)):
            if os_ == 0 and oe_ == 0:
                flush_cur()
                continue
            tag = self._id2label.get(int(pid), "O")
            conf = float(probs[idx, int(pid)])
            if tag == "O":
                flush_cur()
            elif tag.startswith("B-"):
                flush_cur()
                cur_label = tag[2:]
                cur_start = os_
                cur_end = oe_
                cur_scores = [conf]
            elif tag.startswith("I-"):
                lbl = tag[2:]
                if cur_label == lbl:
                    cur_end = oe_
                    cur_scores.append(conf)
                else:
                    flush_cur()
                    cur_label = lbl
                    cur_start = os_
                    cur_end = oe_
                    cur_scores = [conf]
        flush_cur()
        return spans

    def detect(self, text: str, mask_organizations: bool = True) -> list[EntitySpan]:
        if not text or not text.strip():
            return []
        self._ensure_loaded()
        window = 220
        stride = 180
        if len(text) <= window:
            return self._predict_chunk(text, 0, mask_organizations)

        all_spans: list[EntitySpan] = []
        pos = 0
        while pos < len(text):
            chunk = text[pos:pos + window]
            all_spans.extend(self._predict_chunk(chunk, pos, mask_organizations))
            if pos + window >= len(text):
                break
            pos += stride
        # 去重相同 (start, end, label) 区间
        dedup: dict[tuple[int, int, str], EntitySpan] = {}
        for sp in all_spans:
            key = (sp.start, sp.end, sp.label)
            if key not in dedup or sp.score > dedup[key].score:
                dedup[key] = sp
        return list(dedup.values())
