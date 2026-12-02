"""第 4 层：会话隔离内存金库（Session Vault）与合规审计台账。

相比原版 `pii-mask` 将真实 PII 明文写入 `<session-id>.pii-mask.json` 磁盘文件，
本金库坚持三项企业安全准则：
1. 纯内存驻留（Zero-Plaintext-Disk），支持按会话 TTL 自动过期焚毁与一键手动全量焚毁；
2. 面向 Cherry Studio / ChatBox 等无状态 OpenAI 客户端，基于首轮消息指纹自动复用同一会话金库，
   确保多轮对话中同一客户/姓名/账号始终映射到完全一致的占位符 `<<LABEL_N.xxxx>>`；
3. 审计日志只记录实体类别、脱敏数量、掩码预览与耗时，不记录敏感原文全量快照（可选预览脱敏打星）。
"""
from __future__ import annotations

import collections
import hashlib
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any

PLACEHOLDER_RE = re.compile(r"<<([A-Z_]+)_(\d+)(?:-(\d+))?\.([a-z0-9]{4})>>")


def _preview_redact(raw: str) -> str:
    """审计日志里的半打码摘要（例如 周明远 -> 周*远，13812345678 -> 138****5678）。"""
    s = raw.strip()
    if len(s) <= 2:
        return s[0] + "*" if s else "*"
    if len(s) <= 5:
        return s[0] + "*" * (len(s) - 2) + s[-1]
    return s[:3] + "****" + s[-4:]


@dataclass
class VaultRecord:
    placeholder: str
    original: str
    label: str
    source: str
    canonical_key: str
    hits: int = 1


@dataclass
class SessionVault:
    session_id: str
    tag: str
    created_at: float = field(default_factory=time.time)
    last_used_at: float = field(default_factory=time.time)
    # normalized exact value -> placeholder
    val_to_ph: dict[str, str] = field(default_factory=dict)
    # placeholder -> VaultRecord
    ph_to_rec: dict[str, VaultRecord] = field(default_factory=dict)
    # (label, canonical_lower) -> base index N
    canonical_to_idx: dict[tuple[str, str], int] = field(default_factory=dict)
    # label -> next counter
    counters: dict[str, int] = field(default_factory=dict)
    # (label, idx) -> variant counter
    variants: dict[tuple[str, int], int] = field(default_factory=dict)

    def touch(self) -> None:
        self.last_used_at = time.time()

    def get_or_create_placeholder(
        self,
        original: str,
        label: str,
        source: str,
        canonical: str | None = None,
    ) -> str:
        self.touch()
        exact_key = original.strip()
        if exact_key in self.val_to_ph:
            ph = self.val_to_ph[exact_key]
            self.ph_to_rec[ph].hits += 1
            return ph

        canon_key = (canonical or exact_key).strip().lower()
        pair = (label, canon_key)
        if pair in self.canonical_to_idx:
            base_idx = self.canonical_to_idx[pair]
            var_num = self.variants.get((label, base_idx), 1) + 1
            self.variants[(label, base_idx)] = var_num
            ph = f"<<{label}_{base_idx}-{var_num}.{self.tag}>>"
        else:
            next_idx = self.counters.get(label, 0) + 1
            self.counters[label] = next_idx
            self.canonical_to_idx[pair] = next_idx
            self.variants[(label, next_idx)] = 1
            ph = f"<<{label}_{next_idx}.{self.tag}>>"

        self.val_to_ph[exact_key] = ph
        self.ph_to_rec[ph] = VaultRecord(
            placeholder=ph,
            original=exact_key,
            label=label,
            source=source,
            canonical_key=canon_key,
        )
        return ph

    def resolve(self, placeholder: str) -> str | None:
        self.touch()
        rec = self.ph_to_rec.get(placeholder)
        return rec.original if rec else None

    def known_values_sorted(self) -> list[tuple[str, str]]:
        """返回会话内已捕获过的所有敏感词（最长词优先），用于‘一处识别全会话锁死’回扫。"""
        items = [(val, ph) for val, ph in self.val_to_ph.items() if len(val) >= 2]
        items.sort(key=lambda kv: len(kv[0]), reverse=True)
        return items

    def mapping_summary(self, reveal: bool = False) -> list[dict[str, Any]]:
        return [
            {
                "placeholder": rec.placeholder,
                "label": rec.label,
                "source": rec.source,
                "hits": rec.hits,
                "preview": rec.original if reveal else _preview_redact(rec.original),
            }
            for rec in self.ph_to_rec.values()
        ]


class VaultManager:
    """管理所有活跃会话金库与脱敏审计流水。"""

    def __init__(self, ttl_seconds: int = 7200, max_audit: int = 300) -> None:
        self._lock = threading.RLock()
        self._ttl = ttl_seconds
        self._vaults: dict[str, SessionVault] = {}
        self._audit: collections.deque[dict[str, Any]] = collections.deque(maxlen=max_audit)
        self._stats = {
            "total_requests": 0,
            "total_entities_masked": 0,
            "total_blocked_fail_closed": 0,
            "by_label": {},
        }

    def set_ttl(self, ttl_seconds: int) -> None:
        with self._lock:
            self._ttl = max(60, ttl_seconds)

    def _gc_locked(self) -> int:
        now = time.time()
        expired = [sid for sid, v in self._vaults.items() if now - v.last_used_at > self._ttl]
        for sid in expired:
            del self._vaults[sid]
        return len(expired)

    @staticmethod
    def derive_session_id(messages: list[dict[str, Any]], explicit_sid: str | None = None) -> str:
        """为 Cherry Studio 等无状态 OpenAI 客户端计算稳定的会话指纹。"""
        if explicit_sid and explicit_sid.strip():
            return f"sid-{hashlib.sha256(explicit_sid.strip().encode()).hexdigest()[:16]}"
        # 使用首条非空 user 消息（或退化到首条消息）作为会话根指纹，确保多轮对话共享同一金库
        anchor = ""
        for msg in messages:
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str) and content.strip():
                    anchor = content.strip()[:400]
                    break
                if isinstance(content, list):
                    texts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
                    joined = " ".join(texts).strip()
                    if joined:
                        anchor = joined[:400]
                        break
        if not anchor and messages:
            anchor = str(messages[0].get("content", ""))[:400]
        if not anchor:
            return f"ephem-{secrets.token_hex(6)}"
        return f"conv-{hashlib.sha256(anchor.encode('utf-8')).hexdigest()[:16]}"

    def get_or_create(self, session_id: str) -> SessionVault:
        with self._lock:
            self._gc_locked()
            vault = self._vaults.get(session_id)
            if vault is None:
                tag = secrets.token_hex(2)  # 4 位小写十六进制会话随机码
                vault = SessionVault(session_id=session_id, tag=tag)
                self._vaults[session_id] = vault
            vault.touch()
            return vault

    def record_audit(
        self,
        *,
        session_id: str,
        provider: str,
        model: str,
        stream: bool,
        masked_count: int,
        labels: dict[str, int],
        latency_ms: float,
        blocked: bool = False,
        reason: str = "",
        raw_preview: str = "",
        masked_preview: str = "",
    ) -> None:
        with self._lock:
            self._stats["total_requests"] += 1
            self._stats["total_entities_masked"] += masked_count
            if blocked:
                self._stats["total_blocked_fail_closed"] += 1
            by_label: dict[str, int] = self._stats["by_label"]
            for k, c in labels.items():
                by_label[k] = by_label.get(k, 0) + c
            self._audit.appendleft(
                {
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "session_id": session_id,
                    "provider": provider,
                    "model": model,
                    "stream": stream,
                    "masked_count": masked_count,
                    "labels": labels,
                    "latency_ms": round(latency_ms, 2),
                    "blocked": blocked,
                    "reason": reason,
                    "raw_preview": raw_preview[:160],
                    "masked_preview": masked_preview[:180],
                }
            )

    def get_audit_snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._gc_locked()
            return {
                "active_sessions": len(self._vaults),
                "stats": dict(self._stats),
                "recent": list(self._audit)[:50],
            }

    def shred_all(self) -> int:
        """一键焚毁内存中的全部映射金库。"""
        with self._lock:
            count = len(self._vaults)
            self._vaults.clear()
            return count
