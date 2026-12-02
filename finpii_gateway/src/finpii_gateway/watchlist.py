"""第 2 层：企业私有实体词库 / 存量客户名录脱敏引擎。

解决准标识符反推痛点：企业/银行将存量客户全称、简称、高管姓名、内部项目代号导入本地词库，
毫秒级全命中，且支持主名与多个简称共享同一占位符家族（或精准映射），并支持运行时热更新。
"""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .cn_rules import EntitySpan


@dataclass
class WatchlistItem:
    value: str
    label: str = "CORP"
    aliases: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "label": self.label, "aliases": list(self.aliases)}


class EnterpriseWatchlist:
    """线程安全、支持热加载的企业私有词库匹配器。"""

    def __init__(self, path: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self._path = Path(path) if path else None
        self._items: list[WatchlistItem] = []
        self._compiled: re.Pattern[str] | None = None
        self._lookup: dict[str, tuple[str, str]] = {}  # lower_term -> (label, canonical)
        if self._path and self._path.exists():
            self.load_from_file(self._path)

    def _rebuild(self) -> None:
        lookup: dict[str, tuple[str, str]] = {}
        terms: list[str] = []
        for item in self._items:
            canonical = item.value.strip()
            if not canonical:
                continue
            label = item.label.strip().upper() or "CORP"
            for term in [canonical, *item.aliases]:
                t = term.strip()
                if len(t) < 2:
                    continue
                lookup[t.lower()] = (label, canonical)
                terms.append(t)
        # 最长词优先，避免简称先吃掉全称前缀
        unique_terms = sorted(set(terms), key=len, reverse=True)
        self._lookup = lookup
        if unique_terms:
            pattern = "|".join(re.escape(t) for t in unique_terms)
            self._compiled = re.compile(pattern, re.IGNORECASE)
        else:
            self._compiled = None

    def load_from_file(self, path: str | Path) -> int:
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        raw_items = data if isinstance(data, list) else data.get("items", [])
        with self._lock:
            self._path = p
            self._items = [
                WatchlistItem(
                    value=str(it["value"]).strip(),
                    label=str(it.get("label", "CORP")).strip().upper(),
                    aliases=[str(a).strip() for a in it.get("aliases", []) if str(a).strip()],
                )
                for it in raw_items
                if isinstance(it, dict) and str(it.get("value", "")).strip()
            ]
            self._rebuild()
            return len(self._items)

    def save_to_file(self, path: str | Path | None = None) -> None:
        target = Path(path) if path else self._path
        if not target:
            return
        with self._lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = {"items": [it.to_dict() for it in self._items]}
            target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def list_items(self) -> list[dict[str, Any]]:
        with self._lock:
            return [it.to_dict() for it in self._items]

    def replace_items(self, items: list[dict[str, Any]], persist: bool = True) -> int:
        with self._lock:
            self._items = [
                WatchlistItem(
                    value=str(it["value"]).strip(),
                    label=str(it.get("label", "CORP")).strip().upper() or "CORP",
                    aliases=[str(a).strip() for a in it.get("aliases", []) if str(a).strip()],
                )
                for it in items
                if str(it.get("value", "")).strip()
            ]
            self._rebuild()
            if persist and self._path:
                self.save_to_file()
            return len(self._items)

    def add_item(self, value: str, label: str = "CORP", aliases: list[str] | None = None, persist: bool = True) -> dict[str, Any]:
        val = value.strip()
        if not val:
            raise ValueError("词条内容不能为空")
        clean_aliases = [a.strip() for a in (aliases or []) if a.strip() and a.strip() != val]
        with self._lock:
            for existing in self._items:
                if existing.value.lower() == val.lower():
                    existing.label = label.strip().upper() or "CORP"
                    existing.aliases = sorted(set(existing.aliases + clean_aliases))
                    self._rebuild()
                    if persist and self._path:
                        self.save_to_file()
                    return existing.to_dict()
            new_item = WatchlistItem(value=val, label=label.strip().upper() or "CORP", aliases=clean_aliases)
            self._items.append(new_item)
            self._rebuild()
            if persist and self._path:
                self.save_to_file()
            return new_item.to_dict()

    def remove_item(self, value: str, persist: bool = True) -> bool:
        target = value.strip().lower()
        with self._lock:
            before = len(self._items)
            self._items = [it for it in self._items if it.value.lower() != target]
            changed = len(self._items) != before
            if changed:
                self._rebuild()
                if persist and self._path:
                    self.save_to_file()
            return changed

    def detect(self, text: str) -> list[EntitySpan]:
        with self._lock:
            compiled = self._compiled
            lookup = dict(self._lookup)
        if not compiled or not text:
            return []
        spans: list[EntitySpan] = []
        for m in compiled.finditer(text):
            matched = m.group(0)
            info = lookup.get(matched.lower())
            if not info:
                continue
            label, canonical = info
            spans.append(
                EntitySpan(
                    start=m.start(),
                    end=m.end(),
                    text=matched,
                    label=label,
                    source="watchlist",
                    score=1.0,
                    canonical=canonical,
                )
            )
        return spans
