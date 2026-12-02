"""流式 SSE 占位符无感还原器（Streaming Token Re-hydrator）。

解决 OpenAI / DeepSeek / 通义千问等流式输出（SSE）时的核心工程难题：
云端模型逐 token 推送文本，经常把 `<<PERSON_1.a3f9>>` 切碎成 `<<PER`、`SON_1`、`.a3f9>>` 多帧。
本还原器使用增量状态机滑窗缓冲：
- 遇到潜在占位符前缀 `<` 或 `<<` 时暂存缓冲，仅等待至多 64 字符；
- 若拼齐 `<<LABEL_N.xxxx>>` 且命中会话金库，立刻还原为真实原文并推送给前端；
- 若后续字符偏离占位符语法（例如代码里的位运算 `x << 2` 或尖括号文本），立即无损放行缓冲内容，绝不吞字、绝不卡死；
- 流结束时 `flush()` 确保尾部残余字符 100% 输出。
"""
from __future__ import annotations

import re

from .vault import PLACEHOLDER_RE, SessionVault

# 合法占位符进行中的前缀校验（例如 "<", "<<", "<<PERSON", "<<PERSON_1.", "<<PERSON_1.a3f9>"）
_PARTIAL_PREFIX_RE = re.compile(
    r"^<(?:<(?:[A-Z_]{0,24}(?:_\d{0,5}(?:-\d{0,4})?(?:\.[a-z0-9]{0,4}(?:>{0,2})?)?)?)?)?$"
)
_MAX_PENDING = 48


class StreamRehydrator:
    """单路文本流（content / reasoning_content / tool_call arguments）的有状态增量还原器。"""

    def __init__(self, vault: SessionVault) -> None:
        self._vault = vault
        self._buf = ""

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out_parts: list[str] = []

        while self._buf:
            idx = self._buf.find("<")
            if idx == -1:
                out_parts.append(self._buf)
                self._buf = ""
                break

            # 先把 `<` 之前的纯安全文本立刻发出，保证打字机零延迟
            if idx > 0:
                out_parts.append(self._buf[:idx])
                self._buf = self._buf[idx:]

            # 现在 self._buf 以 '<' 开头
            # 1) 检查是否已经拼出完整占位符
            m = PLACEHOLDER_RE.match(self._buf)
            if m:
                ph = m.group(0)
                restored = self._vault.resolve(ph)
                out_parts.append(restored if restored is not None else ph)
                self._buf = self._buf[m.end():]
                continue

            # 2) 如果当前缓冲仍是合法占位符前缀且长度未超限，继续等待下一帧 token
            if len(self._buf) <= _MAX_PENDING and _PARTIAL_PREFIX_RE.match(self._buf):
                break

            # 3) 不是合法占位符（例如 "x << 2" 或 "<div>"），放出这一个 '<' 并继续向后扫描
            out_parts.append(self._buf[0])
            self._buf = self._buf[1:]

        return "".join(out_parts)

    def flush(self) -> str:
        """流结束时清空缓冲（同时做一次兜底整段替换）。"""
        if not self._buf:
            return ""
        rem = PLACEHOLDER_RE.sub(lambda m: self._vault.resolve(m.group(0)) or m.group(0), self._buf)
        self._buf = ""
        return rem
