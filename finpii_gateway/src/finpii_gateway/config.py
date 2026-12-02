"""FinPII-Gateway 核心配置与持久化状态管理。

支持：
1. 8 家主流大模型官方地址预设 + 无限扩展的自定义中转站路由（如 /proxy/myrelay1/v1）；
2. Web 端修改的策略开关、自定义中转站与小模型设置自动落盘至 config/gateway_state.json（重启电脑不丢失）；
3. 第 3 层识别引擎支持原生 INT8 ONNX 中文金融小模型（onnx_macbert）、零权重 builtin、GLiNER 与本机 Ollama。
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "deepseek": {
        "name": "DeepSeek 官方",
        "base_url": "https://api.deepseek.com/v1",
        "example_model": "deepseek-chat",
    },
    "qwen": {
        "name": "通义千问 (阿里云百炼)",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "example_model": "qwen-plus",
    },
    "kimi": {
        "name": "Kimi (月之暗面)",
        "base_url": "https://api.moonshot.cn/v1",
        "example_model": "moonshot-v1-8k",
    },
    "zhipu": {
        "name": "智谱 GLM",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "example_model": "glm-4-plus",
    },
    "openai": {
        "name": "OpenAI 官方",
        "base_url": "https://api.openai.com/v1",
        "example_model": "gpt-4o",
    },
    "gemini": {
        "name": "Google Gemini (OpenAI 兼容)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "example_model": "gemini-3.8-flash",
    },
    "openrouter": {
        "name": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "example_model": "anthropic/claude-3.7-sonnet",
    },
    "siliconflow": {
        "name": "硅基流动 SiliconFlow",
        "base_url": "https://api.siliconflow.cn/v1",
        "example_model": "deepseek-ai/DeepSeek-V3",
    },
    "mock": {
        "name": "内置本地仿真大模型（零外网验证）",
        "base_url": "mock://local",
        "example_model": "finpii-mock-llm",
    },
}

_DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent.parent / "config"


@dataclass
class GatewaySettings:
    host: str = field(default_factory=lambda: os.getenv("FINPII_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("FINPII_PORT", "8788")))

    upstream_base_url: str = field(
        default_factory=lambda: os.getenv("FINPII_UPSTREAM_BASE_URL", "https://api.deepseek.com/v1")
    )
    upstream_api_key: str = field(default_factory=lambda: os.getenv("FINPII_UPSTREAM_API_KEY", ""))

    # 自定义多中转站路由表：{"myrelay1": {"name": "我的中转站A", "base_url": "https://...", "example_model": "gpt-4o"}}
    custom_providers: dict[str, dict[str, str]] = field(default_factory=dict)

    mask_profile: Literal["strict", "balanced", "pii_only"] = "balanced"
    mask_organizations: bool = True
    mask_amounts: bool = False
    inject_placeholder_hint: bool = True
    fail_closed: bool = True

    # 第 3 层语义小模型模式：
    # - auto（默认：若本地存在 103MB INT8 ONNX 中文金融小模型则自动启用混合推理，否则优雅回退 builtin）
    # - onnx_macbert（强制使用 INT8 ONNX 小模型，遵循 Fail-Closed）
    # - builtin（纯零权重规则+词库+语境）
    # - gliner_http / local_llm / hybrid
    ner_backend: Literal["auto", "onnx_macbert", "builtin", "gliner_http", "local_llm", "hybrid"] = field(
        default_factory=lambda: os.getenv("FINPII_NER_BACKEND", "auto")  # type: ignore[arg-type]
    )
    onnx_model_dir: str = field(default_factory=lambda: os.getenv("FINPII_ONNX_MODEL_DIR", ""))
    onnx_min_confidence: float = 0.55

    gliner_http_url: str = field(
        default_factory=lambda: os.getenv("FINPII_GLINER_URL", "http://127.0.0.1:8766")
    )
    gliner_http_token: str = field(default_factory=lambda: os.getenv("FINPII_GLINER_TOKEN", ""))
    gliner_threshold: float = 0.45

    local_llm_enabled: bool = field(
        default_factory=lambda: os.getenv("FINPII_LOCAL_LLM_ENABLED", "false").lower() == "true"
    )
    local_llm_base_url: str = field(
        default_factory=lambda: os.getenv("FINPII_LOCAL_LLM_URL", "http://127.0.0.1:11434/v1")
    )
    local_llm_model: str = field(
        default_factory=lambda: os.getenv("FINPII_LOCAL_LLM_MODEL", "qwen3:1.7b")
    )
    local_llm_timeout_s: float = 15.0

    vault_ttl_seconds: int = field(
        default_factory=lambda: int(os.getenv("FINPII_VAULT_TTL", "7200"))
    )
    max_audit_entries: int = 300

    watchlist_path: str = field(
        default_factory=lambda: os.getenv(
            "FINPII_WATCHLIST_PATH",
            str(_DEFAULT_CONFIG_DIR / "sample_watchlist.json"),
        )
    )
    state_path: str = field(
        default_factory=lambda: os.getenv(
            "FINPII_STATE_PATH",
            str(_DEFAULT_CONFIG_DIR / "gateway_state.json"),
        )
    )

    def all_providers(self) -> dict[str, dict[str, str]]:
        merged = dict(PROVIDER_PRESETS)
        merged.update(self.custom_providers)
        return merged

    def add_custom_provider(self, slug: str, name: str, base_url: str, example_model: str = "gpt-4o") -> dict[str, str]:
        clean_slug = re.sub(r"[^a-z0-9_-]", "", slug.strip().lower())
        if not clean_slug or clean_slug in PROVIDER_PRESETS:
            raise ValueError("路由代号需为小写字母/数字且不能与内置官方代号冲突")
        clean_url = base_url.strip().rstrip("/")
        if not clean_url.startswith(("http://", "https://")):
            raise ValueError("上游地址必须以 http:// 或 https:// 开头")
        entry = {
            "name": name.strip() or clean_slug,
            "base_url": clean_url,
            "example_model": example_model.strip() or "gpt-4o",
            "custom": "true",
        }
        self.custom_providers[clean_slug] = entry
        self.save_state()
        return entry

    def remove_custom_provider(self, slug: str) -> bool:
        removed = self.custom_providers.pop(slug.strip().lower(), None) is not None
        if removed:
            self.save_state()
        return removed

    def load_state(self) -> None:
        """从本地 gateway_state.json 恢复用户保存的策略与自定义中转站（重启不丢失）。"""
        p = Path(self.state_path)
        if not p.exists():
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return
        if isinstance(data.get("upstream_base_url"), str) and data["upstream_base_url"].strip():
            self.upstream_base_url = data["upstream_base_url"].strip()
        if isinstance(data.get("custom_providers"), dict):
            self.custom_providers = data["custom_providers"]
        for bool_field in ("mask_organizations", "mask_amounts", "inject_placeholder_hint", "fail_closed", "local_llm_enabled"):
            if bool_field in data:
                setattr(self, bool_field, bool(data[bool_field]))
        if data.get("ner_backend") in ("auto", "onnx_macbert", "builtin", "gliner_http", "local_llm", "hybrid"):
            self.ner_backend = data["ner_backend"]
        if isinstance(data.get("local_llm_base_url"), str):
            self.local_llm_base_url = data["local_llm_base_url"].strip()
        if isinstance(data.get("local_llm_model"), str):
            self.local_llm_model = data["local_llm_model"].strip()
        if isinstance(data.get("vault_ttl_seconds"), int):
            self.vault_ttl_seconds = max(60, data["vault_ttl_seconds"])

    def save_state(self) -> None:
        """持久化策略开关与自定义中转站路由（绝不落盘存储任何 API Key）。"""
        p = Path(self.state_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "upstream_base_url": self.upstream_base_url,
            "custom_providers": self.custom_providers,
            "mask_organizations": self.mask_organizations,
            "mask_amounts": self.mask_amounts,
            "inject_placeholder_hint": self.inject_placeholder_hint,
            "fail_closed": self.fail_closed,
            "ner_backend": self.ner_backend,
            "local_llm_enabled": self.local_llm_enabled,
            "local_llm_base_url": self.local_llm_base_url,
            "local_llm_model": self.local_llm_model,
            "vault_ttl_seconds": self.vault_ttl_seconds,
        }
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def to_public_dict(self, onnx_info: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "host": self.host,
            "port": self.port,
            "upstream_base_url": self.upstream_base_url,
            "has_fallback_api_key": bool(self.upstream_api_key),
            "mask_profile": self.mask_profile,
            "mask_organizations": self.mask_organizations,
            "mask_amounts": self.mask_amounts,
            "inject_placeholder_hint": self.inject_placeholder_hint,
            "fail_closed": self.fail_closed,
            "ner_backend": self.ner_backend,
            "onnx_model": onnx_info or {"available": False},
            "gliner_http_url": self.gliner_http_url,
            "local_llm_enabled": self.local_llm_enabled,
            "local_llm_base_url": self.local_llm_base_url,
            "local_llm_model": self.local_llm_model,
            "vault_ttl_seconds": self.vault_ttl_seconds,
            "presets": self.all_providers(),
            "custom_providers": self.custom_providers,
        }
