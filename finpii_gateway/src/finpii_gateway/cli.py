"""FinPII-Gateway 命令行入口。"""
from __future__ import annotations

import argparse
import os

import uvicorn

from .config import PROVIDER_PRESETS, GatewaySettings
from .proxy import create_app


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="finpii-gateway",
        description="FinPII-Gateway：内网私有化双向脱敏反向代理网关（兼容 Cherry Studio / ChatBox / OpenAI SDK）",
    )
    parser.add_argument("--host", default=os.getenv("FINPII_HOST", "127.0.0.1"), help="监听地址（默认仅本机 127.0.0.1）")
    parser.add_argument("--port", type=int, default=int(os.getenv("FINPII_PORT", "8788")), help="监听端口（默认 8788）")
    parser.add_argument(
        "--upstream",
        default=os.getenv("FINPII_UPSTREAM_BASE_URL", "https://api.deepseek.com/v1"),
        help="默认上游 OpenAI 兼容地址，或直接填预设名（deepseek/qwen/kimi/openai/gemini/mock）",
    )
    parser.add_argument("--watchlist", default=None, help="企业私有客户词库 JSON 路径")
    parser.add_argument(
        "--ner-backend",
        choices=["auto", "onnx_macbert", "builtin", "gliner_http", "local_llm", "hybrid"],
        default=os.getenv("FINPII_NER_BACKEND", "auto"),
        help="第 3 层语义识别引擎模式（默认 auto：自动加载本地 103MB INT8 ONNX 中文金融小模型）",
    )
    parser.add_argument("--local-llm-url", default=os.getenv("FINPII_LOCAL_LLM_URL", "http://127.0.0.1:11434/v1"))
    parser.add_argument("--local-llm-model", default=os.getenv("FINPII_LOCAL_LLM_MODEL", "qwen3:1.7b"))
    parser.add_argument("--enable-local-llm", action="store_true", help="启用本地 Ollama/llama.cpp 小模型语义复核")
    parser.add_argument("--no-fail-closed", action="store_true", help="关闭 Fail-Closed 熔断（不建议在生产环境关闭）")
    args = parser.parse_args()

    upstream_url = PROVIDER_PRESETS[args.upstream]["base_url"] if args.upstream in PROVIDER_PRESETS else args.upstream
    settings = GatewaySettings(
        host=args.host,
        port=args.port,
        upstream_base_url=upstream_url,
        ner_backend=args.ner_backend,
        local_llm_enabled=args.enable_local_llm or args.ner_backend == "local_llm",
        local_llm_base_url=args.local_llm_url,
        local_llm_model=args.local_llm_model,
        fail_closed=not args.no_fail_closed,
    )
    if args.watchlist:
        settings.watchlist_path = args.watchlist

    print("=" * 72)
    print("🛡️  FinPII-Gateway 内网双向脱敏反向代理网关已启动")
    print(f"   ▶ 可视化「安检门」控制台 : http://{settings.host}:{settings.port}/")
    print(f"   ▶ Cherry Studio 默认入口 : http://{settings.host}:{settings.port}/v1")
    print(f"   ▶ DeepSeek 直通脱敏入口  : http://{settings.host}:{settings.port}/proxy/deepseek/v1")
    print(f"   ▶ 通义千问 直通脱敏入口  : http://{settings.host}:{settings.port}/proxy/qwen/v1")
    print(f"   ▶ Kimi 直通脱敏入口      : http://{settings.host}:{settings.port}/proxy/kimi/v1")
    print(f"   ▶ 本地零外网仿真测试入口 : http://{settings.host}:{settings.port}/proxy/mock/v1")
    print(f"   ▶ 默认上游地址           : {settings.upstream_base_url}")
    print(f"   ▶ Fail-Closed 熔断保护   : {'开启 (严禁裸奔)' if settings.fail_closed else '已关闭'}")
    print("=" * 72)

    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
