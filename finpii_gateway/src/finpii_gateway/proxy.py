"""FinPII-Gateway HTTP 服务与 OpenAI / Cherry Studio 兼容双向脱敏反向代理。

支持所有主流桌面与 Web 客户端零改造接入：
- 默认路由：`http://127.0.0.1:8788/v1`（转发至控制台配置的默认上游）
- 多服务商直通路由：`http://127.0.0.1:8788/proxy/<deepseek|qwen|kimi|zhipu|openai|gemini|openrouter|siliconflow|mock>/v1`
  （Cherry Studio 里可同时配置多个服务商，每个服务商各自透传自己的 API Key，网关绝不落盘存储 Key）
"""
from __future__ import annotations

import asyncio
import json
import secrets
import time
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from . import __version__
from .config import PROVIDER_PRESETS, GatewaySettings
from .engine import FailClosedError, FinPIIEngine
from .stream_rehydrator import StreamRehydrator
from .vault import VaultManager
from .watchlist import EnterpriseWatchlist

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _resolve_upstream(provider: str | None, settings: GatewaySettings) -> tuple[str, str]:
    providers = settings.all_providers()
    if provider:
        key = provider.lower().strip()
        if key in providers:
            return key, providers[key]["base_url"].rstrip("/")
        raise HTTPException(status_code=404, detail=f"未知服务商路由: {provider}")
    base = settings.upstream_base_url.rstrip("/")
    for k, v in providers.items():
        if v["base_url"].rstrip("/") == base:
            return k, base
    return "custom", base


def _resolve_auth_header(request: Request, settings: GatewaySettings) -> str | None:
    """优先透传 Cherry Studio 发来的 Authorization；若为空或占位符，则回退使用本地环境变量 Key。"""
    incoming = request.headers.get("authorization", "").strip()
    token = incoming[7:].strip() if incoming.lower().startswith("bearer ") else incoming
    placeholder_keys = {"", "finpii-local", "sk-finpii-local", "mock", "none", "test"}
    if token.lower() not in placeholder_keys:
        return f"Bearer {token}"
    if settings.upstream_api_key:
        return f"Bearer {settings.upstream_api_key}"
    return None


def _mock_reply_text(masked_messages: list[dict[str, Any]]) -> tuple[str, str]:
    """内置本地仿真大模型响应（零外网即可完整验证 Cherry Studio 的流式 SSE 跨帧还原效果）。"""
    last_user = ""
    for m in reversed(masked_messages):
        if m.get("role") == "user":
            c = m.get("content", "")
            last_user = c if isinstance(c, str) else " ".join(
                p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"
            )
            break
    reasoning = f"已收到脱敏后的请求上下文，未见任何明文敏感信息，准备围绕占位符生成专业回复：{last_user[:120]}"
    reply = (
        "【云端大模型视角回执（本地仿真模式）】\n"
        "我已安全收到经内网网关脱敏后的请求，以下是基于占位符生成的回复（回到你屏幕前将自动无感还原为原文）：\n\n"
        f"> 复述收到的脱敏原文：{last_user}\n\n"
        "建议后续跟进事项：\n"
        "1. 核验上述主体及联系信息的授信额度与合规要件；\n"
        "2. 确认回款账号与风控审批节点一致后推进下一环节。"
    )
    return reasoning, reply


def create_app(settings: GatewaySettings | None = None, load_persisted_state: bool = True) -> FastAPI:
    cfg = settings or GatewaySettings()
    if load_persisted_state:
        cfg.load_state()
    watchlist = EnterpriseWatchlist(cfg.watchlist_path)
    vault_mgr = VaultManager(ttl_seconds=cfg.vault_ttl_seconds, max_audit=cfg.max_audit_entries)
    engine = FinPIIEngine(cfg, watchlist, vault_mgr)

    app = FastAPI(
        title="FinPII-Gateway",
        version=__version__,
        description="内网私有化双向脱敏反向代理网关（OpenAI / Cherry Studio 协议兼容）",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = cfg
    app.state.watchlist = watchlist
    app.state.vault_manager = vault_mgr
    app.state.engine = engine

    # ── Web 可视化「安检门」控制台 ───────────────────────────────────────────

    @app.get("/", response_class=HTMLResponse)
    async def console_index() -> HTMLResponse:
        html_file = STATIC_DIR / "index.html"
        if not html_file.exists():
            return HTMLResponse("<h1>FinPII-Gateway Running</h1><p>OpenAI Base URL: /v1</p>")
        return HTMLResponse(html_file.read_text(encoding="utf-8"))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "app": "finpii-gateway",
            "version": __version__,
            "fail_closed": cfg.fail_closed,
            "ner_backend": cfg.ner_backend,
            "onnx_model": engine.onnx_info(),
            "watchlist_count": len(watchlist.list_items()),
            "custom_provider_count": len(cfg.custom_providers),
            "active_sessions": vault_mgr.get_audit_snapshot()["active_sessions"],
        }

    # ── OpenAI / Cherry Studio 标准接口（默认 /v1 及多服务商 /proxy/{provider}/v1） ──

    async def _handle_models(request: Request, provider: str | None = None) -> JSONResponse:
        prov_name, upstream_base = _resolve_upstream(provider, cfg)
        if upstream_base.startswith("mock://"):
            return JSONResponse(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "finpii-mock-llm",
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "finpii-gateway-local",
                        }
                    ],
                }
            )
        auth = _resolve_auth_header(request, cfg)
        headers: dict[str, str] = {"Accept": "application/json"}
        if auth:
            headers["Authorization"] = auth
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.get(f"{upstream_base}/models", headers=headers)
            if resp.status_code == 200:
                return JSONResponse(resp.json(), status_code=200)
            # 某些兼容接口不提供 /models，降级返回推荐模型列表以免 Cherry Studio 检测卡死
            preset_model = PROVIDER_PRESETS.get(prov_name, {}).get("example_model", "deepseek-chat")
            return JSONResponse(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": preset_model,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": prov_name,
                        }
                    ],
                },
                status_code=200,
            )
        except Exception as exc:
            preset_model = PROVIDER_PRESETS.get(prov_name, {}).get("example_model", "deepseek-chat")
            return JSONResponse(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": preset_model,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": prov_name,
                        }
                    ],
                    "gateway_note": f"上游 /models 暂不可达({type(exc).__name__})，已返回预设模型名以便配置",
                },
                status_code=200,
            )

    async def _handle_chat_completions(request: Request, provider: str | None = None):
        prov_name, upstream_base = _resolve_upstream(provider, cfg)
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"无效 JSON 请求体: {exc}") from exc

        messages = body.get("messages")
        if not isinstance(messages, list):
            raise HTTPException(status_code=400, detail="OpenAI 请求缺少 messages 数组")

        model = str(body.get("model", "deepseek-chat"))
        stream = bool(body.get("stream", False))
        explicit_sid = request.headers.get("x-session-id") or request.headers.get("x-finpii-session")
        session_id = vault_mgr.derive_session_id(messages, explicit_sid=explicit_sid)
        vault = vault_mgr.get_or_create(session_id)

        # 提取最后一条用户原文预览（用于控制台审计，仅半打码或短摘录）
        raw_last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                raw_last_user = m["content"]
                break

        # ── 出网安检：执行四层脱敏（含 Fail-Closed 熔断） ──
        try:
            masked_messages, counts_by_label, total_entities, mask_ms, _ = engine.mask_messages(messages, vault)
        except FailClosedError as exc:
            vault_mgr.record_audit(
                session_id=session_id,
                provider=prov_name,
                model=model,
                stream=stream,
                masked_count=0,
                labels={},
                latency_ms=0.0,
                blocked=True,
                reason=str(exc),
            )
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "message": f"[FinPII Fail-Closed 安全熔断] {exc}",
                        "type": "finpii_fail_closed_block",
                        "code": "pii_engine_unavailable",
                    }
                },
            )

        masked_last_user = ""
        for m in reversed(masked_messages):
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                masked_last_user = m["content"]
                break

        vault_mgr.record_audit(
            session_id=session_id,
            provider=prov_name,
            model=model,
            stream=stream,
            masked_count=total_entities,
            labels=counts_by_label,
            latency_ms=mask_ms,
            blocked=False,
            raw_preview=raw_last_user[:120],
            masked_preview=masked_last_user[:150],
        )

        outbound_body = dict(body)
        outbound_body["messages"] = masked_messages

        # ── 分支 A：内置仿真大模型（零外网也能 100% 测通 Cherry Studio 流式与非流式还原） ──
        if upstream_base.startswith("mock://") or model == "finpii-mock-llm":
            reasoning_masked, reply_masked = _mock_reply_text(masked_messages)
            chat_id = f"chatcmpl-finpii-{secrets.token_hex(6)}"
            created = int(time.time())
            if not stream:
                restored_content = engine.unmask_text(reply_masked, vault)
                restored_reasoning = engine.unmask_text(reasoning_masked, vault)
                return JSONResponse(
                    {
                        "id": chat_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": restored_content,
                                    "reasoning_content": restored_reasoning,
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                        "finpii_meta": {
                            "session_id": session_id,
                            "entities_masked": total_entities,
                            "counts_by_label": counts_by_label,
                            "mask_latency_ms": round(mask_ms, 2),
                            "outbound_masked_preview": masked_last_user,
                        },
                    },
                    headers={"X-FinPII-Session": session_id, "X-FinPII-Masked": str(total_entities)},
                )

            async def mock_sse_stream() -> AsyncIterator[bytes]:
                content_re = StreamRehydrator(vault)
                reason_re = StreamRehydrator(vault)
                # 故意按 3 字符超细粒度切片模拟真实云端拆包，实时检验流式滑窗还原
                for step in range(0, len(reasoning_masked), 4):
                    piece = reason_re.feed(reasoning_masked[step:step + 4])
                    if piece:
                        frame = {
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": {"reasoning_content": piece}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode("utf-8")
                        await asyncio.sleep(0.005)
                tail_r = reason_re.flush()
                if tail_r:
                    frame = {
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": {"reasoning_content": tail_r}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode("utf-8")

                for step in range(0, len(reply_masked), 3):
                    piece = content_re.feed(reply_masked[step:step + 3])
                    if piece:
                        frame = {
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode("utf-8")
                        await asyncio.sleep(0.005)
                tail_c = content_re.flush()
                if tail_c:
                    frame = {
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": {"content": tail_c}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode("utf-8")

                end_frame = {
                    "id": chat_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(end_frame, ensure_ascii=False)}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"

            return StreamingResponse(
                mock_sse_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "X-FinPII-Session": session_id,
                    "X-FinPII-Masked": str(total_entities),
                },
            )

        # ── 分支 B：真实转发至云端大模型 API（DeepSeek / Qwen / Kimi / OpenAI / Gemini 等） ──
        auth = _resolve_auth_header(request, cfg)
        upstream_headers: dict[str, str] = {"Content-Type": "application/json"}
        if auth:
            upstream_headers["Authorization"] = auth
        # 透传 OpenRouter 常见的可选头
        for extra_h in ("http-referer", "x-title", "openai-organization"):
            if extra_h in request.headers:
                upstream_headers[extra_h] = request.headers[extra_h]

        target_url = f"{upstream_base}/chat/completions"

        if not stream:
            try:
                async with httpx.AsyncClient(timeout=120.0) as client:
                    resp = await client.post(target_url, json=outbound_body, headers=upstream_headers)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"上游大模型连接失败 ({target_url}): {exc}") from exc

            if resp.status_code >= 400:
                return JSONResponse(status_code=resp.status_code, content=resp.json() if "json" in resp.headers.get("content-type", "") else {"error": resp.text})

            data = resp.json()
            for choice in data.get("choices", []):
                msg_obj = choice.get("message")
                if not isinstance(msg_obj, dict):
                    continue
                if isinstance(msg_obj.get("content"), str):
                    msg_obj["content"] = engine.unmask_text(msg_obj["content"], vault)
                if isinstance(msg_obj.get("reasoning_content"), str):
                    msg_obj["reasoning_content"] = engine.unmask_text(msg_obj["reasoning_content"], vault)
                if isinstance(msg_obj.get("tool_calls"), list):
                    for tc in msg_obj["tool_calls"]:
                        fn = tc.get("function") if isinstance(tc, dict) else None
                        if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                            fn["arguments"] = engine.unmask_text(fn["arguments"], vault)

            return JSONResponse(
                content=data,
                headers={"X-FinPII-Session": session_id, "X-FinPII-Masked": str(total_entities)},
            )

        # ── 分支 B-2：真实流式 SSE 透传 + 滑窗实时无感还原 ──
        # 先建立上游流式连接并校验状态码，避免上游 401/404/429 被误包成 200 OK 空流导致 Cherry Studio 静默报错
        stream_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=20.0, read=180.0, write=30.0, pool=10.0)
        )
        try:
            req_obj = stream_client.build_request("POST", target_url, json=outbound_body, headers=upstream_headers)
            upstream_resp = await stream_client.send(req_obj, stream=True)
        except Exception as exc:
            await stream_client.aclose()
            raise HTTPException(status_code=502, detail=f"上游大模型流式连接失败 ({target_url}): {exc}") from exc

        if upstream_resp.status_code >= 400:
            err_bytes = await upstream_resp.aread()
            status_code = upstream_resp.status_code
            ctype = upstream_resp.headers.get("content-type", "")
            await upstream_resp.aclose()
            await stream_client.aclose()
            if "json" in ctype:
                try:
                    return JSONResponse(status_code=status_code, content=json.loads(err_bytes.decode("utf-8", errors="ignore")))
                except Exception:
                    pass
            return JSONResponse(status_code=status_code, content={"error": {"message": err_bytes.decode("utf-8", errors="ignore")}})

        async def live_sse_proxy() -> AsyncIterator[bytes]:
            content_re: dict[int, StreamRehydrator] = {}
            reason_re: dict[int, StreamRehydrator] = {}
            tool_re: dict[tuple[int, int], StreamRehydrator] = {}

            try:
                async for raw_line in upstream_resp.aiter_lines():
                    if not raw_line:
                        continue
                    if raw_line.startswith(":"):
                        yield f"{raw_line}\n\n".encode("utf-8")
                        continue
                    if not raw_line.startswith("data:"):
                        continue
                    payload_str = raw_line[5:].strip()
                    if payload_str == "[DONE]":
                        for idx, rehyd in list(reason_re.items()):
                            rem = rehyd.flush()
                            if rem:
                                flush_frame = {
                                    "id": "finpii-flush",
                                    "object": "chat.completion.chunk",
                                    "created": int(time.time()),
                                    "model": model,
                                    "choices": [{"index": idx, "delta": {"reasoning_content": rem}, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(flush_frame, ensure_ascii=False)}\n\n".encode("utf-8")
                        for idx, rehyd in list(content_re.items()):
                            rem = rehyd.flush()
                            if rem:
                                flush_frame = {
                                    "id": "finpii-flush",
                                    "object": "chat.completion.chunk",
                                    "created": int(time.time()),
                                    "model": model,
                                    "choices": [{"index": idx, "delta": {"content": rem}, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(flush_frame, ensure_ascii=False)}\n\n".encode("utf-8")
                        yield b"data: [DONE]\n\n"
                        return

                    try:
                        chunk_obj = json.loads(payload_str)
                    except json.JSONDecodeError:
                        yield f"data: {payload_str}\n\n".encode("utf-8")
                        continue

                    for ch in chunk_obj.get("choices", []):
                        idx = int(ch.get("index", 0))
                        delta = ch.get("delta")
                        if isinstance(delta, dict):
                            if isinstance(delta.get("content"), str) and delta["content"]:
                                rehyd = content_re.setdefault(idx, StreamRehydrator(vault))
                                delta["content"] = rehyd.feed(delta["content"])
                            if isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"]:
                                rehyd = reason_re.setdefault(idx, StreamRehydrator(vault))
                                delta["reasoning_content"] = rehyd.feed(delta["reasoning_content"])
                            if isinstance(delta.get("tool_calls"), list):
                                for tc in delta["tool_calls"]:
                                    t_idx = int(tc.get("index", 0))
                                    fn = tc.get("function")
                                    if isinstance(fn, dict) and isinstance(fn.get("arguments"), str) and fn["arguments"]:
                                        rehyd = tool_re.setdefault((idx, t_idx), StreamRehydrator(vault))
                                        fn["arguments"] = rehyd.feed(fn["arguments"])
                        if ch.get("finish_reason") is not None:
                            if idx in content_re:
                                rem_c = content_re[idx].flush()
                                if rem_c and isinstance(delta, dict):
                                    delta["content"] = (delta.get("content") or "") + rem_c
                            if idx in reason_re:
                                rem_r = reason_re[idx].flush()
                                if rem_r and isinstance(delta, dict):
                                    delta["reasoning_content"] = (delta.get("reasoning_content") or "") + rem_r

                    yield f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n".encode("utf-8")
            finally:
                await upstream_resp.aclose()
                await stream_client.aclose()

        return StreamingResponse(
            live_sse_proxy(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-FinPII-Session": session_id,
                "X-FinPII-Masked": str(total_entities),
            },
        )

    # 注册标准 /v1 路由、多服务商 /proxy/{provider}/v1 路由，以及兼容 Cherry Studio 自动拼接 /v1 的容错别名
    for models_path in ("/v1/models", "/models", "/v1/v1/models"):
        app.add_api_route(models_path, _handle_models, methods=["GET"])
    for prov_models_path in ("/proxy/{provider}/v1/models", "/proxy/{provider}/models", "/proxy/{provider}/v1/v1/models"):
        app.add_api_route(prov_models_path, _handle_models, methods=["GET"])
    for chat_path in ("/v1/chat/completions", "/chat/completions", "/v1/v1/chat/completions"):
        app.add_api_route(chat_path, _handle_chat_completions, methods=["POST"])
    for prov_chat_path in (
        "/proxy/{provider}/v1/chat/completions",
        "/proxy/{provider}/chat/completions",
        "/proxy/{provider}/v1/v1/chat/completions",
    ):
        app.add_api_route(prov_chat_path, _handle_chat_completions, methods=["POST"])

    # ── 控制台管理与沙箱体验 API ─────────────────────────────────────────────

    @app.post("/api/inspect/mask")
    async def api_inspect_mask(request: Request) -> dict[str, Any]:
        """三栏「安检门」实时沙箱：输入原话 -> 返回脱敏报文 + 云端仿真回复 + 还原后最终回复 + 映射详情。"""
        body = await request.json()
        text = str(body.get("text", ""))
        sid = str(body.get("session_id") or f"sandbox-{secrets.token_hex(4)}")
        vault = vault_mgr.get_or_create(sid)
        try:
            res = engine.mask_text(text, vault)
        except FailClosedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        _, cloud_masked_reply = _mock_reply_text([{"role": "user", "content": res.masked_text}])
        restored_reply = engine.unmask_text(cloud_masked_reply, vault)
        return {
            "session_id": sid,
            "raw_text": text,
            "masked_text": res.masked_text,
            "cloud_masked_reply": cloud_masked_reply,
            "restored_reply": restored_reply,
            "entities": res.entities,
            "counts_by_label": res.counts_by_label,
            "latency_ms": round(res.latency_ms, 2),
            "engines_used": res.engines_used,
            "vault_summary": vault.mapping_summary(reveal=False),
        }

    @app.get("/api/settings")
    async def api_get_settings() -> dict[str, Any]:
        return cfg.to_public_dict(onnx_info=engine.onnx_info())

    @app.post("/api/settings")
    async def api_update_settings(request: Request) -> dict[str, Any]:
        body = await request.json()
        if "upstream_base_url" in body and isinstance(body["upstream_base_url"], str):
            cfg.upstream_base_url = body["upstream_base_url"].strip()
        if "mask_organizations" in body:
            cfg.mask_organizations = bool(body["mask_organizations"])
        if "mask_amounts" in body:
            cfg.mask_amounts = bool(body["mask_amounts"])
        if "fail_closed" in body:
            cfg.fail_closed = bool(body["fail_closed"])
        if "inject_placeholder_hint" in body:
            cfg.inject_placeholder_hint = bool(body["inject_placeholder_hint"])
        if "ner_backend" in body and body["ner_backend"] in ("auto", "onnx_macbert", "builtin", "gliner_http", "local_llm", "hybrid"):
            cfg.ner_backend = body["ner_backend"]
        if "local_llm_enabled" in body:
            cfg.local_llm_enabled = bool(body["local_llm_enabled"])
        if "local_llm_base_url" in body and isinstance(body["local_llm_base_url"], str):
            cfg.local_llm_base_url = body["local_llm_base_url"].strip()
        if "local_llm_model" in body and isinstance(body["local_llm_model"], str):
            cfg.local_llm_model = body["local_llm_model"].strip()
        if "vault_ttl_seconds" in body:
            cfg.vault_ttl_seconds = max(60, int(body["vault_ttl_seconds"]))
            vault_mgr.set_ttl(cfg.vault_ttl_seconds)
        cfg.save_state()
        return cfg.to_public_dict(onnx_info=engine.onnx_info())

    @app.post("/api/providers")
    async def api_add_provider(request: Request) -> dict[str, Any]:
        """在 Web 端新增自定义中转站路由（自动存盘，重启不丢失）。"""
        body = await request.json()
        try:
            entry = cfg.add_custom_provider(
                slug=str(body.get("slug", "")),
                name=str(body.get("name", "")),
                base_url=str(body.get("base_url", "")),
                example_model=str(body.get("example_model", "gpt-4o")),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "provider": entry, "presets": cfg.all_providers()}

    @app.delete("/api/providers")
    async def api_delete_provider(slug: str) -> dict[str, Any]:
        removed = cfg.remove_custom_provider(slug)
        return {"ok": removed, "presets": cfg.all_providers()}

    @app.get("/api/watchlist")
    async def api_get_watchlist() -> dict[str, Any]:
        items = watchlist.list_items()
        return {"count": len(items), "items": items}

    @app.post("/api/watchlist")
    async def api_add_watchlist(request: Request) -> dict[str, Any]:
        body = await request.json()
        if isinstance(body.get("items"), list):
            count = watchlist.replace_items(body["items"], persist=True)
            return {"ok": True, "count": count, "items": watchlist.list_items()}
        value = str(body.get("value", "")).strip()
        if not value:
            raise HTTPException(status_code=400, detail="缺少词条 value")
        label = str(body.get("label", "CORP")).strip().upper()
        aliases = body.get("aliases", [])
        if isinstance(aliases, str):
            aliases = [a.strip() for a in aliases.replace("，", ",").split(",") if a.strip()]
        item = watchlist.add_item(value, label=label, aliases=aliases, persist=True)
        return {"ok": True, "item": item, "items": watchlist.list_items()}

    @app.delete("/api/watchlist")
    async def api_delete_watchlist(value: str) -> dict[str, Any]:
        removed = watchlist.remove_item(value, persist=True)
        return {"ok": removed, "items": watchlist.list_items()}

    @app.get("/api/audit")
    async def api_get_audit() -> dict[str, Any]:
        return vault_mgr.get_audit_snapshot()

    @app.post("/api/vault/shred")
    async def api_shred_vault() -> dict[str, Any]:
        shredded = vault_mgr.shred_all()
        return {"ok": True, "shredded_sessions": shredded}

    @app.post("/api/pdf/mask")
    async def api_mask_pdf(file: UploadFile = File(...), max_pages: int = 100) -> dict[str, Any]:
        pdf_bytes = await file.read()
        if not pdf_bytes:
            raise HTTPException(status_code=400, detail="上传文件为空")
        return engine.mask_pdf_bytes(pdf_bytes, max_pages=max_pages)

    return app
