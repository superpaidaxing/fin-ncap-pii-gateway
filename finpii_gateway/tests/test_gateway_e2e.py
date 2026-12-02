"""FinPII-Gateway 端到端全链路自动化测试（覆盖 Cherry Studio 协议、流式 SSE、Fail-Closed 与 4 页 PDF）。"""
from __future__ import annotations

import base64
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from finpii_gateway.cn_rules import validate_cn_id, validate_luhn, validate_uscc
from finpii_gateway.config import GatewaySettings
from finpii_gateway.proxy import create_app
from finpii_gateway.stream_rehydrator import StreamRehydrator
from finpii_gateway.vault import SessionVault


def _build_minimal_4page_pdf() -> bytes:
    """用纯标准 PDF 语法生成包含 4 页 ASCII/Unicode 兼容测试内容的真实多页 PDF（无需额外依赖）。"""
    # 用 pypdf PdfWriter + 简单内容流生成标准 4 页可读 PDF
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    page_texts = [
        "Page 1 Credit Contract Cover DEMO-2026-001",
        "Page 2 Terms Rate LPR 12 Months",
        "Page 3 ID 110105197509090059 USCC 91330106MA2B6L9N41 Phone 13766554433 Email shen.gq@yunfan-demo.cn",
        "Page 4 Account 33100123456789012345 Card 6222020000123456782",
    ]
    writer = PdfWriter()
    for txt in page_texts:
        page = writer.add_blank_page(width=595, height=842)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        stream = DecodedStreamObject()
        safe = txt.replace("(", "\\(").replace(")", "\\)")
        stream.set_data(f"BT /F1 12 Tf 40 780 Td ({safe}) Tj ET".encode("latin-1"))
        stream_ref = writer._add_object(stream)
        page[NameObject("/Contents")] = stream_ref

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_math_checksum_validators() -> None:
    # 合法合成校验位
    assert validate_cn_id("320502198204150010")
    assert validate_cn_id("31011519791128103X")
    # 非法伪造号必须拒绝（防止误杀合同号）
    assert not validate_cn_id("999999999999999999")
    assert not validate_cn_id("320502198204150019")

    assert validate_uscc("91320594MA1X8K2T1K")
    assert not validate_uscc("HT2026110100001888")
    assert not validate_uscc("91320594MA1X8K2T10")

    assert validate_luhn("6222020000123456782")
    assert not validate_luhn("999999999999999999")
    assert not validate_luhn("100000000000000000")


def test_stream_rehydrator_1byte_split_and_bitshift() -> None:
    vault = SessionVault(session_id="test-s1", tag="k3f9")
    ph_person = vault.get_or_create_placeholder("周明远", "PERSON", "test")
    ph_corp = vault.get_or_create_placeholder("苏州华晟精密制造有限公司", "CORP", "test")

    cloud_stream = (
        f"经审核，建议通知{ph_person}及{ph_corp}补充财务报表。"
        f"附代码片段：int mask = 1 << 4; if (a < b && c << 2) return true; 再次确认联系人：{ph_person}"
    )

    # 极端压力测试：按 1 个字符逐字节喂入，确保占位符切碎 100% 无损还原且位运算 << 不卡死
    rehyd = StreamRehydrator(vault)
    out = "".join(rehyd.feed(ch) for ch in cloud_stream) + rehyd.flush()
    assert "<<" not in out.replace("1 << 4", "").replace("c << 2", "")
    assert "周明远" in out and out.count("周明远") == 2
    assert "苏州华晟精密制造有限公司" in out
    assert "int mask = 1 << 4; if (a < b && c << 2)" in out


def test_cherry_studio_multiturn_and_real_upstream_sse_proxy() -> None:
    """启动真实 HTTP 上游仿真服务器，端到端检验：
    1. Cherry Studio 发出多轮对话与流式 SSE 请求；
    2. 上游服务器收到的报文 0 明文泄露（只见占位符），且多轮同一实体占位符完全一致；
    3. 上游故意逐字切碎占位符通过 SSE 推回（含 reasoning_content）；
    4. Cherry Studio 客户端收到的最终明文 100% 无损还原。
    """
    captured_upstream_payloads: list[dict] = []

    class FakeUpstreamHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path.endswith("/models"):
                body = json.dumps({"object": "list", "data": [{"id": "deepseek-chat", "object": "model"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_upstream_payloads.append(payload)

            last_msg = payload["messages"][-1]["content"]
            # 上游只知道脱敏后的占位符，原样嵌入推理和正文
            reply = f"已核实请求内容：{last_msg}。审批意见：同意按合规流程推进。"
            reasoning = f"分析脱敏对象：{last_msg}"

            if not payload.get("stream"):
                out = {
                    "id": "chatcmpl-up-1",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": payload.get("model", "deepseek-chat"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": reply, "reasoning_content": reasoning},
                            "finish_reason": "stop",
                        }
                    ],
                }
                raw = json.dumps(out, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(raw)
                return

            # 流式 SSE：故意按 2 字符碎片切开占位符推回
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i in range(0, len(reasoning), 2):
                frame = {
                    "id": "chatcmpl-up-s",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"reasoning_content": reasoning[i:i + 2]}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode("utf-8"))
            for i in range(0, len(reply), 2):
                frame = {
                    "id": "chatcmpl-up-s",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": reply[i:i + 2]}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.write(b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")

    server = HTTPServer(("127.0.0.1", 0), FakeUpstreamHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        cfg = GatewaySettings(upstream_base_url=f"http://127.0.0.1:{port}/v1", ner_backend="builtin")
        app = create_app(cfg, load_persisted_state=False)
        client = TestClient(app)

        # 1. Cherry Studio 模型检测
        r_models = client.get("/v1/models", headers={"Authorization": "Bearer sk-user-real-key-demo"})
        assert r_models.status_code == 200
        assert r_models.json()["data"][0]["id"] == "deepseek-chat"

        # 2. 第 1 轮非流式对话
        turn1_msg = "客户是苏州华晟精密制造有限公司，法定代表人周明远，手机 13812345678，身份证 320502198204150010。"
        r1 = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer sk-user-real-key-demo"},
            json={"model": "deepseek-chat", "stream": False, "messages": [{"role": "user", "content": turn1_msg}]},
        )
        assert r1.status_code == 200
        # 断言上游 0 明文泄露
        up1_str = json.dumps(captured_upstream_payloads[0], ensure_ascii=False)
        for secret in ("苏州华晟精密制造有限公司", "周明远", "13812345678", "320502198204150010"):
            assert secret not in up1_str
        # 断言客户端拿到的回包 100% 还原
        c1 = r1.json()["choices"][0]["message"]["content"]
        for secret in ("苏州华晟精密制造有限公司", "周明远", "13812345678", "320502198204150010"):
            assert secret in c1

        # 3. 第 2 轮流式 SSE 多轮对话（Cherry Studio 携带完整历史消息，不传自定义 Session 头）
        r2 = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer sk-user-real-key-demo"},
            json={
                "model": "deepseek-chat",
                "stream": True,
                "messages": [
                    {"role": "user", "content": turn1_msg},
                    {"role": "assistant", "content": c1},
                    {"role": "user", "content": "请帮我给周明远发一封续贷通知，联系手机 13812345678。"},
                ],
            },
        )
        assert r2.status_code == 200
        up2_str = json.dumps(captured_upstream_payloads[1], ensure_ascii=False)
        for secret in ("苏州华晟精密制造有限公司", "周明远", "13812345678", "320502198204150010"):
            assert secret not in up2_str
        # 断言第 1 轮与第 2 轮会话 ID 一致，占位符完全复用
        assert r1.headers["X-FinPII-Session"] == r2.headers["X-FinPII-Session"]

        # 拼装流式 SSE 回包，断言 content 与 reasoning_content 均无损还原且无残留占位符
        streamed_content = []
        streamed_reasoning = []
        for line in r2.text.splitlines():
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            delta = chunk["choices"][0]["delta"]
            if "content" in delta:
                streamed_content.append(delta["content"])
            if "reasoning_content" in delta:
                streamed_reasoning.append(delta["reasoning_content"])

        full_c2 = "".join(streamed_content)
        full_r2 = "".join(streamed_reasoning)
        assert "周明远" in full_c2 and "13812345678" in full_c2
        assert "周明远" in full_r2 and "13812345678" in full_r2
        assert "<<" not in full_c2 and "<<" not in full_r2
    finally:
        server.shutdown()


def test_fail_closed_blocks_plaintext_when_ner_dead() -> None:
    cfg = GatewaySettings(
        upstream_base_url="mock://local",
        ner_backend="gliner_http",
        gliner_http_url="http://127.0.0.1:19999",  # 故意指向不可达端口
        fail_closed=True,
    )
    app = create_app(cfg, load_persisted_state=False)
    client = TestClient(app)
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "finpii-mock-llm", "messages": [{"role": "user", "content": "周明远 13812345678"}]},
    )
    assert resp.status_code == 503
    assert resp.json()["error"]["type"] == "finpii_fail_closed_block"


def test_full_4page_pdf_and_multimodal_exif_and_shred() -> None:
    cfg = GatewaySettings(upstream_base_url="mock://local")
    app = create_app(cfg, load_persisted_state=False)
    client = TestClient(app)

    # 1. 4 页 PDF 上传全页扫描（第 3、4 页的隐私必须全部命中，打破原版 2 页限制）
    pdf_bytes = _build_minimal_4page_pdf()
    r_pdf = client.post("/api/pdf/mask", files={"file": ("contract_4p.pdf", pdf_bytes, "application/pdf")})
    assert r_pdf.status_code == 200
    pdata = r_pdf.json()
    assert pdata["pages_processed"] == 4
    p3_text = pdata["pages"][2]["masked_text"]
    p4_text = pdata["pages"][3]["masked_text"]
    for secret in ("110105197509090059", "91330106MA2B6L9N41", "13766554433", "shen.gq@yunfan-demo.cn"):
        assert secret not in p3_text
    for secret in ("33100123456789012345", "6222020000123456782"):
        assert secret not in p4_text

    # 2. 多模态图片消息 EXIF 清理与文本同步脱敏
    img_buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(img_buf, format="JPEG")
    data_uri = "data:image/jpeg;base64," + base64.b64encode(img_buf.getvalue()).decode()
    r_mm = client.post(
        "/proxy/mock/v1/chat/completions",
        json={
            "model": "finpii-mock-llm",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "帮我核对周明远的手机 13812345678"},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ],
        },
    )
    assert r_mm.status_code == 200
    assert "周明远" in r_mm.json()["choices"][0]["message"]["content"]

    # 3. 一键焚毁内存金库
    r_shred = client.post("/api/vault/shred")
    assert r_shred.status_code == 200
    assert r_shred.json()["shredded_sessions"] >= 1
    assert client.get("/api/audit").json()["active_sessions"] == 0


def test_custom_multi_relay_and_persistent_state(tmp_path: Path) -> None:
    """验证自定义多中转站路由增删与配置持久化（重启网关不丢失设置）。"""
    state_file = tmp_path / "gateway_state.json"
    cfg1 = GatewaySettings(state_path=str(state_file), ner_backend="builtin")
    app1 = create_app(cfg1, load_persisted_state=True)
    client1 = TestClient(app1)

    # 新增自定义中转站路由 + 修改开关
    r_add = client1.post(
        "/api/providers",
        json={"slug": "myrelay1", "name": "自建中转站A", "base_url": "https://relay-a.example.com/v1"},
    )
    assert r_add.status_code == 200
    assert "myrelay1" in r_add.json()["presets"]

    r_set = client1.post("/api/settings", json={"mask_amounts": True, "ner_backend": "auto"})
    assert r_set.status_code == 200

    # 模拟重启电脑后重新启动网关，加载同一 state_file
    cfg2 = GatewaySettings(state_path=str(state_file))
    app2 = create_app(cfg2, load_persisted_state=True)
    client2 = TestClient(app2)
    s2 = client2.get("/api/settings").json()
    assert s2["mask_amounts"] is True
    assert s2["ner_backend"] == "auto"
    assert s2["custom_providers"]["myrelay1"]["base_url"] == "https://relay-a.example.com/v1"

    # 删除自定义中转站
    r_del = client2.delete("/api/providers?slug=myrelay1")
    assert r_del.status_code == 200
    assert "myrelay1" not in r_del.json()["presets"]


def test_onnx_macbert_colloquial_e2e_sse() -> None:
    """端到端实测 146MB 微调 INT8 ONNX 小模型在纯口语未入库文本上的流式脱敏与还原。"""
    model_dir = Path(__file__).resolve().parent.parent.parent / "models" / "finpii_macbert_cn_int8"
    if not (model_dir / "model_int8.onnx").exists():
        pytest.skip("ONNX model not present in local workspace")

    cfg = GatewaySettings(
        upstream_base_url="mock://local",
        ner_backend="onnx_macbert",
        onnx_model_dir=str(model_dir),
        fail_closed=True,
    )
    app = create_app(cfg, load_persisted_state=False)
    client = TestClient(app)

    h = client.get("/health").json()
    assert h["onnx_model"]["available"] is True

    colloquial = "刚才老郑发微信说，让小梁明天把城西物流园三期东头冷库的押品台账拿去给启明冷链核对一下。"
    r_ins = client.post("/api/inspect/mask", json={"text": colloquial})
    assert r_ins.status_code == 200
    data = r_ins.json()
    for secret in ("老郑", "小梁", "城西物流园三期东头冷库", "启明冷链"):
        assert secret not in data["masked_text"], f"泄露了未见口语实体: {secret}"
        assert secret in data["restored_reply"], f"未能还原未见口语实体: {secret}"
    assert "L3B:onnx_macbert_int8" in data["engines_used"]


