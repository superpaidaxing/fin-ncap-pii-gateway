# FinPII-Gateway v0.3 · 内网双向脱敏与多模型路由网关

> 面向 **Cherry Studio / ChatBox / LobeChat / OpenAI SDK / 企业内部系统** 的透明双向脱敏网关。  
> 内置 **103 MB 纯 CPU INT8 ONNX 中文金融小模型（`FinPII-MacBERT-CN`）+ 四层混合脱敏引擎 + 流式 SSE 无感还原 + 自定义多中转站路由**。

---

## 一、核心架构（为什么选 103 MB INT8 ONNX 而非 44 MB 或 4B 生成式大模型？）

| 方案 | 磁盘/内存占用 | 普通办公电脑纯 CPU 耗时 | 口语/暗语脱敏上限 | 幻觉/截断风险 |
| :--- | :---: | :---: | :---: | :---: |
| 44 MB 超小模型 | ~44 MB / ~120 MB | ~10 ms | 低（容易被口语与简称绕过） | 极低 |
| 1.7B~4B 生成式小模型（GGUF） | 1.1~2.5 GB / 3 GB+ | 2,000~6,000 ms（卡顿明显） | 较高 | 中高（JSON 截断/改写原文） |
| **本网关：`FinPII-MacBERT-CN`（102M 微调 + INT8 ONNX）** | **~103 MB / ~260 MB** | **20~60 ms（无感延迟）** | **高（12 层全中文 Transformer，专治口语昵称/未入库公司/项目暗语/反正则绕过）** | **零幻觉（精确字符偏移 BIO 解码）** |

* **四层漏斗联防**：
  1. **L1 强校验规则引擎（`< 1 ms`）**：18 位身份证 MOD 11-2、18 位统一社会信用代码 MOD 31、银联/国际卡 Luhn+BIN、对公结算账号、12 位 CNAPS 联行号、手机号/固话、护照、IBAN、邮箱、公网 IP。
  2. **L2 企业私有客户名录（`< 1 ms`）**：Web 端热维护全称 + 简称 + 项目代号，自动存盘。
  3. **L3 本地轻量小模型（`20~60 ms`，零 PyTorch 依赖）**：自动加载本地 `models/finpii_macbert_cn_int8/model_int8.onnx`，精准捕获无头衔自然人、口语昵称（老郑/小梁/彭总）、未入库公司简称、非标仓库地址、内部项目暗语及空格/中文大写绕过；同时保留本机 Ollama (`qwen3:1.7b` / `4b`) 与 GLiNER 插槽。
  4. **L4 纯内存会话金库 + Fail-Closed 熔断**：不落明文盘、多轮自动复用占位符、支持一键焚毁；引擎异常硬拦截绝不裸奔。

---

## 二、5 分钟本机部署（Windows / macOS / Linux / Docker）

### 方式 1：本机一键启动（推荐）
- **Windows**：解压后双击 `start_windows.bat`
- **macOS / Linux**：
  ```bash
  ./start_mac_linux.sh
  ```
- **uv 直接启动**：
  ```bash
  uv run finpii-gateway --host 127.0.0.1 --port 8788
  ```

> **如何启用 103 MB 中文金融小模型**：将训练好的 `finpii_macbert_cn_int8` 文件夹放到 `finpii_gateway/models/finpii_macbert_cn_int8/`（含 `model_int8.onnx`、`tokenizer.json`、`label_map.json`），重启网关即自动加载（控制台顶栏显示绿灯 `ONNX 金融小模型已就绪`）。无需安装 PyTorch！

### 方式 2：Docker Compose 一键启动
```bash
docker compose up -d --build
```

启动后打开浏览器访问控制台：**`http://127.0.0.1:8788/`**。

---

## 三、Cherry Studio 接入与自定义多中转站路由（30 秒搞定）

1. **8 家主流厂商开箱直连**（在 Cherry Studio 中改 API 地址，密钥照旧填你自己的官方 Key，网关绝不存盘）：
   - DeepSeek：`http://127.0.0.1:8788/proxy/deepseek/v1`
   - 通义千问（百炼）：`http://127.0.0.1:8788/proxy/qwen/v1`
   - Kimi：`http://127.0.0.1:8788/proxy/kimi/v1`
   - 智谱 GLM：`http://127.0.0.1:8788/proxy/zhipu/v1`
   - OpenAI / Gemini / OpenRouter / 硅基流动：对应 `/proxy/openai/v1`、`/proxy/gemini/v1`、`/proxy/openrouter/v1`、`/proxy/siliconflow/v1`
   - **零外网测试**：`http://127.0.0.1:8788/proxy/mock/v1`（密钥填 `finpii-local`，模型填 `finpii-mock-llm`）
2. **自定义多个第三方中转站（重启不丢失）**：
   - 在控制台「2. Cherry Studio 一键接入」中填写路由代号（如 `relay1`）和上游地址（如 `https://your-relay.com/v1`），点「新增路由」即自动持久化至 `config/gateway_state.json`，随后在 Cherry Studio 填 `http://127.0.0.1:8788/proxy/relay1/v1` 即可。

---

## 四、开源致谢与免责声明
- 本项目在拆解实测 `majidkabir/pii-mask`（MIT）与微调 `hfl/chinese-macbert-base`（Apache-2.0）基础上构建，100% 开源透明。
- 隐私脱敏网关属于纵深防御工具，高敏涉密或强监管业务仍须结合机构合规制度与人工复核。
