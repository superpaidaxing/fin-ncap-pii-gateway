# FinPII-Gateway（Fin-NCAP 002）—— 中文金融双向隐私脱敏网关 & 146 MB 纯 CPU 小模型

> **全开源 · 无套路 · 不建付费群 · 零藏私**  
> 本仓库完整公开 Fin-NCAP 002 期从**原版开源项目拆解翻车 → 扒源码找 5 个致命病根 → 微调 146 MB 中文金融 INT8 ONNX 小模型 → 升级为 Cherry Studio 通用双向脱敏反代网关 → 线上 Web 沙箱落地**的全部源码、冻结考卷、训练脚本、实测报告与便携安装指南。

- **在线体验沙箱（无需本地安装，支持 MiniMax / DeepSeek 双向脱敏实测与实时抓包控制台）**：[https://seekingdao.com/tasks/pii-sandbox](https://seekingdao.com/tasks/pii-sandbox)
- **开箱即用完整包（含 146 MB INT8 ONNX 小模型 + Windows 一键启动）**：
  - GitHub Releases：[v0.3.0 便携包直下](https://github.com/superpaidaxing/fin-ncap-pii-gateway/releases/tag/v0.3.0)
  - 夸克网盘免登录永久分享（免提取码，国内极速下载）：[https://pan.quark.cn/s/6c9046af6292](https://pan.quark.cn/s/6c9046af6292)

---

## 一、为什么要拆解二开？（原版上中文金融考场翻车实录）

我们对原版开源脱敏项目 `majidkabir/pii-mask v0.7.19`（配套 `1.15 GB` 多语种 `urchade/gliner_multi_pii-v1`）进行了真机实测，并放进冻结中文金融考卷 **`exam_d_pii_fin_cn_v1`**（60 个结构化实体 + 4 页授信合同 PDF + 32 个防误杀专业负样本）：

| 评测维度 | 原版 `pii-mask v0.7.19`<br>（GLiNER 1.15 GB） | 二开 `v0.2`<br>纯规则 + 词库对照 | **二开 `v0.3` 完整融合版<br>（四层漏斗 + 146 MB INT8 ONNX）** |
| :--- | :---: | :---: | :---: |
| **V1 文本总召回率（60 实体）** | 46.7% (28/60) | 100.0% (60/60) | **100.0% (60/60)** |
| **V1 高危证照 / 账号（36 实体）** | 52.8% (19/36) | 100.0% (36/36) | **100.0% (36/36)** |
| **V1 中文自然人姓名（10 实体）** | **10.0% (1/10)** | 100.0% (10/10) | **100.0% (10/10)** |
| **V1 企业主体 / 简称 / 项目代号（12 实体）** | **0.0% (0/12)** | 100.0% (12/12) | **100.0% (12/12)** |
| **V1 4 页合同 PDF 第 3~4 页（8 实体）** | **0.0% (0/8)** | 100.0% (8/8) | **100.0% (8/8)** |
| **V2 严格未见 OOD 口语 / 反绕过（61 实体）** | 未测（无中文规则） | **3.3% (2/61)**（几乎全漏） | **100.0% (61/61)** |
| **V2 零模板野外口语题（17 实体）** | — | 5.9% (1/17) | **100.0% (17/17)** |
| **V2 硬负样本误杀率（63 宏观/监管/AI 词）** | 0.0% (V1) | 0.0% (0/63) | **0.0% (0/63)** |
| **模型磁盘体积 / 进程峰值内存** | 1.15 GB / ~2.9 GB | 0 MB / ~52 MB | **146 MB / ~345 MB** |
| **纯 CPU 推理耗时（零 PyTorch / 零 GPU）** | ~2,750 ms | 0.6 ms | **33 ms (8C) / 142~151 ms (2C)** |
| **Cherry Studio / OpenAI 通用接入** | ❌ 仅绑定 Claude Code | ✅ 单上游代理 | **✅ 多官方直连 + 无限自定义中转站** |

---

## 二、扒开引擎盖：原版 5 个确定性源码病根

1. **最致命 Bug（`hooks/masker.ts:157`）**：`if (!/^\p{Lu}/u.test(value)) return false` —— Unicode `\p{Lu}` 仅匹配拉丁/西里尔大写字母，汉字属于 `\p{Lo}`。真实 GLiNER 以 `0.9964` / `0.9986` 置信度认出了 `周明远`、`欧阳建华`，结果被这行过滤器 **100% 静默扔掉**！
2. **无数字中文地址被掐死（`hooks/masker.ts:179`）**：强校验 `/\d/.test(v)`，导致 GLiNER 以 `0.8796` 认出的「上海市浦东新区陆家嘴环路锦绣华庭东区」直接被抛弃。
3. **欧美中心主义（`hooks/patterns.ts:169-194`）**：内置了美/英/丹麦/瑞典/挪威/芬兰证照校验，但**没有中国 18 位身份证 MOD 11-2、没有统一社会信用代码 MOD 31、没有 12 位 CNAPS 联行号和对公账号规则**。
4. **准标识符裸奔（`hooks/masker.ts:31-44`）**：未拦截企业名称、简称与内部并购项目代号，12 个企业/项目实体 **0/12 全漏**。
5. **产品形态受限**：锁死 Claude Code Hook，扫描 PDF 硬编码仅读前 2 页（第 3~4 页 0% 召回），且映射表以明文 JSON 落盘。

详细拆解报告见 [`docs/02_diagnosis.md`](./docs/02_diagnosis.md) 与原始实测 JSON [`reports/baseline_report.json`](./reports/baseline_report.json)。

---

## 三、二开核心架构与 146 MB 小模型量化踩坑实录

### 1. 四层双向脱敏漏斗引擎
- **L1 强校验规则引擎（`< 1 ms`）**：18 位中国身份证（MOD 11-2 + 标签错码兜底）、18 位统一社会信用代码（MOD 31）、银联/国际卡（Luhn + BIN，杜绝误杀 18 位合同流水号）、对公账号/尾号账户、12 位 CNAPS、空格及中文大写手机号、微信号/QQ、护照、IBAN、邮箱、公网 IP。
- **L2 企业私有实体词库（`< 1 ms`）**：支持全称、多简称、并购/资产包项目代号热更新，同实体自动对齐至同一个会话占位符。
- **L3 专属微调中文金融小模型 `FinPII-MacBERT-CN`（146 MB INT8 ONNX，零 PyTorch）**：
  - **底座选型**：放弃上限太低的 44 MB 极小模型，也放弃普通办公电脑 CPU 跑出 2~6 秒延迟且易幻觉的 1.7B~4B 生成式模型；最终选定 **`hfl/chinese-macbert-base`（102M，Apache-2.0）** 字符级 BIO 编码器——单次前向传播零自回归、零改写幻觉。
  - **零泄漏教师蒸馏**：构造 3,400 条训练 + 450 条验证高多样性中文口语、微信暗语、空格反绕过与硬负样本，程序硬断言与 V1/V2 评测集的 114 个实体 **0% 重叠**（脚本见 [`training/build_teacher_dataset.py`](./training/build_teacher_dataset.py)）。
  - **量化避坑实录**：首轮全算子粗暴 INT8 量化误伤词表 `Gather` 与最终分类头 `classifier`，导致验证集 F1 从 `1.0000` 骤降至 **`0.6657`**；改用 **Per-Channel `MatMul` 专属 `QUInt8` 量化（保护 Embeddings 与 `classifier` 为 FP32）** 后，体积压缩至 **146 MB**，验证集 F1 恢复至 **`0.9953`**，OOD 盲测从纯规则 **3.3% (2/61)** 飙升至 **100.0% (61/61)**，63 个硬负样本 **0 误杀**！
- **L4 纯内存会话金库 + 跨帧流式还原 + Fail-Closed 503 硬熔断**：
  - 映射表仅驻留内存（不落盘、TTL 自动销毁、一键焚毁），绝不保存用户 API Key；
  - 自研 `StreamRehydrator` 滑窗状态机，即使云端把 `<<PERSON_1.a3f9>>` 切碎成 1 字节 SSE 碎片也能 100% 实时还原（含 DeepSeek 推理链 `reasoning_content`），且不误伤代码里的 `x << 2`；
  - 识别引擎异常时直接返回 **HTTP 503 硬熔断**，严禁脱敏失败后裸奔出网。

![本地三栏安检门控制台实测截图](./figs/console_v3_onnx_colloquial.png)

---

## 四、5 分钟上手指南（Windows / Mac / Linux + Cherry Studio）

### 方式 A：下载开箱便携包（推荐，零训练、内置 146 MB ONNX）
1. 前往本仓库 [Releases (`v0.3.0`)](https://github.com/superpaidaxing/fin-ncap-pii-gateway/releases) 下载 `finpii-gateway-pc-v0.3.0-with-onnx.zip` 并解压到**纯英文路径**（如 `D:\finpii_gateway`）。
2. **Windows**：直接双击 `start_windows.bat`（已内置纯 ASCII CRLF 与国内清华 PyPI 镜像加速，首次自动拉齐依赖，约 15 秒启动）。  
   **macOS / Linux**：终端进入解压目录执行 `bash start_mac_linux.sh`。
3. 浏览器打开 `http://127.0.0.1:8788/`，看到绿灯 **`ONNX 中文金融小模型已就绪`** 即代表安检门启动成功。
4. 在 **Cherry Studio** 中新增一个测试服务商（不影响原有配置）：
   - **API 密钥**：填入你自己的 DeepSeek / 通义千问 / Kimi / MiniMax 官方 Key（网关仅透传、绝不落盘）；
   - **API 地址**：改为 `http://127.0.0.1:8788/proxy/deepseek/v1`（或 `/proxy/qwen/v1`、`/proxy/kimi/v1`，也可在 Web 控制台自定义无限多中转站路由 `/proxy/<自定义名>/v1`）。
5. 发一句带人名、身份证号、手机号的话测试，直接问大模型「你刚才实际收到了什么字符串？」，或在 `http://127.0.0.1:8788/` 三栏控制台同步查看出网脱敏报文与还原结果！

### 方式 B：在线 Web 沙箱零安装体验（MiniMax / DeepSeek 双向脱敏）
如果暂时不想在本机启动服务，可直接访问已融合该四层脱敏网关架构的在线演示场景：
👉 **[https://seekingdao.com/tasks/pii-sandbox](https://seekingdao.com/tasks/pii-sandbox)**（内置 MiniMax / DeepSeek 双通道切换 + 独立黑色实时抓包控制台 + Fail-Closed 503 硬熔断演练）。

![在线脱敏沙箱网关与黑色控制台界面](./figs/online_sandbox_console_desktop.png)

---

## 五、诚实交代：目前尚未彻底解决的 5 个实战边界

详见 [`docs/05_unresolved.md`](./docs/05_unresolved.md)：
1. **极端生僻单字外号与方言谐音**：极隐晦黑话（如仅写「三哥那边」）102M 小模型仍可能漏检，建议将核心重点客户同步导入第 2 层企业私有词库（`< 1 ms` 100% 死锁）。
2. **纯图片扫描件 PDF 与红章压字 OCR**：当前 PDF 脱敏已突破原版 2 页上限，但针对手机拍照/扫描图 PDF 尚未内置本地 OCR 与图像打黑框，需后续以独立侧车插件补齐。
3. **云端大模型偶发改写占位符**：极少数大幅改写场景下云端可能把 `<<CORP_1.dc3c>>` 缩写成「某企业」，虽绝不泄密但需人工对照替换。
4. **背景知识组合反推**：实体级脱敏无法消除「唯一财务指标 + 细分行业特征」导致的间接推断，绝密/核心商密文件仍须留在纯离线内网模型处理。
5. **百人企业级多租户治理**：当前版本定位个人办公电脑与小团队试用；百人共用需前置内网 TLS、对接企业 SSO 与 SIEM 日志审计。

---

## 六、仓库目录结构与开源致谢

```text
fin-ncap-pii-gateway/
├── finpii_gateway/        # v0.3.0 完整双向脱敏反代网关 + 三栏控制台 + 7/7 端到端单测
├── benchmarks/            # 冻结公开考卷 V1 (60实体+4页PDF) & V2 OOD (61未见口语实体+63硬负样本)
├── eval/                  # 原版与二开同卷评测脚本（可 100% 独立复现）
├── reports/               # 原始评测 JSON 实绩（baseline / after / v2_ood）
├── training/              # 零泄漏教师蒸馏数据集构造脚本 + MacBERT 训练与 Per-Channel INT8 导出脚本
├── docs/                  # 源码诊断、二开决策日志、已解决/待解决清单
└── figs/                  # 实测控制台与在线沙箱截图
```

- 致谢原版思路来源：`majidkabir/pii-mask`（MIT）
- 致谢中文编码器底座：`hfl/chinese-macbert-base`（Apache-2.0）
- **合规声明**：本仓库所有评测案例、公司名、人名、证件号与银行账号均为算法生成的虚构合成测试数据，仅用于隐私保护技术与 AI 工程安全研究。
