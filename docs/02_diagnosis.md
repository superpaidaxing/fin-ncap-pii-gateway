# 源码拆解与 Baseline 翻车归因报告（`majidkabir/pii-mask v0.7.19`）

## 一、原版真实 Baseline 盲测实绩（`exam_d_pii_fin_cn_v1`）

我们在 Google Colab 上加载了原版指定的精确模型权重 `urchade/gliner_multi_pii-v1`（pinned commit `1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d`，模型体积 1,155.9 MB），并将真实推理输出直接喂给**未修改的原版 `repo/hooks/masker.ts` + `repo/hooks/patterns.ts`**（Node 22 实跑），得出以下客观数据：

| 指标 | 原版实测得分 | 说明 |
| :--- | :---: | :--- |
| 文本总召回率（60 实体） | **46.7% (28/60)** | 超过一半的金融敏感实体直接裸奔发往云端 |
| 高危证照/账号召回率（36 实体） | **52.8% (19/36)** | 身份证仅 25%、统一社会信用代码仅 40% |
| 4 页授信合同 PDF（第 3~4 页隐藏隐私） | **0.0% (0/8)** | 原版扫描 PDF 硬编码仅处理前 2 页，后 2 页全漏 |
| 负样本误杀率（32 金融专业词） | **0.0% (0/32)** | 精确度控制不错，说明原作者很重视防误杀 |
| **GLiNER 认出却被 Shape Filter 丢弃** | **6 处** | **最炸裂的引擎盖下源码 Bug！** |

---

## 二、扒开引擎盖：5 个确定性源码病根

### 病根 1（最致命）：`hooks/masker.ts:157` 亲手掐死 100% 汉字姓名
在 `repo/hooks/masker.ts` 第 156–157 行：
```ts
export function looksLikeName(value: string): boolean {
  if (!/^\p{Lu}/u.test(value)) return false
```
- Unicode 正则 `\p{Lu}` 仅匹配**拉丁/西里尔等文字的大写字母**；所有中文汉字属于 `\p{Lo}`（Other_Letter），没有大小写概念。
- **实测证据**：在 `CN-01` 和 `CN-07` 中，真实 GLiNER 模型分别以 **`0.9964`、`0.9986`、`0.9962`** 的超高置信度精准识别出了 `周明远` 和 `欧阳建华`，但经过 `nerFinds()` 调用 `looksLikeName()` 后被 **100% 静默扔掉**！结果 10 个人名实体只命中了 1 个英文名 `Marcus Lindholm`（召回率 **10.0%**）。

### 病根 2：`hooks/masker.ts:179` 掐死不含阿拉伯数字的中文地址
```ts
ADDRESS: v => /\p{L}/u.test(v) && /\d/.test(v) && v.length >= 5 && !/[^\p{L}\p{M}\p{N}\s.,'’/#-]/u.test(v)
```
- **实测证据**：在 `CN-02` 中，GLiNER 以 **`0.8796`** 置信度认出了 `上海市浦东新区陆家嘴环路锦绣华庭东区`，因为该小区地址不含阿拉伯门牌数字（`/\d/.test(v)` 为 `false`），直接被原版丢弃。

### 病根 3：`hooks/patterns.ts:169-194` 欧美/北欧中心主义，中国证照规则为 0
- 原版内置了美国 SSN、英国 NI、丹麦 CPR、瑞典 personnummer、挪威 fødselsnummer、芬兰 HETU 和欧盟 IBAN 的数学校验算法；
- **但没有中国 18 位身份证（GB 11643 MOD 11-2）、没有 18 位统一社会信用代码（GB 32100 MOD 31）、没有国内 12 位 CNAPS 联行号与国内座机/对公结算账号规则**。完全靠 GLiNER 碰运气导致 4 个中国身份证漏了 3 个（25%），5 个统一信用代码漏了 3 个（40%）。

### 病根 4：`hooks/masker.ts:31-44` 刻意放行企业名与项目代号（准标识符泄露）
- `PII_LABELS` 中未包含 `organization` / `company`，导致考卷中 11 个借款企业全称/简称和 1 个并购项目代号 **0/12 全部裸奔**（`CN-03` 整题 GLiNER 返回空数组 `[]`）。在对公金融中，即便藏掉人名，仅凭企业简称+项目代号+授信金额即可轻松反推客户。

### 病根 5：产品形态锁死在 Claude Code + 扫描 PDF 仅前 2 页 + 明文磁盘金库
- 无法被 Cherry Studio / ChatBox / 企业 Web 门户直接调用；
- 扫描 PDF 硬编码限制前 2 页；
- 映射表 `<session>.pii-mask.json` 以明文写入本地磁盘，缺内存态焚毁与合规审计流水。
