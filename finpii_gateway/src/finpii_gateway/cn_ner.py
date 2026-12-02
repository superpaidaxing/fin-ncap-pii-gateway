"""第 3 层：可插拔本地语义实体识别引擎（Chinese Contextual NER + GLiNER + Local Small LLM）。

修复原版 `pii-mask` 的两个中文致命缺陷：
1. 原版 `hooks/masker.ts:157` 强制人名必须以大写字母开头（`!/^\\p{Lu}/u`），导致 100% 汉字姓名被静默丢弃；
2. 原版刻意忽略企业/机构名称，且中文地址不含阿拉伯数字或含全角括号时被 Shape Filter 丢弃。

本模块支持三种运行模式并可组合级联：
- `builtin`：零外部权重、毫秒级中文金融语境 NER（人名/复姓/英文名/企业全称/中文地址）；
- `gliner_http`：对接本地 GLiNER HTTP 守护进程（兼容原版 `server.py`，并解除汉字大小写封杀与补充 `organization` 标签）；
- `local_llm`：对接本机 Ollama / LM Studio / llama.cpp 轻量小模型（如 `qwen3:1.7b` / `qwen3:4b`），专门捕捉口语化隐性隐私。
"""
from __future__ import annotations

import json
import re
from typing import Any

import httpx

from .cn_rules import EntitySpan, validate_ipv4
from .config import GatewaySettings

# 常见中文单姓（覆盖国内人口 98%+）与复姓
_COMPOUND_SURNAMES = (
    "欧阳|太史|端木|上官|司马|东方|独孤|南宫|万俟|闻人|夏侯|诸葛|尉迟|公羊|"
    "赫连|澹台|皇甫|宗政|濮阳|公冶|太叔|申屠|公孙|慕容|仲孙|钟离|长孙|宇文|"
    "司徒|鲜于|司空|闾丘|子车|亓官|司寇|巫马|公西|颛孙|壤驷|公良|漆雕|乐正|"
    "宰父|谷梁|拓跋|夹谷|轩辕|令狐|段干|百里|呼延|东郭|南门|羊舌|微生|公户|"
    "公玉|公仪|梁丘|公仲|公上|公门|公山|公坚|左丘|公伯|西门|公祖|第五|公乘|"
    "贯丘|公皙|南荣|东里|东宫|仲长|子书|子桑|即墨|达奚|褚师"
)

_COMMON_SURNAMES = (
    "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜"
    "戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳酆鲍史唐"
    "费廉岑薛雷贺倪汤滕殷罗毕郝邬安常乐于时傅皮卞齐康伍余元卜顾孟平黄"
    "和穆萧尹姚邵湛汪祁毛禹狄米贝明臧计伏成戴谈宋茅庞熊纪舒屈项祝董梁"
    "杜阮蓝闵席季麻强贾路娄危江童颜郭梅盛林刁钟徐邱骆高夏蔡田樊胡凌霍"
    "虞万支柯昝管卢莫经房裘缪干解应宗丁宣贲邓郁单杭洪包诸左石崔吉钮龚"
    "程嵇邢滑裴陆荣翁荀羊於惠甄曲家封芮羿储靳汲邴糜松井段富巫乌焦巴弓"
    "牧隗山谷车侯宓蓬全郗班仰秋仲伊宫宁仇栾暴甘钭厉戎祖武符刘景詹束龙"
    "叶幸司韶郜黎蓟薄印宿白怀蒲邰从鄂索咸籍赖卓蔺屠蒙池乔阴鬱胥能苍双"
    "闻莘党翟谭贡劳逄姬申扶堵冉宰郦雍卻璩桑桂濮牛寿通边扈燕冀郏浦尚农"
    "温别庄晏柴瞿阎充慕连茹习宦艾鱼容向古易慎戈廖庾终暨居衡步都耿满弘"
    "匡国文寇广禄阙东欧殳沃利蔚越夔隆师巩厍聂晁勾敖融冷訾辛阚那简饶空"
    "曾毋沙乜养鞠须丰巢关蒯相查后荆红游竺权逯盖益桓公肖"
)

# 强人名上下文前缀（金融文书、尽调访谈、表格、邮件）
_PERSON_PREFIX = (
    r"(?:法定代表人|法人代表|实际控制人|实控人|连带责任保证人|连带担保人|保证人|担保人|"
    r"借款人|自然人|经办人|联系人|负责人|财务负责人|授权代表|签约代表|客户经理|项目经理|"
    r"合格投资者|投资者|委托人|受托人|受益人|买方经办人|卖方经办人|收款人|付款人|"
    r"申请人|被执行人|原告|被告|配偶|妻子|丈夫|表弟|表哥|小舅子|内弟|姐夫|妹夫|弟弟|哥哥|姐姐|妹妹|父亲|母亲|儿子|女儿)"
    r"\s*[：:为是]?\s*"
)

_PERSON_NAME_BODY = rf"(?:(?:{_COMPOUND_SURNAMES})[\u4e00-\u9fff]{{1,2}}|[{_COMMON_SURNAMES}][\u4e00-\u9fff]{{1,2}})"

# 常见绝对不是人名的金融/通用双字/三字词（防误杀）
_PERSON_STOPWORDS = {
    "人民币", "中国银", "中国人", "工商银", "农业银", "建设银", "招商银", "交通银",
    "股份有", "有限公", "责任公", "企业名", "客户名", "联系人", "经办人", "保证人",
    "实控人", "投资人", "借款人", "担保人", "受益人", "委托人", "自然人", "法人代",
    "高质量", "高新区", "工业园", "开发区", "自由贸", "流动资", "固定资", "资产负",
    "财务报", "审计报", "征信报", "授信额", "利率水", "年利率", "月利率", "美联储",
    "央行", "银保监", "金监局", "证监会", "交易所", "上交所", "深交所", "北交所",
    "并购贷", "过桥资", "供应链", "净息差", "窗口函", "中国法", "中华人", "共和国",
    "本合同", "第一条", "第二条", "第三条", "第四条", "第五条", "第六条", "同行业",
    "合规部", "风控部", "信贷部", "财务部", "法务部", "项目组", "审批会", "风险提",
    "华东区", "华南区", "华北区", "长三角", "珠三角", "京津冀", "高新支", "园区支",
    "线上双", "线下核", "补充清", "风险评", "差额补", "最高额", "流动资", "连带责",
    "手机", "电话", "邮箱", "身份证", "护照号", "银行卡", "开户行", "对公账",
    "实际控", "新材料", "智能装", "精密制", "精密模",
}

_PERSON_END_BAD = set("省市县区镇村路街号栋座室楼层行社局院部委司厂店馆园场城港湾的了呢吧吗呀和与及或在为是以对把被将由从到向给于中内外交")

# 1. 上下文触发的中文人名（支持 "法定代表人：周明远" / "连带责任保证人欧阳建华" / "及其配偶陈晓梅"）
_RE_CN_PERSON_CTX = re.compile(rf"({_PERSON_PREFIX})({_PERSON_NAME_BODY})(?=$|[\s，,。；;：:（(\)）|、\n与和及向对提交同意])")

# 2. Markdown 表格单元格内的中文姓名（位于 `| 周明远 |`）
_RE_CN_PERSON_TABLE = re.compile(rf"(\|\s*)({_PERSON_NAME_BODY})(\s*\|)")

# 3. 动作/称呼触发的中文姓名（如 "给周明远写" / "核对一下刚才周明远的" / "由周明远负责"）
_RE_CN_PERSON_ACTION = re.compile(
    rf"((?:联系|致电|通知|回复|发给|转给|交给|找到|拜访|核对(?:一下)?(?:刚才)?|确认|给|向|由))({_PERSON_NAME_BODY})(?=(?:发送|写|的|负责|确认|提供|沟通|签字|名下|手机|电话|邮箱|身份证))"
)

# 4. 英文全名（上下文触发或双大写词，过滤常见金融/AI专有名词）
_EN_IGNORE = {
    "DeepSeek", "Claude", "Claude Code", "Anthropic", "OpenAI", "ChatGPT", "Cherry Studio",
    "Google Gemini", "Qwen", "SiliconFlow", "OpenRouter", "Swift", "IBAN", "CNAPS", "SHIBOR",
    "Markdown", "Python", "TypeScript", "JavaScript", "FastAPI", "Docker", "Linux", "Windows",
    "GitHub", "Microsoft Presidio", "EasyOCR", "GLiNER", "SQL", "HTTP", "HTTPS", "JSON", "PDF",
}
_RE_EN_PERSON_CTX = re.compile(
    r"((?:经办人|联系人|收款人|付款人|受益人|代表|负责人|Mr\.?|Mrs\.?|Ms\.?|Dr\.?|Contact|Beneficiary|Director|Manager)\s*[：:为是]?\s*)"
    r"([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20}){1,2})\b"
)

# 5. 中国企业/机构全称（支持 有限公司/股份有限公司/合伙企业/模具厂/实业公司/事务所/集团 等）
_CN_CORP_SUFFIX = (
    r"(?:股份有限公司|有限责任公司|有限公司|责任公司|合伙企业（有限合伙）|合伙企业\(有限合伙\)|"
    r"有限合伙企业|合伙企业|集团公司|实业公司|贸易公司|科技公司|投资公司|资产管理公司|"
    r"基金管理公司|精密模具厂|模具厂|制造厂|机械厂|电子厂|化工厂|纺织厂|食品厂|"
    r"律师事务所|会计师事务所|资产评估事务所)"
)
_RE_CN_CORP = re.compile(
    rf"(?<![\u4e00-\u9fffA-Za-z0-9])"
    rf"(?:[\u4e00-\u9fffA-Za-z0-9（()）]{{2,24}}{_CN_CORP_SUFFIX})"
)

# 前缀清理词（避免正则把 "为上海星海..." / "借款企业：杭州..." 吃进企业名）
_CORP_TRIM_PREFIX = re.compile(
    r"^(?:借款主体|借款企业|借款人|实际借款企业为|实际借款企业|国内卖方|卖方|买方|担保方|保证方|"
    r"客户名称|客户是|客户|企业名称|单位名称|收款单位|付款单位|主体|同意为|为|向|由|在|系|是|"
    r"新设了|新开了家|开设了|名下|所属|委托|代表)+[：:\s]*"
)

# 6. 中国地址（支持带门牌数字和不带阿拉伯数字的纯中文小区/路段地址！）
_CN_PROVINCES = (
    "北京市|上海市|天津市|重庆市|河北省|山西省|辽宁省|吉林省|黑龙江省|江苏省|浙江省|安徽省|"
    "福建省|江西省|山东省|河南省|湖北省|湖南省|广东省|海南省|四川省|贵州省|云南省|陕西省|"
    "甘肃省|青海省|台湾省|内蒙古自治区|广西壮族自治区|西藏自治区|宁夏回族自治区|新疆维吾尔自治区|"
    "香港特别行政区|澳门特别行政区"
)
_RE_CN_ADDRESS = re.compile(
    rf"(?:{_CN_PROVINCES})"
    rf"[\u4e00-\u9fff0-9A-Za-z\-]{{3,40}}"
    rf"(?:(?:号|室|栋|幢|座|楼|层|单元|区|园|城|镇|村|路|街|大道|大街|巷|弄|广场|大厦|中心|花园|华庭|公寓|小区)[\u4e00-\u9fff0-9A-Za-z\-]{{0,18}})*"
    rf"(?:号|室|栋|幢|座|楼|层|单元|东区|西区|南区|北区|园区|大厦|广场|中心|花园|华庭|公寓|小区)"
)

# GLiNER 标签映射（修复原版，加入 organization/company）
GLINER_LABEL_MAP: dict[str, str] = {
    "person": "PERSON",
    "email": "EMAIL",
    "phone number": "PHONE",
    "address": "ADDRESS",
    "iban": "IBAN",
    "bank account number": "BANK_ACCOUNT",
    "credit card number": "CARD",
    "social security number": "ID_NUMBER",
    "national id number": "CN_ID",
    "passport number": "PASSPORT",
    "date of birth": "BIRTHDATE",
    "ip address": "IP",
    "organization": "CORP",
    "company": "CORP",
}

_NON_ENTITY_MACRO_TERMS = {
    "美联储", "央行", "中国人民银行", "证监会", "金监局", "上交所", "深交所", "北交所",
    "DeepSeek", "DeepSeek-R1", "DeepSeek-V3", "Qwen", "Qwen3", "OpenAI", "Claude", "Gemini",
    "A股", "A 股", "LPR", "NIM", "SHIBOR", "SQL", "GDP", "CPI", "PPI",
}


def is_valid_cjk_or_latin_name(val: str) -> bool:
    """修复原版 `hooks/masker.ts:157` 仅允许 `^\\p{Lu}` 大写字母开头的缺陷，同时兼容汉字姓名与拉丁姓名。"""
    v = val.strip()
    if len(v) < 2 or len(v) > 32:
        return False
    if v in _PERSON_STOPWORDS or v in _EN_IGNORE or v in _NON_ENTITY_MACRO_TERMS:
        return False
    # 汉字姓名：2~4 个汉字，不能以明显虚词/地名后缀结尾
    if re.fullmatch(r"[\u4e00-\u9fff]{2,4}", v):
        if v[-1] in _PERSON_END_BAD:
            return False
        if v.startswith(("本", "该", "某", "各", "每", "此", "其", "我", "你", "他", "她", "它", "公", "企", "客", "法", "担", "保", "借", "贷", "账", "户", "银", "行", "资", "产")):
            # 允许复姓 "公孙/公羊" 或单姓 "鲍/范/傅" 等不撞禁字
            if not re.match(rf"^(?:{_COMPOUND_SURNAMES})", v):
                return False
        return True
    # 拉丁姓名：首字母大写，非驼峰/下划线代码词
    if re.match(r"^[A-Z][a-zA-Z'’-]+(?:\s+[A-Z][a-zA-Z'’-]+){0,3}$", v):
        if any(re.search(r"[a-z][A-Z]", tok) for tok in v.split()):
            return False
        return True
    return False


def detect_builtin_cn_ner(text: str, mask_organizations: bool = True) -> list[EntitySpan]:
    """第 3A 层：零外部权重、毫秒级中文金融语境 NER（解决汉字人名、企业全称、无数字中文地址）。"""
    spans: list[EntitySpan] = []

    # 1. 上下文触发的中文姓名
    for m in _RE_CN_PERSON_CTX.finditer(text):
        cand = m.group(2)
        if is_valid_cjk_or_latin_name(cand):
            spans.append(EntitySpan(m.start(2), m.end(2), cand, "PERSON", "ner:cn_ctx_person", 0.94))

    # 2. 动作/指代触发的中文姓名
    for m in _RE_CN_PERSON_ACTION.finditer(text):
        cand = m.group(2)
        if is_valid_cjk_or_latin_name(cand):
            spans.append(EntitySpan(m.start(2), m.end(2), cand, "PERSON", "ner:cn_act_person", 0.90))

    # 3. Markdown 表格中的中文姓名
    for m in _RE_CN_PERSON_TABLE.finditer(text):
        cand = m.group(2)
        if is_valid_cjk_or_latin_name(cand):
            spans.append(EntitySpan(m.start(2), m.end(2), cand, "PERSON", "ner:cn_tbl_person", 0.88))

    # 4. 英文姓名（上下文触发）
    for m in _RE_EN_PERSON_CTX.finditer(text):
        cand = m.group(2).strip()
        if cand not in _EN_IGNORE and is_valid_cjk_or_latin_name(cand):
            spans.append(EntitySpan(m.start(2), m.end(2), cand, "PERSON", "ner:en_ctx_person", 0.92))

    # 5. 中国企业全称（可开关）
    if mask_organizations:
        for m in _RE_CN_CORP.finditer(text):
            raw = m.group(0)
            s = m.start()
            trimmed = _CORP_TRIM_PREFIX.sub("", raw)
            # 再剔除头部标点或空白
            lead_diff = len(raw) - len(trimmed)
            s += lead_diff
            trimmed = trimmed.lstrip("：:、，,（( ")
            lead_diff2 = len(raw) - lead_diff - len(trimmed)
            s += lead_diff2
            if len(trimmed) >= 4 and trimmed not in _NON_ENTITY_MACRO_TERMS:
                spans.append(EntitySpan(s, s + len(trimmed), trimmed, "CORP", "ner:cn_corp", 0.95))

    # 6. 中文详细地址（无论是否包含阿拉伯门牌号均支持）
    for m in _RE_CN_ADDRESS.finditer(text):
        addr = m.group(0)
        # 剔除末尾误吞的标点或括号提示
        addr = re.split(r"[（(，,。；;\n]", addr)[0].strip()
        if len(addr) >= 6:
            spans.append(EntitySpan(m.start(), m.start() + len(addr), addr, "ADDRESS", "ner:cn_address", 0.93))

    return spans


def filter_gliner_entities(
    raw_entities: list[dict[str, Any]],
    mask_organizations: bool = True,
    threshold: float = 0.45,
) -> list[EntitySpan]:
    """将 GLiNER 返回的原始实体过滤并标准化为 EntitySpan（已解除原版汉字首字母大写限制）。"""
    spans: list[EntitySpan] = []
    for ent in raw_entities:
        score = float(ent.get("score", 0.0))
        if score < threshold:
            continue
        raw_label = str(ent.get("label", "")).lower().strip()
        label = GLINER_LABEL_MAP.get(raw_label)
        if not label:
            continue
        if label == "CORP" and not mask_organizations:
            continue
        val = str(ent.get("text", "")).strip()
        if not val or val in _NON_ENTITY_MACRO_TERMS or val in _EN_IGNORE:
            continue
        if label == "PERSON" and not is_valid_cjk_or_latin_name(val):
            continue
        if label == "IP" and not validate_ipv4(val):
            continue
        start = int(ent.get("start", -1))
        end = int(ent.get("end", -1))
        if start < 0 or end <= start:
            continue
        spans.append(EntitySpan(start, end, val, label, f"gliner:{raw_label}", score))
    return spans


def detect_via_gliner_http(text: str, settings: GatewaySettings) -> list[EntitySpan]:
    """第 3B 层：调用本地 GLiNER HTTP 守护进程（兼容原版 pii-mask server.py /detect）。"""
    labels = list(GLINER_LABEL_MAP.keys()) if settings.mask_organizations else [
        k for k, v in GLINER_LABEL_MAP.items() if v != "CORP"
    ]
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if settings.gliner_http_token:
        headers["X-Pii-Mask-Key"] = settings.gliner_http_token
    resp = httpx.post(
        f"{settings.gliner_http_url.rstrip('/')}/detect",
        json={"texts": [text], "labels": labels, "threshold": settings.gliner_threshold},
        headers=headers,
        timeout=30.0,
    )
    resp.raise_for_status()
    data = resp.json()
    results = data.get("results", [[]])
    first = results[0] if results else []
    return filter_gliner_entities(first, mask_organizations=settings.mask_organizations, threshold=settings.gliner_threshold)


_LOCAL_LLM_PROMPT = (
    "你是企业内网数据脱敏识别小模型。请从下面文本中找出所有未结构化的敏感实体"
    "（仅限：自然人姓名 PERSON、企业/机构全称或简称 CORP、项目代号 PROJECT、详细地址 ADDRESS）。"
    "严禁标注金融通用术语、宏观机构（如美联储/央行/LPR/A股）、模型名、利率、日期或普通合同编号。"
    "严格输出 JSON 数组，每项格式为 {\"text\":\"原文精确子串\",\"label\":\"PERSON|CORP|PROJECT|ADDRESS\"}；无敏感词输出 []。"
)


def detect_via_local_llm(text: str, settings: GatewaySettings) -> list[EntitySpan]:
    """第 3C 层：对接本地 Ollama / LM Studio / llama.cpp 轻量小模型（如 qwen3:1.7b / qwen3:4b）。"""
    url = f"{settings.local_llm_base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": settings.local_llm_model,
        "temperature": 0.0,
        "stream": False,
        "messages": [
            {"role": "system", "content": _LOCAL_LLM_PROMPT},
            {"role": "user", "content": text},
        ],
    }
    resp = httpx.post(url, json=payload, timeout=settings.local_llm_timeout_s)
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    # 剥离可能的 <think>...</think> 与 markdown 代码块
    content = re.sub(r"<think>[\s\S]*?</think>", "", content).strip()
    m = re.search(r"\[[\s\S]*\]", content)
    if not m:
        return []
    items = json.loads(m.group(0))
    spans: list[EntitySpan] = []
    allowed_labels = {"PERSON", "CORP", "PROJECT", "ADDRESS"}
    for it in items:
        if not isinstance(it, dict):
            continue
        val = str(it.get("text", "")).strip()
        lbl = str(it.get("label", "")).strip().upper()
        if not val or lbl not in allowed_labels or val in _NON_ENTITY_MACRO_TERMS:
            continue
        if lbl == "CORP" and not settings.mask_organizations:
            continue
        if lbl == "PERSON" and not is_valid_cjk_or_latin_name(val):
            continue
        for hit in re.finditer(re.escape(val), text):
            spans.append(EntitySpan(hit.start(), hit.end(), val, lbl, f"local_llm:{settings.local_llm_model}", 0.88))
    return spans
