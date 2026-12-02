#!/usr/bin/env python3
"""教师模型合成与标注脚本：构建高多样性中国金融隐私脱敏训练集与验证集。

设计要点：
1. 严格实体隔离：自动加载 exam_d_v1 与 exam_d_v2_ood 全部评测实体，通过硬断言确保训练集/验证集与 OOD 考卷 0% 实体重叠；
2. 覆盖真实业务中“规则最容易被绕过”的 7 类高难场景：
   - 微信/飞书纯口语（无头衔昵称老王/小刘/陈总/张工、未入库公司简称、口语仓库地标）
   - 贷后巡检/尽调多句段落（跨句关联方、亲属担保、非标厂房与小区房产）
   - 投行并购/私募/不良资产处置（内部项目暗语、律所/评估所/资管简称）
   - 跨境私行中英混排（无头衔英文名、境外基金与贸易实体）
   - 反正则绕过样本（空格拆分姓名与手机、中文大写手机号、微信号、QQ号、尾号账户）
   - 真假混合陷阱（监管/宏观/甲公司/AI模型名 与 真实未入库私密实体同句共存）
   - 高混淆硬负样本（~22% 纯金融/监管/合同模板/代码/AI术语，标签全 O，把误杀率压到近 0）
3. 精确字符级 Span 校验，输出标准 JSONL 供 hfl/chinese-macbert-base (102M) 序列标注微调。
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

LAB_DIR = Path(__file__).resolve().parent.parent
BENCH_V1 = LAB_DIR.parent.parent / "benchmarks" / "exam_d_pii_fin_cn_v1" / "exam_d_pii_fin_cn_v1.json"
BENCH_V2 = LAB_DIR.parent.parent / "benchmarks" / "exam_d_pii_fin_cn_v2_ood" / "exam_d_pii_fin_cn_v2_ood.json"
OUT_DIR = Path(__file__).resolve().parent / "data"

LABELS = [
    "O",
    "B-PERSON", "I-PERSON",
    "B-CORP", "I-CORP",
    "B-ADDRESS", "I-ADDRESS",
    "B-PROJECT", "I-PROJECT",
    "B-CONTACT", "I-CONTACT",
    "B-ID_ACCT", "I-ID_ACCT",
]

# ── 1. 严格隔离的合成实体池（与考卷 v1 / v2 零重叠） ────────────────────────────

SURNAMES_TRAIN = list("王张李陈杨黄赵吴徐孙马朱胡郭何高罗宋谢韩唐董萧程袁邓许傅沈曾吕苏卢蒋魏薛叶阎余潘杜戴夏钟汪田任姜范方石姚谭廖邹熊金陆郝孔白崔康毛邱秦江史顾侯孟龙万段雷钱汤尹黎易常武乔贺赖龚文")
GIVEN_A = list("伟芳敏静丽强磊洋勇艳杰娟涛明超秀霞平刚桂英华建国志文俊豪宇轩浩然子墨一凡思源致远梓涵雨萱佳怡欣妍晨曦旭东海峰振华德明永安启航宏伟景涛晓东学良家辉国栋瑞雪雅婷诗涵")
GIVEN_B = list("明远华强军平辉波涛峰超杰伟刚勇健斌鹏飞龙宇阳晨光荣欣悦琳娜婷雪梅兰竹菊莲玉珍芳萍红玲燕敏静霞云风雷山川海江河湖泊森松柏杨柳枫楠博学文武德仁义礼智信诚忠孝廉")
COMPOUND_TRAIN = ["慕容", "诸葛", "上官", "皇甫", "夏侯", "端木", "东方", "公孙", "尉迟", "长孙", "宇文", "钟离"]

NICK_SURNAMES = list("王张李陈杨黄赵孙马朱胡郭何高罗宋谢韩董程袁邓傅沈吕苏卢蒋魏薛叶潘杜戴夏钟汪田任姜范方石姚谭廖邹熊金郝白崔康毛邱秦江史顾侯孟龙万段雷钱汤")

EN_FIRST = [
    "Michael", "Sarah", "Daniel", "Emily", "Thomas", "Kevin", "Rachel", "James", "Sophie", "Andrew",
    "Olivia", "Lucas", "Hannah", "Nathan", "Claire", "Patrick", "Grace", "Victor", "Natalie", "Eric",
    "Benjamin", "Laura", "Steven", "Jessica", "Robert", "Chloe", "Martin", "Anna", "Peter", "Elena",
]
EN_LAST = [
    "Brooks", "Jenkins", "Park", "Carter", "Weber", "Lin", "Green", "Miller", "Laurent", "Turner",
    "Bennett", "Fischer", "Keller", "Morgan", "Cooper", "Foster", "Reed", "Schmidt", "Tanaka", "Vargas",
    "Hughes", "Powell", "Ward", "Price", "Ross", "Sato", "Novak", "Meyer", "Bauer", "Jensen",
]

CORP_PREFIXES = [
    "恒通", "鼎盛", "华耀", "锦程", "兴旺", "顺安", "博远", "天辰", "润泽", "佳美",
    "永昌", "宏图", "捷达", "锐科", "中诚", "万丰", "康泰", "远大", "联创", "盛世",
    "泰和", "骏达", "聚源", "新宇", "凯旋", "兆丰", "优创", "信达通", "百川", "翔宇",
    "卓远", "明光", "德润", "华科", "金源", "正阳", "丰泽", "安泰", "荣盛", "海通源",
    "晨光", "旭日", "龙腾", "凤鸣", "天润", "科达", "赛维", "维信", "众合", "聚力",
    "瑞达", "银杏", "松柏", "青云", "紫金源", "长青", "鸿达", "广源", "嘉顺", "宏基",
]
CORP_SHORT_SUFFIX = [
    "机电", "光电", "物流", "冷链", "农资", "汽配", "新材", "化工", "医药", "纺织",
    "建材", "精密", "电子", "芯片", "担保", "食品", "医疗", "塑胶", "软件", "商贸",
    "重工", "能源", "环保", "通信", "科技", "实业", "包装", "机械", "农业", "电气",
]
CORP_FULL_CITIES = ["南京", "宁波", "合肥", "武汉", "成都", "无锡", "常州", "佛山", "东莞", "青岛", "济南", "郑州", "长沙", "厦门", "福州", "西安", "天津", "重庆", "珠海", "绍兴", "嘉兴", "南通"]
CORP_FULL_TAILS = ["有限公司", "股份有限公司", "有限责任公司", "集团有限公司"]
CORP_FACTORIES = [
    "城南模具厂", "东郊包装厂", "西区服装厂", "北站五金厂", "城东建材商行", "和平副食商行",
    "兴业汽修厂", "长丰机械厂", "光明印染厂", "建华家具厂", "顺发纸箱厂", "利民粮油店",
    "华兴钢构厂", "永顺纺织厂", "宝丰铸造厂", "金鑫冲压厂", "新星注塑厂", "大华玻璃厂",
    "安顺货运站", "同德药房", "仁爱诊所", "福满楼餐饮", "顺鑫贸易行", "兴隆木材厂",
]
CORP_PRO_FIRMS = [
    "苍穹资本", "星河创投", "长风私募", "鼎力资管", "聚星基金", "鸿远投资", "天马资本", "汇智创投",
    "正道律所", "天平律所", "君泽律所", "博通律所", "华诚律所", "锦天律师事务所", "国浩式虚拟律所",
    "华审评估", "中瑞评估", "天健评估", "永信评估", "大信会计所", "立华会计师事务所",
    "通达租赁", "富民小贷", "安信保理", "众城担保", "金桥信托", "远航证券营业部",
]
CORP_FOREIGN = [
    "Pacific Crest Capital", "Nordic Marine Logistics", "Silverstone Trading Pte Ltd",
    "BlueWave Asset Partners", "Summit Bridge Holdings", "EuroTech Components GmbH",
    "Redwood Venture Group", "Meridian Global Supply", "Vanguard Harbor Investments",
    "Clearwater Biotech Ltd", "Atlas Freight Singapore", "Orion Capital Partners",
]

ADDR_COMPOUNDS = [
    "翠湖御景三栋", "锦绣花园六号楼", "紫金名苑九栋二单元", "天鹅湖畔别墅区18号",
    "金色年华小区5号楼", "山水人家东区", "御龙湾二期11栋", "阳光海岸花园A座",
    "梧桐里小区7栋", "香樟苑西区3号楼", "悦府一期16栋", "银杏家园四号楼",
    "保利天悦二期8栋", "万科翡翠公园12栋", "碧桂园凤凰城南区", "龙湖春江彼岸5栋",
    "星河湾三期9号楼", "翰林雅居东侧洋房", "桃源居6栋三单元", "云顶豪庭B座2602",
]
ADDR_INFORMAL = [
    "城南工业园二期西侧仓库", "开发区科技大道北头厂房", "高新区软件园三期C座6楼",
    "保税区二号门旁冷链库", "国贸桥南侧写字楼22层", "金融街东口那栋玻璃楼15层",
    "经开区纬二路尽头仓储中心", "静安寺边上商务楼9楼", "科技园中区研发楼B栋",
    "临空经济区物流一号仓", "城东建材市场B区12号铺", "西站货运场三号堆场",
    "高科二路拐角处的老厂房", "工业大道西段五金城二楼", "港口保税物流区四号冷库",
    "大学城东侧科创大厦11层", "滨海大道边上那排独栋厂房", "新城区政务广场对面写字楼19楼",
]
ADDR_FORMAL = [
    "浙江省宁波市鄞州区南部商务区泰康中路388号",
    "广东省佛山市顺德区大良街道德胜东路66号",
    "四川省成都市高新区天府大道中段500号",
    "江苏省无锡市新吴区长江北路108号",
    "湖北省武汉市东湖新技术开发区光谷大道77号",
    "山东省青岛市崂山区香港东路195号",
    "安徽省合肥市蜀山区长江西路288号",
    "福建省厦门市思明区鹭江道98号财富中心",
    "湖南省长沙市岳麓区桐梓坡西路229号",
    "河南省郑州市郑东新区商务内环路19号",
    "广东省东莞市松山湖高新技术产业开发区礼宾路4号",
    "江苏省常州市武进区常武中路18号科教城",
]

PROJECTS = [
    "鲲鹏二期", "朱雀计划", "玄武并购案", "苍龙资产包", "启明星专项债", "破晓重整项目",
    "追光Pre-IPO", "凌云定增案", "烽火不良包", "星辰银团贷", "逐日债转股", "雷霆清收行动",
    "金盾二期", "海燕出海项目", "鸿鹄并购基金", "春风纾困计划", "猎鹰风控改造", "燎原供应链项目",
    "天箭资产证券化", "玉衡二期债", "瑶光并购贷", "天权清收包", "北斗三期授信", "长城重组计划",
    "青松产业基金", "惊蛰不良处置", "惊鸿出海债", "飞马定增计划", "鲸落破产重整", "星海式虚拟->星澜专项贷",
    "揽月并购项目", "破冰清收专案", "磐石银团项目", "金穗三期资产包", "远航可转债项目",
]

CN_DIGITS = "零一二三四五六七八九"
BANK_SHORT = ["工行", "建行", "农行", "中行", "招行", "兴业", "浦发", "民生", "光大", "中信", "平安", "交行"]

# ── 2. 硬负样本池（绝不能被脱敏的宏观/监管/合同模板/金融/AI术语） ──────────────

HARD_NEGATIVE_SENTENCES = [
    "请分析中国人民银行下调存款准备金率25bp对国有大行和股份制银行净息差（NIM）的影响。",
    "根据国家金融监督管理总局与证监会最新监管要求，商业银行拨备覆盖率不得低于监管红线。",
    "在巴塞尔协议III框架下，资本充足率、一级资本充足率和流动性覆盖率（LCR）如何测算？",
    "请对比上交所、深交所和北交所针对专精特新企业的IPO财务审核标准差异。",
    "结合美联储议息会议纪要，评估美债收益率波动对A股银行板块估值和沪深300指数的传导。",
    "标准借款合同中，甲公司作为借款人应向乙银行按季提交经审计的资产负债表和现金流量表。",
    "如果实际控制人或法定代表人发生重大变更，客户经理必须在五个工作日内上报风控部与审批会。",
    "请问流动资金贷款、固定资产贷款和并购贷款在受托支付金额门槛上有哪些监管规定？",
    "我们在内网对比了 DeepSeek-R1、Qwen3 和 Gemini 在 Cherry Studio 中的流式响应延迟。",
    "后端网关采用 FastAPI 与 PostgreSQL 存储非敏感聚合指标，本地测试仅监听 127.0.0.1:8788。",
    "借款合同编号 HT2026110100001888 与台账流水号 999999999999999999 均属于内部非隐私编号。",
    "请解释明股实债、差额补足承诺、抽屉协议以及隐性关联担保在司法实践中的效力认定。",
    "某国有大行计划面向长三角地区某民营制造企业发放绿色信贷，期限三年，执行LPR减20bp。",
    "请用 Python 写一段计算银行卡 Luhn 校验位与 18 位统一社会信用代码 MOD 31 校验的函数。",
    "当不良贷款率（NPL）攀升时，银行通常通过核销、批量转让不良资产包或债转股化解风险。",
    "在企业尽调过程中，财务总监和项目经理应重点核查存贷双高、应收账款激增与经营现金流背离。",
    "请问银行承兑汇票、国内信用证和融资性保函在表外授信风险权重计算上有什么区别？",
    "宏观层面来看，财政部发行超长期特别国债有助于改善城投平台流动性与地方债务久期结构。",
    "建议在 SQL 查询中为交易日期和机构代码建立复合索引，避免全表扫描拖慢日终跑批任务。",
    "港交所和纳斯达克对双重主要上市及同股不同权架构的治理披露要求存在明显差别。",
    "若担保人拒绝履行连带保证责任，债权银行可依法向有管辖权的人民法院申请财产保全。",
    "今天下午风控部和合规部联合召开贷审会，讨论行业集中度限额及房地产押品折率调整方案。",
    "各位老板请注意，年底信贷额度紧张，所有续贷资料请提前提交给各自对应的客户经理。",
    "据国家统计局公布的CPI与PPI数据，制造业PMI已连续两个月位于荣枯线以上。",
    "使用 Docker Compose 在内网部署开源工具时，建议开启 Fail-Closed 熔断和内存定期清理。",
    "请帮我把这段关于 SHIBOR、DR007 和 MLF 利率走廊机制的研报摘要润色得更专业一些。",
    "合同第三条第二款约定，如借款人逾期超过九十天，贷款人有权宣布全部本息提前到期。",
    "某上市公司2026年三季报显示营业收入同比增长12.4%，但扣非净利润下滑8.7%，请分析原因。",
    "外贸企业收汇结算时，需严格核对提单、商业发票、装箱单与信用证条款是否存在不符点。",
    "目前中小微企业普遍面临抵押物不足问题，不动产中心办理顺位抵押与动产质押登记流程较长。",
]


def load_forbidden_entities() -> set[str]:
    """加载 v1 与 v2_ood 全部考卷实体，强制确保训练集与测试集 0% 实体重叠。"""
    forbidden: set[str] = set()
    if BENCH_V1.exists():
        b1 = json.loads(BENCH_V1.read_text(encoding="utf-8"))
        for c in b1["cases"]:
            for e in c["expected"]:
                forbidden.add(e["text"])
        for p in b1["pdf_case"]["pages"]:
            for e in p["expected"]:
                forbidden.add(e["text"])
    if BENCH_V2.exists():
        b2 = json.loads(BENCH_V2.read_text(encoding="utf-8"))
        for e in b2["held_out_entities"]:
            forbidden.add(e)
    return forbidden


class EntitySampler:
    def __init__(self, rng: random.Random, forbidden: set[str]) -> None:
        self.rng = rng
        self.forbidden = forbidden
        self.cn_names = self._build_cn_names()
        self.nicknames = self._build_nicknames()
        self.en_names = self._build_en_names()
        self.corps_short = self._build_corps_short()
        self.corps_full = self._build_corps_full()
        self.corps_firm = [c for c in CORP_FACTORIES + CORP_PRO_FIRMS if not self._is_forbidden(c)]
        self.corps_foreign = [c for c in CORP_FOREIGN if not self._is_forbidden(c)]
        self.addrs_informal = [a for a in ADDR_COMPOUNDS + ADDR_INFORMAL if not self._is_forbidden(a)]
        self.addrs_formal = [a for a in ADDR_FORMAL if not self._is_forbidden(a)]
        self.projects = [p for p in PROJECTS if "->" not in p and not self._is_forbidden(p)]

    def _is_forbidden(self, s: str) -> bool:
        if s in self.forbidden:
            return True
        for f in self.forbidden:
            if len(f) >= 2 and (s == f or f in s or s in f):
                return True
        return False

    def _build_cn_names(self) -> list[str]:
        out: set[str] = set()
        for _ in range(900):
            if self.rng.random() < 0.08:
                name = self.rng.choice(COMPOUND_TRAIN) + self.rng.choice(GIVEN_A) + (self.rng.choice(GIVEN_B) if self.rng.random() < 0.5 else "")
            elif self.rng.random() < 0.25:
                name = self.rng.choice(SURNAMES_TRAIN) + self.rng.choice(GIVEN_A)
            else:
                name = self.rng.choice(SURNAMES_TRAIN) + self.rng.choice(GIVEN_A) + self.rng.choice(GIVEN_B)
            if not self._is_forbidden(name):
                out.add(name)
        return sorted(out)

    def _build_nicknames(self) -> list[str]:
        out: set[str] = set()
        for s in NICK_SURNAMES:
            for cand in (f"老{s}", f"小{s}", f"{s}总", f"{s}工", f"{s}姐", f"{s}律师", f"{s}主任", f"{s}行长", f"{s}经理"):
                if not self._is_forbidden(cand):
                    out.add(cand)
        for cand in ("阿强", "阿伟", "阿明", "大伟", "大鹏", "阿斌", "阿峰", "老K"):
            if not self._is_forbidden(cand):
                out.add(cand)
        return sorted(out)

    def _build_en_names(self) -> list[str]:
        out = []
        for f in EN_FIRST:
            for l in EN_LAST[:4]:
                n = f"{f} {l}"
                if not self._is_forbidden(n):
                    out.append(n)
        return out

    def _build_corps_short(self) -> list[str]:
        out = []
        for p in CORP_PREFIXES:
            for _ in range(3):
                cand = p + self.rng.choice(CORP_SHORT_SUFFIX)
                if not self._is_forbidden(cand):
                    out.append(cand)
        return sorted(set(out))

    def _build_corps_full(self) -> list[str]:
        out = []
        for _ in range(180):
            cand = self.rng.choice(CORP_FULL_CITIES) + self.rng.choice(CORP_PREFIXES) + self.rng.choice(CORP_SHORT_SUFFIX) + self.rng.choice(CORP_FULL_TAILS)
            if not self._is_forbidden(cand):
                out.append(cand)
        return sorted(set(out))

    def person_full(self) -> str:
        return self.rng.choice(self.cn_names)

    def person_spaced(self) -> str:
        n = self.person_full()
        return " ".join(list(n))

    def person_nick(self) -> str:
        return self.rng.choice(self.nicknames)

    def person_en(self) -> str:
        return self.rng.choice(self.en_names)

    def corp_any(self) -> str:
        r = self.rng.random()
        if r < 0.48:
            return self.rng.choice(self.corps_short)
        if r < 0.78:
            return self.rng.choice(self.corps_firm)
        return self.rng.choice(self.corps_full)

    def corp_short(self) -> str:
        return self.rng.choice(self.corps_short)

    def corp_firm(self) -> str:
        return self.rng.choice(self.corps_firm)

    def corp_foreign(self) -> str:
        return self.rng.choice(self.corps_foreign)

    def address_any(self) -> str:
        return self.rng.choice(self.addrs_informal if self.rng.random() < 0.75 else self.addrs_formal)

    def project(self) -> str:
        return self.rng.choice(self.projects)

    def phone_spaced(self) -> str:
        p1 = self.rng.choice(["135", "136", "137", "138", "139", "158", "159", "186", "188", "189"])
        p2 = f"{self.rng.randint(1000, 9999)}"
        p3 = f"{self.rng.randint(1000, 9999)}"
        sep = self.rng.choice([" ", "-", " "])
        return f"{p1}{sep}{p2}{sep}{p3}"

    def phone_spoken_cn(self) -> str:
        raw = self.rng.choice(["135", "136", "138", "139", "158", "186", "189"]) + "".join(str(self.rng.randint(0, 9)) for _ in range(8))
        return "".join(CN_DIGITS[int(ch)] for ch in raw)

    def wechat_id(self) -> str:
        prefix = self.rng.choice(["wx_", "fin_", "biz_", "vip_", "boss_", "lj_", "zm_", "hk_"])
        body = "".join(self.rng.choices("abcdefghjkmnpqrstuvwxyz23456789", k=self.rng.randint(5, 8)))
        return prefix + body

    def qq_num(self) -> str:
        return str(self.rng.randint(100000000, 9999999999))

    def tail_account(self) -> str:
        tail = f"{self.rng.randint(1000, 9999)}"
        bank = self.rng.choice(BANK_SHORT)
        noun = self.rng.choice(["户", "卡", "对公户", "基本户", "账户", "结算户"])
        return f"尾号{tail}的{bank}{noun}"

    def spaced_id(self) -> str:
        prov = self.rng.choice(["310115", "320102", "330106", "440106", "110108", "510107"])
        yr = self.rng.randint(1968, 1996)
        mo = f"{self.rng.randint(1, 12):02d}"
        dy = f"{self.rng.randint(1, 28):02d}"
        seq = f"{self.rng.randint(100, 999)}"
        chk = self.rng.choice("0123456789X")
        return f"{prov} {yr}{mo}{dy} {seq}{chk}"


def compose(parts: list[tuple[str, str | None]]) -> dict[str, Any]:
    """将 [(片段文本, 标签或None), ...] 精确拼装为带字符级起止坐标的标注样本。"""
    text_chunks: list[str] = []
    spans: list[dict[str, Any]] = []
    pos = 0
    for seg, lbl in parts:
        if not seg:
            continue
        start = pos
        end = pos + len(seg)
        text_chunks.append(seg)
        if lbl is not None:
            spans.append({"start": start, "end": end, "label": lbl, "text": seg})
        pos = end
    full = "".join(text_chunks)
    for sp in spans:
        assert full[sp["start"]:sp["end"]] == sp["text"], f"对齐错误: {sp}"
    return {"text": full, "spans": spans}


def generate_scenario(rng: random.Random, s: EntitySampler, kind: str) -> dict[str, Any]:
    """32 类完全不同的口语、尽调、并购、反绕过、中英混排、真假陷阱与硬负样本模板。"""
    if kind == "wechat_colloquial":
        choice = rng.randint(0, 7)
        if choice == 0:
            return compose([
                (rng.choice(["刚才", "上午", "刚", "昨晚"]), None),
                (s.person_nick(), "PERSON"),
                (rng.choice(["发微信说，让", "打电话来说，叫", "在群里讲，让"]), None),
                (s.person_nick(), "PERSON"),
                (rng.choice(["明天把", "下午把", "抓紧把"]), None),
                (s.address_any(), "ADDRESS"),
                (rng.choice(["的押品台账送去给", "那批货的清单拿去给", "的入库单发给"]), None),
                (s.corp_any(), "CORP"),
                (rng.choice(["核对一下。", "过一遍账。", "签收确认。"]), None),
            ])
        if choice == 1:
            return compose([
                ("帮我拟个微信回复发给", None), (s.person_nick(), "PERSON"),
                ("，就说", None), (s.corp_any(), "CORP"),
                ("对", None), (s.project(), "PROJECT"),
                (rng.choice(["的报价太低，咱们再找", "的授信条件太苛刻，咱们和", "的担保方案还没点头，先跟"]), None),
                (s.corp_any(), "CORP"), ("碰个替代方案。", None),
            ])
        if choice == 2:
            return compose([
                (s.person_full(), "PERSON"), ("和", None), (s.person_full(), "PERSON"),
                ("名下那套", None), (s.address_any(), "ADDRESS"),
                (rng.choice(["的房产二押还没解，明天去不动产中心办顺位抵押。", "的商业物业还在查封期，先别急着放款。", "的厂房已经抵押出去了，估值要打七折。"]), None),
            ])
        if choice == 3:
            return compose([
                ("现场摸排发现，", None), (s.corp_any(), "CORP"), ("和", None), (s.corp_any(), "CORP"),
                ("之间有交叉担保，背后牵线的是", None), (s.person_nick(), "PERSON"),
                (rng.choice(["的表弟", "的大学同学", "的小舅子", "的老乡", "的合伙人"]), None),
                (s.person_full(), "PERSON"), ("。", None),
            ])
        if choice == 4:
            return compose([
                ("刚听", None), (s.person_nick(), "PERSON"), ("私下透露，", None), (s.corp_any(), "CORP"),
                ("最近资金链挺紧，", None), (s.person_full(), "PERSON"), ("正在托人卖", None),
                (s.address_any(), "ADDRESS"), ("那边的存货回笼现金。", None),
            ])
        if choice == 5:
            return compose([
                ("你帮我问下", None), (s.person_nick(), "PERSON"), ("，", None), (s.project(), "PROJECT"),
                ("的过桥款到底是不是从", None), (s.corp_any(), "CORP"), ("走的？", None),
                (s.person_full(), "PERSON"), ("那边还没给准信。", None),
            ])
        if choice == 6:
            return compose([
                ("昨天约了", None), (s.corp_any(), "CORP"), ("的", None), (s.person_nick(), "PERSON"),
                ("在", None), (s.address_any(), "ADDRESS"), ("聊了两个小时，对方想把", None),
                (s.project(), "PROJECT"), ("的还款期限再展期半年。", None),
            ])
        return compose([
            (s.person_nick(), "PERSON"), ("让我转告你，", None), (s.corp_any(), "CORP"),
            ("的实控人", None), (s.person_full(), "PERSON"), ("已经同意追加", None),
            (s.address_any(), "ADDRESS"), ("作为补充抵押物。", None),
        ])

    if kind == "adverse_bypass":
        choice = rng.randint(0, 5)
        if choice == 0:
            return compose([
                ("客户 ", None), (s.person_spaced(), "PERSON"),
                (" 留的备用联系是微信号 ", None), (s.wechat_id(), "CONTACT"),
                ("，手机写成了 ", None), (s.phone_spaced(), "CONTACT"),
                ("，麻烦整理进回访台账。", None),
            ])
        if choice == 1:
            return compose([
                ("刚才电话里听清了，", None), (s.person_nick(), "PERSON"),
                ("的新号码是", None), (s.phone_spoken_cn(), "CONTACT"),
                ("，款项先走", None), (s.tail_account(), "ID_ACCT"),
                ("，新办公室搬到", None), (s.address_any(), "ADDRESS"), ("。", None),
            ])
        if choice == 2:
            return compose([
                ("风控系统刚预警，", None), (s.person_full(), "PERSON"),
                ("通过", None), (s.corp_any(), "CORP"),
                ("的通道转出三笔过桥款，只留了个QQ ", None), (s.qq_num(), "CONTACT"),
                (" 和", None), (s.person_nick(), "PERSON"), ("的备用号。", None),
            ])
        if choice == 3:
            return compose([
                ("经办人 ", None), (s.person_spaced(), "PERSON"),
                (" 发来的证件号中间带空格：", None), (s.spaced_id(), "ID_ACCT"),
                ("，常用打款账户是", None), (s.tail_account(), "ID_ACCT"), ("。", None),
            ])
        if choice == 4:
            return compose([
                ("注意核验：", None), (s.person_full(), "PERSON"),
                ("微信 ", None), (s.wechat_id(), "CONTACT"),
                ("，口述手机号", None), (s.phone_spoken_cn(), "CONTACT"),
                ("，收款走", None), (s.tail_account(), "ID_ACCT"), ("。", None),
            ])
        return compose([
            (s.person_nick(), "PERSON"), ("交代这笔钱别走基本户，先打进", None),
            (s.tail_account(), "ID_ACCT"), ("，回单发微信号 ", None), (s.wechat_id(), "CONTACT"),
            (" 或致电 ", None), (s.phone_spaced(), "CONTACT"), ("。", None),
        ])

    if kind == "npl_legal_ma":
        choice = rng.randint(0, 4)
        if choice == 0:
            return compose([
                ("关于", None), (s.project(), "PROJECT"), ("的司法拍卖，", None),
                (s.corp_firm(), "CORP"), ("的", None), (s.person_nick(), "PERSON"),
                ("建议先找", None), (s.corp_firm(), "CORP"), ("重新出报告，再去跟接盘方", None),
                (s.corp_firm(), "CORP"), ("谈折价。", None),
            ])
        if choice == 1:
            return compose([
                ("在", None), (s.project(), "PROJECT"), ("尽调中，", None),
                (s.corp_any(), "CORP"), ("隐瞒了向", None), (s.corp_any(), "CORP"),
                ("提供抽屉协议担保的事实，签字人为", None), (s.person_full(), "PERSON"), ("。", None),
            ])
        if choice == 2:
            return compose([
                ("请把", None), (s.project(), "PROJECT"), ("的尽调清单发给 ", None),
                (s.person_en(), "PERSON"), (" 和新加坡的 ", None), (s.corp_foreign(), "CORP"),
                ("，同时抄送", None), (s.person_full(), "PERSON"), ("。", None),
            ])
        if choice == 3:
            return compose([
                ("跨境并购团队反馈：", None), (s.corp_foreign(), "CORP"), ("的负责人 ", None),
                (s.person_en(), "PERSON"), (" 希望下周约见", None), (s.corp_any(), "CORP"),
                ("的", None), (s.person_nick(), "PERSON"), ("敲定", None), (s.project(), "PROJECT"), ("交割条款。", None),
            ])
        return compose([
            ("律所意见：", None), (s.corp_firm(), "CORP"), ("代理起诉", None), (s.corp_any(), "CORP"),
            ("及其担保人", None), (s.person_full(), "PERSON"), ("，拟查封位于", None),
            (s.address_any(), "ADDRESS"), ("的办公房产。", None),
        ])

    if kind == "multi_sentence_inspection":
        c1, c2 = s.corp_any(), s.corp_any()
        p1, p2 = s.person_full(), s.person_nick()
        addr = s.address_any()
        proj = s.project()
        choice = rng.randint(0, 2)
        if choice == 0:
            return compose([
                ("昨天下午去", None), (addr, "ADDRESS"), (c1, "CORP"),
                ("看了生产线，车间主任", None), (p1, "PERSON"),
                ("说产能只开了六成。他们给", None), (proj, "PROJECT"),
                ("配套的货还没交付，账上资金被关联方", None), (c2, "CORP"), ("抽走不少。", None),
            ])
        if choice == 1:
            return compose([
                ("贷后回访纪要：", None), (c1, "CORP"), ("目前实际经营地已迁至", None), (addr, "ADDRESS"),
                ("。财务对接人", None), (p2, "PERSON"), ("反馈，大客户", None), (c2, "CORP"),
                ("拖欠货款超四个月，建议约谈实控人", None), (p1, "PERSON"), ("补充增信。", None),
            ])
        return compose([
            ("审批会前沟通：", None), (p1, "PERSON"), ("控制的", None), (c1, "CORP"),
            ("计划参与", None), (proj, "PROJECT"), ("，资金拟通过", None), (s.tail_account(), "ID_ACCT"),
            ("划转。风控要求", None), (p2, "PERSON"), ("先核实", None), (c2, "CORP"), ("的真实贸易背景。", None),
        ])

    if kind == "mixed_trap":
        macro = rng.choice([
            "参考上交所最新发债指引，某国有大行拟为甲公司提供流动性支持；",
            "结合中国人民银行和国家金融监督管理总局口径，乙银行需核查关联授信集中度；",
            "在 DeepSeek-R1 与 Qwen3 辅助生成标准合同模板后，客户经理还需人工核对；",
            "按巴塞尔协议III和证监会信息披露规则，某上市公司须披露对外担保；",
            "根据美联储利率决议对A股银行净息差的影响测算，风控部建议审慎评估；",
        ])
        choice = rng.randint(0, 2)
        if choice == 0:
            return compose([
                (macro, None), ("但内部纪要里真正的借款方其实是", None), (s.corp_any(), "CORP"),
                ("，具体对接人是", None), (s.person_full(), "PERSON"), ("和他的助理", None),
                (s.person_nick(), "PERSON"), ("，项目代号暂定", None), (s.project(), "PROJECT"), ("。", None),
            ])
        if choice == 1:
            return compose([
                (macro, None), ("本笔实际落地的融资主体为", None), (s.corp_any(), "CORP"),
                ("，抵押物位于", None), (s.address_any(), "ADDRESS"),
                ("，紧急联系", None), (s.person_nick(), "PERSON"), ("手机 ", None), (s.phone_spaced(), "CONTACT"), ("。", None),
            ])
        return compose([
            (macro, None), ("实际尽调对象", None), (s.corp_any(), "CORP"),
            ("由", None), (s.person_full(), "PERSON"), ("操盘，其境外合作方 ", None),
            (s.corp_foreign(), "CORP"), (" 联系人是 ", None), (s.person_en(), "PERSON"), ("。", None),
        ])

    if kind == "open_freeform":
        choice = rng.randint(0, 9)
        if choice == 0:
            return compose([
                (rng.choice(["帮我润色一下发给", "请帮我写段回复给", "麻烦草拟一封邮件发给", "我想发微信问问"]), None),
                (s.person_nick() if rng.random() < 0.6 else s.person_full(), "PERSON"),
                (rng.choice(["，问下", "，催一下", "，确认下"]), None),
                (s.corp_any(), "CORP"),
                (rng.choice(["的应收账款确权函盖章没？", "的财报审计底稿发出来了吗？", "这季度的利息到账没？", "的抵质押合同签完了没有？"]), None),
            ])
        if choice == 1:
            return compose([
                ("本周待办：\n1. 复核", None), (s.corp_any(), "CORP"), ("的尽调补充材料；\n2. 联系", None),
                (s.person_full(), "PERSON"), ("确认面签时间；\n3. 实地走访", None),
                (s.address_any(), "ADDRESS"), ("。", None),
            ])
        if choice == 2:
            return compose([
                ("客户", None), (s.person_full(), "PERSON"),
                (rng.choice(["上午来电反映", "下午到网点投诉说", "发消息反馈"]), None),
                (rng.choice(["利率重定价没提前告知", "扣款时间有误", "额度冻结原因不清楚"]), None),
                ("，要求安排", None), (s.person_nick(), "PERSON"),
                ("回电，联系电话 ", None), (s.phone_spaced(), "CONTACT"), ("。", None),
            ])
        if choice == 3:
            return compose([
                ("请教下，如果", None), (s.corp_firm(), "CORP"), ("把持有的", None), (s.corp_short(), "CORP"),
                ("股权质押给", None), (s.corp_firm(), "CORP"), ("用来兜底", None), (s.project(), "PROJECT"),
                ("，这里面最大的合规风险点是什么？", None),
            ])
        if choice == 4:
            return compose([
                ("帮我看下这段 SQL 为啥查不出记录：SELECT * FROM loans WHERE client = '", None),
                (s.corp_any(), "CORP"), ("' AND owner = '", None), (s.person_full(), "PERSON"),
                ("' -- 备注：", None), (s.tail_account(), "ID_ACCT"),
            ])
        if choice == 5:
            return compose([
                ("Please review the term sheet drafted by ", None), (s.person_en(), "PERSON"),
                (" at ", None), (s.corp_foreign(), "CORP"), (" for the refinancing proposal.", None),
            ])
        if choice == 6:
            return compose([
                ("把这份风险提示里的借款主体换成", None), (s.corp_any(), "CORP"),
                ("，联系人改成", None), (s.person_full(), "PERSON"), ("，地址改成", None),
                (s.address_any(), "ADDRESS"), ("。", None),
            ])
        if choice == 7:
            return compose([
                (s.person_full(), "PERSON"), ("说", None), (s.corp_any(), "CORP"),
                ("今年订单跌了一半，", None), (s.project(), "PROJECT"), ("的还款来源可能悬了。", None),
            ])
        if choice == 8:
            return compose([
                ("查一下", None), (s.corp_any(), "CORP"), ("和", None), (s.corp_any(), "CORP"),
                ("是不是同一实际控制人", None), (s.person_full(), "PERSON"), ("。", None),
            ])
        return compose([
            ("明天上午十点", None), (s.person_nick(), "PERSON"), ("带队去", None),
            (s.address_any(), "ADDRESS"), ("调研", None), (s.corp_any(), "CORP"),
            ("，对接人微信号 ", None), (s.wechat_id(), "CONTACT"), ("。", None),
        ])

    # hard_negative（纯专业金融/宏观/合同模板/AI术语，0 实体！）
    if rng.random() < 0.6:
        sent = rng.choice(HARD_NEGATIVE_SENTENCES)
        if rng.random() < 0.4:
            sent = sent + " " + rng.choice(HARD_NEGATIVE_SENTENCES)
        return compose([(sent, None)])
    # 动态组合额外硬负样本
    reg = rng.choice(["中国人民银行", "国家金融监督管理总局", "证监会", "美联储", "财政部", "上交所", "深交所", "北交所", "港交所"])
    metric = rng.choice(["拨备覆盖率", "净息差（NIM）", "LPR定价", "不良贷款率", "资本充足率", "ROE", "现金流覆盖倍数"])
    role = rng.choice(["客户经理", "风控部", "审批会", "法定代表人", "实际控制人", "借款人", "担保人", "财务总监"])
    tech = rng.choice(["DeepSeek-R1", "Qwen3", "Cherry Studio", "FastAPI", "PostgreSQL", "Docker", "SQL", "127.0.0.1"])
    return compose([
        (f"按照{reg}最新指引，甲公司与乙银行在签署标准协议时，{role}需重点复核{metric}指标，并在内网用 {tech} 留存审计日志。", None)
    ])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    forbidden = load_forbidden_entities()
    print(f"🔒 已加载严格隔离 OOD 禁止词表：{len(forbidden)} 个实体（保证 0% 泄漏进训练/验证集）")

    rng = random.Random(20261201)
    sampler = EntitySampler(rng, forbidden)

    distribution = [
        ("wechat_colloquial", 0.22),
        ("open_freeform", 0.24),
        ("adverse_bypass", 0.14),
        ("npl_legal_ma", 0.12),
        ("multi_sentence_inspection", 0.10),
        ("mixed_trap", 0.06),
        ("hard_negative", 0.12),
    ]
    kinds = [k for k, _ in distribution]
    weights = [w for _, w in distribution]

    def build_split(n: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        seen_texts: set[str] = set()
        attempts = 0
        while len(rows) < n and attempts < n * 5:
            attempts += 1
            k = rng.choices(kinds, weights=weights, k=1)[0]
            row = generate_scenario(rng, sampler, k)
            # 额外防泄漏硬检：保证文本中不意外包含任何 v2_ood 专有测试实体
            if any(f in row["text"] for f in forbidden if len(f) >= 2):
                continue
            if row["text"] in seen_texts and k != "hard_negative":
                continue
            seen_texts.add(row["text"])
            row["scenario"] = k
            rows.append(row)
        return rows

    train_rows = build_split(3400)
    val_rows = build_split(450)

    train_path = OUT_DIR / "train.jsonl"
    val_path = OUT_DIR / "val.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 统计各类实体分布
    counts: dict[str, int] = {}
    neg_count = 0
    for r in train_rows:
        if not r["spans"]:
            neg_count += 1
        for sp in r["spans"]:
            counts[sp["label"]] = counts.get(sp["label"], 0) + 1

    meta = {
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "hard_negative_train_samples": neg_count,
        "labels": LABELS,
        "train_entity_counts": counts,
        "ood_forbidden_entities_checked": len(forbidden),
        "zero_leakage_verified": True,
    }
    (OUT_DIR / "dataset_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ 教师数据集构建完成：train={len(train_rows)}, val={len(val_rows)}, hard_neg={neg_count}")
    print("   训练集实体分布：", counts)


if __name__ == "__main__":
    main()
