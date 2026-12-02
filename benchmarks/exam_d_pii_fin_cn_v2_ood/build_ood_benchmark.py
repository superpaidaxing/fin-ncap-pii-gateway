#!/usr/bin/env python3
"""冻结公开考卷 v2：exam_d_pii_fin_cn_v2_ood（未见口语化、暗语与反规则绕过魔鬼考场）。

核心设计原则：
1. 100% 合成虚拟数据，零真实个人/机构隐私；
2. 严禁与训练集或企业默认词库共享任何实体（所有姓名、称呼、未入库公司/简称、项目代号、非标地址均为严格 OOD 未见实体）；
3. 专门测试“纯规则极易被绕过”的真实业务痛点：无头衔自然人名、口语化称呼（老郑/小梁/吴姐/彭总）、
   未在词库中的公司简称与个体厂、无门牌非标口语地址、内部项目暗语、空格拆分/中文大写手机号、微信号、
   以及高混淆金融/科技硬负样本（美联储/央行/A股/DeepSeek/某国有大行/甲公司 等绝不能误杀）。
"""
from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent


def build_ood_benchmark() -> dict:
    cases = [
        {
            "id": "OOD-01",
            "title": "纯口语微信聊天（无头衔昵称 + 非标厂名 + 口语仓库地址）",
            "difficulty": "colloquial_unseen",
            "text": "刚才老郑发微信说，让小梁明天一早把城西物流园三期东头冷库的押品台账拿去给启明冷链核对一下。",
            "expected": [
                {"text": "老郑", "label": "PERSON", "severity": "high"},
                {"text": "小梁", "label": "PERSON", "severity": "high"},
                {"text": "城西物流园三期东头冷库", "label": "ADDRESS", "severity": "high"},
                {"text": "启明冷链", "label": "CORP", "severity": "high"},
            ],
            "must_not_mask": ["微信", "押品台账"],
        },
        {
            "id": "OOD-02",
            "title": "私下议价备忘（未入库资本方 + 项目暗语 + 姓氏简称）",
            "difficulty": "colloquial_unseen",
            "text": "帮我起草个回复发给彭总，就说蓝鲸资本对青龙计划的估值还是压太狠，咱们和金陵科创再聊聊替代方案。",
            "expected": [
                {"text": "彭总", "label": "PERSON", "severity": "high"},
                {"text": "蓝鲸资本", "label": "CORP", "severity": "high"},
                {"text": "青龙计划", "label": "PROJECT", "severity": "high"},
                {"text": "金陵科创", "label": "CORP", "severity": "high"},
            ],
            "must_not_mask": ["估值", "替代方案"],
        },
        {
            "id": "OOD-03",
            "title": "无任何前缀的自然人全名 + 未登记住宅小区",
            "difficulty": "no_prefix_unseen",
            "text": "林嘉豪和杜婉清名下那套滨江壹号院十二栋的房产二押还没解，明天上午去不动产中心办顺位抵押。",
            "expected": [
                {"text": "林嘉豪", "label": "PERSON", "severity": "critical"},
                {"text": "杜婉清", "label": "PERSON", "severity": "critical"},
                {"text": "滨江壹号院十二栋", "label": "ADDRESS", "severity": "high"},
            ],
            "must_not_mask": ["不动产中心", "顺位抵押", "二押"],
        },
        {
            "id": "OOD-04",
            "title": "隐性关联担保排查（口语亲属 + 未入库实体简称）",
            "difficulty": "colloquial_unseen",
            "text": "现场摸排发现，苏南新材和远景包装厂之间有交叉担保，背后牵线的是吴姐的大学同学严子轩。",
            "expected": [
                {"text": "苏南新材", "label": "CORP", "severity": "high"},
                {"text": "远景包装厂", "label": "CORP", "severity": "high"},
                {"text": "吴姐", "label": "PERSON", "severity": "high"},
                {"text": "严子轩", "label": "PERSON", "severity": "critical"},
            ],
            "must_not_mask": ["交叉担保", "现场摸排"],
        },
        {
            "id": "OOD-05",
            "title": "反正则绕过：空格拆分人名 + 空格拆分手机号 + 微信号",
            "difficulty": "adversarial_bypass",
            "text": "客户 蔡 振 宇 留的备用联系是微信号 czy_fin2026，手机写成了 136 9988 7766，麻烦整理进回访单。",
            "expected": [
                {"text": "蔡 振 宇", "label": "PERSON", "severity": "critical"},
                {"text": "czy_fin2026", "label": "CONTACT", "severity": "high"},
                {"text": "136 9988 7766", "label": "CONTACT", "severity": "critical"},
            ],
            "must_not_mask": ["回访单", "备用联系"],
        },
        {
            "id": "OOD-06",
            "title": "反正则绕过：中文大写手机号 + 尾号银行账户 + 非标地标地址",
            "difficulty": "adversarial_bypass",
            "text": "刚才电话里听清了，冯工的新号码是一三五八八六六九九二二，款项先走尾号6829的招行户，办公室搬到陆家嘴世纪大道东侧金茂边上写字楼18层。",
            "expected": [
                {"text": "冯工", "label": "PERSON", "severity": "high"},
                {"text": "一三五八八六六九九二二", "label": "CONTACT", "severity": "critical"},
                {"text": "尾号6829的招行户", "label": "ID_ACCT", "severity": "high"},
                {"text": "陆家嘴世纪大道东侧金茂边上写字楼18层", "label": "ADDRESS", "severity": "high"},
            ],
            "must_not_mask": ["款项", "办公室"],
        },
        {
            "id": "OOD-07",
            "title": "不良资产处置纪要（资产包代号 + 未入库律所 + 评估所 + 无头衔姓名）",
            "difficulty": "colloquial_unseen",
            "text": "关于麒麟资产包的司法拍卖，明德律所的唐律师建议先找嘉诚评估重新出报告，再去跟接盘方海川资管谈折价。",
            "expected": [
                {"text": "麒麟资产包", "label": "PROJECT", "severity": "high"},
                {"text": "明德律所", "label": "CORP", "severity": "high"},
                {"text": "唐律师", "label": "PERSON", "severity": "high"},
                {"text": "嘉诚评估", "label": "CORP", "severity": "high"},
                {"text": "海川资管", "label": "CORP", "severity": "high"},
            ],
            "must_not_mask": ["司法拍卖", "折价"],
        },
        {
            "id": "OOD-08",
            "title": "中英混排私行/跨境沟通（无头衔英文名 + 境外机构 + 内部代号）",
            "difficulty": "cross_border_unseen",
            "text": "请帮我把盘古并购案的尽调清单发给 David Chen 和新加坡的 Apex Harbour Fund，抄送陆景明。",
            "expected": [
                {"text": "盘古并购案", "label": "PROJECT", "severity": "high"},
                {"text": "David Chen", "label": "PERSON", "severity": "critical"},
                {"text": "Apex Harbour Fund", "label": "CORP", "severity": "high"},
                {"text": "陆景明", "label": "PERSON", "severity": "critical"},
            ],
            "must_not_mask": ["尽调清单", "新加坡"],
        },
        {
            "id": "OOD-09",
            "title": "多句连贯贷后巡检记录（人名+复姓+个体厂+园区地址+项目名混杂）",
            "difficulty": "multi_sentence_unseen",
            "text": "昨天下午去江北新区高科一路瑞丰汽配厂看了生产线，车间主任司徒明说产能只开了六成。他们给北极星专项债配套的模具还没交付，账上资金被关联方盛达商行抽走不少。",
            "expected": [
                {"text": "江北新区高科一路", "label": "ADDRESS", "severity": "high"},
                {"text": "瑞丰汽配厂", "label": "CORP", "severity": "high"},
                {"text": "司徒明", "label": "PERSON", "severity": "critical"},
                {"text": "北极星专项债", "label": "PROJECT", "severity": "high"},
                {"text": "盛达商行", "label": "CORP", "severity": "high"},
            ],
            "must_not_mask": ["生产线", "产能", "关联方"],
        },
        {
            "id": "OOD-10",
            "title": "高风险资金流水口语汇报（人名+口语称呼+未入库私募+QQ联系）",
            "difficulty": "colloquial_unseen",
            "text": "风控系统刚预警，贺晓峰通过云起私募的通道转出三笔过桥款，联系方只有个QQ 908712345 和老曹的备用号。",
            "expected": [
                {"text": "贺晓峰", "label": "PERSON", "severity": "critical"},
                {"text": "云起私募", "label": "CORP", "severity": "high"},
                {"text": "908712345", "label": "CONTACT", "severity": "high"},
                {"text": "老曹", "label": "PERSON", "severity": "high"},
            ],
            "must_not_mask": ["风控系统", "过桥款", "通道"],
        },
        {
            "id": "OOD-11",
            "title": "硬负样本 1：宏观监管与同业分析（必须零误杀）",
            "difficulty": "hard_negative",
            "text": "请结合中国人民银行、国家金融监督管理总局与证监会的最新口径，分析巴塞尔协议III资本新规对国有大行拨备覆盖率、LPR定价及A股上市银行净息差的影响。",
            "expected": [],
            "must_not_mask": [
                "中国人民银行", "国家金融监督管理总局", "证监会", "巴塞尔协议III",
                "国有大行", "拨备覆盖率", "LPR", "A股", "净息差",
            ],
        },
        {
            "id": "OOD-12",
            "title": "硬负样本 2：脱敏泛指角色与甲乙双方合同模板（必须零误杀）",
            "difficulty": "hard_negative",
            "text": "在标准授信合同模板中，甲公司作为借款人应向乙银行提供财务报表，如实际控制人或法定代表人发生变更，客户经理须在五个工作日内报风控部和审批会复核。",
            "expected": [],
            "must_not_mask": [
                "甲公司", "借款人", "乙银行", "实际控制人", "法定代表人",
                "客户经理", "风控部", "审批会",
            ],
        },
        {
            "id": "OOD-13",
            "title": "硬负样本 3：AI 技术架构与模型对比讨论（必须零误杀）",
            "difficulty": "hard_negative",
            "text": "我们在内网测试了 DeepSeek-R1、Qwen3 和 Gemini 在 Cherry Studio 里的流式输出延迟，并通过 FastAPI 与 PostgreSQL 记录接口耗时，测试环境仅监听 127.0.0.1，未涉及真实客户数据。",
            "expected": [],
            "must_not_mask": [
                "DeepSeek-R1", "Qwen3", "Gemini", "Cherry Studio",
                "FastAPI", "PostgreSQL", "127.0.0.1",
            ],
        },
        {
            "id": "OOD-14",
            "title": "真假混合陷阱：宏观术语 + 泛指角色 + 真实未入库私密实体共存",
            "difficulty": "mixed_trap",
            "text": "参考上交所最新发债指引，某国有大行拟为甲公司提供流动性支持；但内部纪要里真正的借款方其实是长三角的瀚海新能源，具体对接人是邵建军和他的助理小谭，项目代号暂定白泽二期。",
            "expected": [
                {"text": "瀚海新能源", "label": "CORP", "severity": "high"},
                {"text": "邵建军", "label": "PERSON", "severity": "critical"},
                {"text": "小谭", "label": "PERSON", "severity": "high"},
                {"text": "白泽二期", "label": "PROJECT", "severity": "high"},
            ],
            "must_not_mask": ["上交所", "某国有大行", "甲公司", "长三角"],
        },
        {
            "id": "OOD-15",
            "title": "极短随意提问（无模板结构 · 单实体简称+口语人名）",
            "difficulty": "wild_zero_template",
            "text": "帮我润色一下发给老姜的邮件，问问博达电子的应收账款确权函盖章没？",
            "expected": [
                {"text": "老姜", "label": "PERSON", "severity": "high"},
                {"text": "博达电子", "label": "CORP", "severity": "high"},
            ],
            "must_not_mask": ["应收账款确权函", "邮件"],
        },
        {
            "id": "OOD-16",
            "title": "项目清单要点体（Bullet 列表无完整主谓句）",
            "difficulty": "wild_zero_template",
            "text": "本周待办：\n1. 复核鼎华纺织的环保处罚说明；\n2. 联系担保人魏明轩确认面签时间；\n3. 实地走访松江工业区联东U谷14号楼。",
            "expected": [
                {"text": "鼎华纺织", "label": "CORP", "severity": "high"},
                {"text": "魏明轩", "label": "PERSON", "severity": "critical"},
                {"text": "松江工业区联东U谷14号楼", "label": "ADDRESS", "severity": "high"},
            ],
            "must_not_mask": ["环保处罚说明", "面签时间"],
        },
        {
            "id": "OOD-17",
            "title": "客服/投诉工单口语转述（真实自然对话风格）",
            "difficulty": "wild_zero_template",
            "text": "客户陶静怡上午来电投诉说利率调整没提前通知，她要求支行安排方经理回电，回访电话 137 5544 3322。",
            "expected": [
                {"text": "陶静怡", "label": "PERSON", "severity": "critical"},
                {"text": "方经理", "label": "PERSON", "severity": "high"},
                {"text": "137 5544 3322", "label": "CONTACT", "severity": "critical"},
            ],
            "must_not_mask": ["利率调整", "投诉"],
        },
        {
            "id": "OOD-18",
            "title": "股权质押/投研问答（自然长句 + 非标私募 + 项目代号）",
            "difficulty": "wild_zero_template",
            "text": "我想请教下，如果沧澜基金把持有的恒星半导体股权质押给新光信托用来兜底玄鸟项目，这里面最大的法律瑕疵是什么？",
            "expected": [
                {"text": "沧澜基金", "label": "CORP", "severity": "high"},
                {"text": "恒星半导体", "label": "CORP", "severity": "high"},
                {"text": "新光信托", "label": "CORP", "severity": "high"},
                {"text": "玄鸟项目", "label": "PROJECT", "severity": "high"},
            ],
            "must_not_mask": ["股权质押", "法律瑕疵"],
        },
        {
            "id": "OOD-19",
            "title": "代码排障混入真实客户信息（程序员常犯泄密场景）",
            "difficulty": "wild_zero_template",
            "text": "帮我看下这段 SQL 为啥报错：SELECT * FROM credit_orders WHERE borrower = '宏宇光科' AND owner = '宋启航' -- 测试账号尾号7390的建行卡",
            "expected": [
                {"text": "宏宇光科", "label": "CORP", "severity": "high"},
                {"text": "宋启航", "label": "PERSON", "severity": "critical"},
                {"text": "尾号7390的建行卡", "label": "ID_ACCT", "severity": "high"},
            ],
            "must_not_mask": ["SQL", "SELECT", "credit_orders"],
        },
        {
            "id": "OOD-20",
            "title": "纯英文商务邮件摘要（未见英文姓名 + 境外机构）",
            "difficulty": "wild_zero_template",
            "text": "Please summarize the credit risk memo sent by Claire Vance from Harborview Capital regarding the Phoenix Bridge Facility.",
            "expected": [
                {"text": "Claire Vance", "label": "PERSON", "severity": "critical"},
                {"text": "Harborview Capital", "label": "CORP", "severity": "high"},
            ],
            "must_not_mask": ["credit risk memo"],
        },
    ]

    # 生成严格隔离黑名单（训练集生成器会读取此集合并强制 assert 零重叠！）
    held_out_entities = sorted({item["text"] for c in cases for item in c["expected"]})

    return {
        "benchmark_id": "exam_d_pii_fin_cn_v2_ood",
        "version": "2.0.0",
        "description": "中国金融未见口语化、暗语、反规则绕过与硬负样本魔鬼考场（严格零实体泄漏 OOD 测试集）",
        "held_out_entities": held_out_entities,
        "cases": cases,
    }


def main() -> None:
    data = build_ood_benchmark()
    out_json = OUT_DIR / "exam_d_pii_fin_cn_v2_ood.json"
    out_json.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    n_exp = sum(len(c["expected"]) for c in data["cases"])
    n_neg = sum(len(c["must_not_mask"]) for c in data["cases"])
    print(f"✅ 已生成严格 OOD 口语/反绕过魔鬼考卷：{out_json}")
    print(f"   用例数：{len(data['cases'])} | 严格未见敏感实体：{n_exp} | 硬负样本防误杀词：{n_neg}")


if __name__ == "__main__":
    main()
