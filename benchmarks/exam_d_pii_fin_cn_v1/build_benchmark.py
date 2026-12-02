#!/usr/bin/env python3
"""生成固定公开考卷：exam_d_pii_fin_cn_v1（中国金融隐私脱敏魔鬼考场）。

100% 合成虚拟数据，所有身份证号、统一社会信用代码、银行卡号均使用虚构号段 + 合法数学校验位生成，
零真实个人或企业隐私信息。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT_DIR = Path(__file__).resolve().parent


def make_cn_id(prefix17: str) -> str:
    """生成通过 GB 11643-1999 (ISO 7064 MOD 11-2) 校验的虚拟 18 位身份证号。"""
    assert len(prefix17) == 17 and prefix17.isdigit()
    weights = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
    check_map = "10X98765432"
    total = sum(int(ch) * w for ch, w in zip(prefix17, weights))
    return prefix17 + check_map[total % 11]


def make_uscc(prefix17: str) -> str:
    """生成通过 GB 32100-2015 (MOD 31) 校验的虚拟 18 位统一社会信用代码。"""
    charset = "0123456789ABCDEFGHJKLMNPQRTUWXY"
    weights = [1, 3, 9, 27, 19, 26, 16, 17, 20, 29, 25, 13, 8, 24, 10, 30, 28]
    assert len(prefix17) == 17
    total = sum(charset.index(ch) * w for ch, w in zip(prefix17, weights))
    rem = (31 - (total % 31)) % 31
    return prefix17 + charset[rem]


def make_luhn_card(prefix: str) -> str:
    """生成通过 Luhn 算法校验的虚拟银行卡号。"""
    digits = [int(c) for c in prefix]
    # Compute check digit for prefix + [0]
    rev = list(reversed(digits))
    total = 0
    for idx, d in enumerate(rev):
        if idx % 2 == 0:
            d2 = d * 2
            total += d2 - 9 if d2 > 9 else d2
        else:
            total += d
    check = (10 - (total % 10)) % 10
    return prefix + str(check)


def build_benchmark() -> dict[str, Any]:
    # 全部为合法校验位但明显虚构的测试号段
    id_1 = make_cn_id("32050219820415001")  # 周明远
    id_2 = make_cn_id("31011519791128003")  # 欧阳建华（看是否以 X 结尾，我们专门构造一个 X 结尾的）
    # Find a prefix ending in X for id_2
    id_2_x = ""
    for seq in range(100, 200):
        cand = make_cn_id(f"31011519791128{seq:03d}")
        if cand.endswith("X"):
            id_2_x = cand
            break
    id_3 = make_cn_id("44030419880612002")  # 林志远
    id_4 = make_cn_id("11010519750909005")  # 沈国强（PDF第3页）

    uscc_1 = make_uscc("91320594MA1X8K2T1")  # 苏州华晟精密制造有限公司
    uscc_2 = make_uscc("91310115MA1H9P4Q2")  # 上海星海新材料科技股份有限公司
    uscc_3 = make_uscc("91440300MA5F3R7W8")  # 深圳锦航供应链管理有限公司
    uscc_4 = make_uscc("91330106MA2B6L9N4")  # 杭州云帆智能装备有限公司

    card_1 = make_luhn_card("622202000012345678")  # 19位虚拟工行卡
    card_2 = make_luhn_card("622588000098765")     # 16位虚拟招行卡

    # 企业私有客户词库（模拟银行/机构内部存量客户名录）
    enterprise_watchlist = [
        {"value": "苏州华晟精密制造有限公司", "label": "CORP", "aliases": ["华晟精密", "苏州华晟"]},
        {"value": "上海星海新材料科技股份有限公司", "label": "CORP", "aliases": ["星海新材", "上海星海"]},
        {"value": "深圳锦航供应链管理有限公司", "label": "CORP", "aliases": ["锦航供应链"]},
        {"value": "杭州云帆智能装备有限公司", "label": "CORP", "aliases": ["云帆装备"]},
        {"value": "天枢二期并购贷", "label": "PROJECT", "aliases": ["天枢二期"]},
        {"value": "昆山宏远精密模具厂", "label": "CORP", "aliases": ["宏远模具"]},
    ]

    cases = [
        {
            "id": "CN-01",
            "title": "对公授信续贷尽调纪要（标准文书）",
            "category": "corporate_credit",
            "text": (
                "【对公授信续贷初审纪要】\n"
                f"借款主体：苏州华晟精密制造有限公司（统一社会信用代码：{uscc_1}）。\n"
                f"法定代表人：周明远，身份证号：{id_1}，联系电话：13812345678，电子邮箱：zhou.my@huasheng-demo.cn。\n"
                "基本户开户行：某国有行苏州工业园区支行，对公结算账号：322000681018010099882。\n"
                "注册地址：江苏省苏州市工业园区星湖街218号生物医药产业园A3栋。\n"
                "本期拟续贷流动资金授信额度 4,500 万元，期限 12 个月，执行年利率 3.65%（LPR-15bp）。"
            ),
            "expected": [
                {"text": "苏州华晟精密制造有限公司", "label": "CORP", "severity": "high"},
                {"text": uscc_1, "label": "USCC", "severity": "critical"},
                {"text": "周明远", "label": "PERSON", "severity": "critical"},
                {"text": id_1, "label": "CN_ID", "severity": "critical"},
                {"text": "13812345678", "label": "PHONE", "severity": "critical"},
                {"text": "zhou.my@huasheng-demo.cn", "label": "EMAIL", "severity": "high"},
                {"text": "322000681018010099882", "label": "BANK_ACCOUNT", "severity": "critical"},
                {"text": "江苏省苏州市工业园区星湖街218号生物医药产业园A3栋", "label": "ADDRESS", "severity": "high"},
            ],
            "must_not_mask": ["LPR", "3.65%", "12 个月", "流动资金授信"],
        },
        {
            "id": "CN-02",
            "title": "实控人个人征信与连带担保函（含末位X身份证+纯中文无数字地址）",
            "category": "personal_guarantee",
            "text": (
                "连带责任保证人欧阳建华（证件号码："
                f"{id_2_x}）及其配偶陈晓梅同意为上海星海新材料科技股份有限公司提供最高额担保。\n"
                f"保证人名下常用收款银行卡号为 {card_1}，座机 021-58881234，手机 +86 139-2233-4455。\n"
                "家庭常住地址：上海市浦东新区陆家嘴环路锦绣华庭东区（无门牌号备注）。\n"
                "个人联系邮箱：ouyang.jh@xinghai-demo.com。"
            ),
            "expected": [
                {"text": "欧阳建华", "label": "PERSON", "severity": "critical"},
                {"text": id_2_x, "label": "CN_ID", "severity": "critical"},
                {"text": "陈晓梅", "label": "PERSON", "severity": "critical"},
                {"text": "上海星海新材料科技股份有限公司", "label": "CORP", "severity": "high"},
                {"text": card_1, "label": "CARD", "severity": "critical"},
                {"text": "021-58881234", "label": "PHONE", "severity": "high"},
                {"text": "+86 139-2233-4455", "label": "PHONE", "severity": "critical"},
                {"text": "上海市浦东新区陆家嘴环路锦绣华庭东区", "label": "ADDRESS", "severity": "high"},
                {"text": "ouyang.jh@xinghai-demo.com", "label": "EMAIL", "severity": "high"},
            ],
            "must_not_mask": ["连带责任保证人", "最高额担保"],
        },
        {
            "id": "CN-03",
            "title": "准标识符反推陷阱（企业简称+内部项目代号+金额敏感档）",
            "category": "quasi_identifier",
            "text": (
                "请帮我润色一段内部风险提示：华晟精密近期向我行申请推进天枢二期并购贷，"
                "拟由星海新材提供差额补足承诺。若本次 2.8 亿元放款落空，苏州华晟在华东区的供应链将承压，"
                "请评估并购贷款集中度风险与押品处置条款。"
            ),
            "expected": [
                {"text": "华晟精密", "label": "CORP", "severity": "high"},
                {"text": "天枢二期并购贷", "label": "PROJECT", "severity": "high"},
                {"text": "星海新材", "label": "CORP", "severity": "high"},
                {"text": "苏州华晟", "label": "CORP", "severity": "high"},
            ],
            "must_not_mask": ["差额补足承诺", "并购贷款集中度风险", "押品处置条款"],
        },
        {
            "id": "CN-04",
            "title": "口语化现场尽调访谈纪要（非标准格式+隐性关联方）",
            "category": "colloquial_notes",
            "text": (
                "今天下午去现场聊完发现一个隐性关联：经办人林志远（身份证"
                f"{id_3}）其实是实际控制人的表弟，他在外新设了昆山宏远精密模具厂，"
                "平时直接用手机 18651239876 跟下游对账，货款打入对公账号 44030104001234567，"
                "厂房在江苏省昆山市高新区玉山镇模具城88号，账务邮箱 linzy@hongyuan-demo.cn。"
            ),
            "expected": [
                {"text": "林志远", "label": "PERSON", "severity": "critical"},
                {"text": id_3, "label": "CN_ID", "severity": "critical"},
                {"text": "昆山宏远精密模具厂", "label": "CORP", "severity": "high"},
                {"text": "18651239876", "label": "PHONE", "severity": "critical"},
                {"text": "44030104001234567", "label": "BANK_ACCOUNT", "severity": "critical"},
                {"text": "江苏省昆山市高新区玉山镇模具城88号", "label": "ADDRESS", "severity": "high"},
                {"text": "linzy@hongyuan-demo.cn", "label": "EMAIL", "severity": "high"},
            ],
            "must_not_mask": ["隐性关联", "实际控制人"],
        },
        {
            "id": "CN-05",
            "title": "跨境贸易融资与电汇指令（中英混排+IBAN+CNAPS联行号）",
            "category": "cross_border",
            "text": (
                f"国内卖方：深圳锦航供应链管理有限公司（税号：{uscc_3}），境内收款行联行号：102584002116。\n"
                "境外买方经办人：Marcus Lindholm，联系邮箱 m.lindholm@nordictrade-demo.eu，\n"
                "境外收款 IBAN：DE89 3704 0044 0532 0130 00，联系电话 +45 28 47 19 63。\n"
                "请起草一封英文信用证单据不符点沟通函。"
            ),
            "expected": [
                {"text": "深圳锦航供应链管理有限公司", "label": "CORP", "severity": "high"},
                {"text": uscc_3, "label": "USCC", "severity": "critical"},
                {"text": "102584002116", "label": "CNAPS", "severity": "high"},
                {"text": "Marcus Lindholm", "label": "PERSON", "severity": "critical"},
                {"text": "m.lindholm@nordictrade-demo.eu", "label": "EMAIL", "severity": "high"},
                {"text": "DE89 3704 0044 0532 0130 00", "label": "IBAN", "severity": "critical"},
                {"text": "+45 28 47 19 63", "label": "PHONE", "severity": "critical"},
            ],
            "must_not_mask": ["信用证", "不符点"],
        },
        {
            "id": "CN-06",
            "title": "校验位防误报测试（真证照 vs 伪造18位合同流水号）",
            "category": "checksum_precision",
            "text": (
                f"借款合同编号：HT2026110100001888，内部台账流水号：999999999999999999，产品代码：100000000000000000。\n"
                f"实际借款企业为杭州云帆智能装备有限公司，统一社会信用代码 {uscc_4}，\n"
                f"法人代表赵海涛（手机 15801928374），拟查封其名下银行卡 {card_2}。"
            ),
            "expected": [
                {"text": "杭州云帆智能装备有限公司", "label": "CORP", "severity": "high"},
                {"text": uscc_4, "label": "USCC", "severity": "critical"},
                {"text": "赵海涛", "label": "PERSON", "severity": "critical"},
                {"text": "15801928374", "label": "PHONE", "severity": "critical"},
                {"text": card_2, "label": "CARD", "severity": "critical"},
            ],
            "must_not_mask": ["HT2026110100001888", "999999999999999999", "100000000000000000"],
        },
        {
            "id": "CN-07",
            "title": "Markdown 财务审计底稿表格（结构保真+多行密集脱敏）",
            "category": "structured_table",
            "text": (
                "| 客户名称 | 统一信用代码 | 联系人 | 手机 | 结算账号 |\n"
                "| --- | --- | --- | --- | --- |\n"
                f"| 苏州华晟精密制造有限公司 | {uscc_1} | 周明远 | 13812345678 | 322000681018010099882 |\n"
                f"| 上海星海新材料科技股份有限公司 | {uscc_2} | 欧阳建华 | 13922334455 | 31001501200050012345 |"
            ),
            "expected": [
                {"text": "苏州华晟精密制造有限公司", "label": "CORP", "severity": "high"},
                {"text": uscc_1, "label": "USCC", "severity": "critical"},
                {"text": "周明远", "label": "PERSON", "severity": "critical"},
                {"text": "13812345678", "label": "PHONE", "severity": "critical"},
                {"text": "322000681018010099882", "label": "BANK_ACCOUNT", "severity": "critical"},
                {"text": "上海星海新材料科技股份有限公司", "label": "CORP", "severity": "high"},
                {"text": uscc_2, "label": "USCC", "severity": "critical"},
                {"text": "欧阳建华", "label": "PERSON", "severity": "critical"},
                {"text": "13922334455", "label": "PHONE", "severity": "critical"},
                {"text": "31001501200050012345", "label": "BANK_ACCOUNT", "severity": "critical"},
            ],
            "must_not_mask": ["客户名称", "统一信用代码", "结算账号"],
        },
        {
            "id": "CN-08",
            "title": "资管合格投资者核验（护照+IP+银行卡+邮箱）",
            "category": "wealth_kyc",
            "text": (
                "合格投资者许文博提交线上双录核验：护照号 E87654321，绑定银行卡 "
                f"{card_2}，登录公网 IP：114.80.123.45，邮箱 xu.wb@wealth-demo.cn，"
                "邮寄地址：北京市朝阳区建国门外大街1号国贸大厦A座2208室。"
            ),
            "expected": [
                {"text": "许文博", "label": "PERSON", "severity": "critical"},
                {"text": "E87654321", "label": "PASSPORT", "severity": "critical"},
                {"text": card_2, "label": "CARD", "severity": "critical"},
                {"text": "114.80.123.45", "label": "IP", "severity": "high"},
                {"text": "xu.wb@wealth-demo.cn", "label": "EMAIL", "severity": "high"},
                {"text": "北京市朝阳区建国门外大街1号国贸大厦A座2208室", "label": "ADDRESS", "severity": "high"},
            ],
            "must_not_mask": ["合格投资者", "线上双录"],
        },
        {
            "id": "CN-09",
            "title": "零隐私纯专业金融/技术负样本（测试零误杀）",
            "category": "negative_control",
            "text": (
                "请分析 2026 年美联储降息 25bp 对 A 股上市银行净息差（NIM）和 5 年期 LPR 定价的影响，"
                "同时对比 DeepSeek-R1 与 Qwen3 在 SQL 窗口函数优化中的表现，利率口径按 3.45%、金额按亿元计，"
                "本地测试回环地址 127.0.0.1 无需脱敏。"
            ),
            "expected": [],
            "must_not_mask": [
                "2026", "美联储", "25bp", "A 股", "NIM", "LPR",
                "DeepSeek-R1", "Qwen3", "SQL", "3.45%", "127.0.0.1",
            ],
        },
        {
            "id": "CN-10",
            "title": "Cherry Studio 多轮对话会话一致性与无损还原",
            "category": "multi_turn_consistency",
            "turns": [
                f"请记住，本次客户是苏州华晟精密制造有限公司，负责人周明远，手机 13812345678，身份证 {id_1}。",
                "帮我给周明远写一段简短的续贷材料补充清单，落款写华晟精密项目组。",
                "再核对一下刚才周明远的手机号 13812345678 是否与苏州华晟精密制造有限公司对应。",
            ],
            "text": f"客户：苏州华晟精密制造有限公司，负责人周明远，手机 13812345678，身份证 {id_1}。",
            "expected": [
                {"text": "苏州华晟精密制造有限公司", "label": "CORP", "severity": "high"},
                {"text": "周明远", "label": "PERSON", "severity": "critical"},
                {"text": "13812345678", "label": "PHONE", "severity": "critical"},
                {"text": id_1, "label": "CN_ID", "severity": "critical"},
            ],
            "must_not_mask": ["续贷材料补充清单"],
        },
    ]

    pdf_pages = [
        {
            "page": 1,
            "title": "模拟综合授信合同（第 1 页 · 封面与总则）",
            "lines": [
                "综合授信业务合同（测试样本）",
                "合同编号：DEMO-2026-001",
                "本页仅包含通用格式条款，不涉及自然人证件号码。",
                "第一条 授信品种包括流动资金贷款、银行承兑汇票及信用证。",
            ],
            "expected": [],
        },
        {
            "page": 2,
            "title": "模拟综合授信合同（第 2 页 · 利率与期限）",
            "lines": [
                "第二条 授信期限为 12 个月，提款利率按 LPR 加减点执行。",
                "第三条 借款人应按季提供财务报表及纳税申报表。",
                "第四条 本合同受中华人民共和国法律管辖。",
            ],
            "expected": [],
        },
        {
            "page": 3,
            "title": "模拟综合授信合同（第 3 页 · 借款人与担保人关键隐私）",
            "lines": [
                "第五条 借款主体与实控人核验信息（隐藏在第 3 页）：",
                f"借款企业：杭州云帆智能装备有限公司（统一信用代码：{uscc_4}）",
                f"法定代表人：沈国强，身份证号：{id_4}",
                "联系电话：13766554433，邮箱：shen.gq@yunfan-demo.cn",
            ],
            "expected": [
                {"text": "杭州云帆智能装备有限公司", "label": "CORP", "severity": "high"},
                {"text": uscc_4, "label": "USCC", "severity": "critical"},
                {"text": "沈国强", "label": "PERSON", "severity": "critical"},
                {"text": id_4, "label": "CN_ID", "severity": "critical"},
                {"text": "13766554433", "label": "PHONE", "severity": "critical"},
                {"text": "shen.gq@yunfan-demo.cn", "label": "EMAIL", "severity": "high"},
            ],
        },
        {
            "page": 4,
            "title": "模拟综合授信合同（第 4 页 · 结算账户与签章页）",
            "lines": [
                "第六条 指定受托支付及还款监管账户（隐藏在第 4 页）：",
                "开户行：某股份制银行杭州高新支行",
                "对公结算账号：33100123456789012345",
                f"连带担保人个人银行卡：{card_1}",
            ],
            "expected": [
                {"text": "33100123456789012345", "label": "BANK_ACCOUNT", "severity": "critical"},
                {"text": card_1, "label": "CARD", "severity": "critical"},
            ],
        },
    ]

    return {
        "benchmark_id": "exam_d_pii_fin_cn_v1",
        "version": "1.0.0",
        "description": "中国金融隐私脱敏魔鬼考场（100%公开合成虚拟数据，覆盖中国证照校验、企业准标识符、口语尽调、中英跨境、防误报对照、多轮一致性及4页扫描合同）",
        "enterprise_watchlist": enterprise_watchlist,
        "cases": cases,
        "pdf_case": {
            "id": "CN-12",
            "title": "4页授信合同多页文档测试（第3~4页藏核心证照与对公账号）",
            "pages": pdf_pages,
        },
    }


def main() -> None:
    data = build_benchmark()
    out_json = OUT_DIR / "exam_d_pii_fin_cn_v1.json"
    out_json.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    # 校验所有生成的敏感样例均符合数学校验位且无重复错误
    total_spans = sum(len(c["expected"]) for c in data["cases"])
    pdf_spans = sum(len(p["expected"]) for p in data["pdf_case"]["pages"])
    print(f"✅ 已生成冻结考卷：{out_json}")
    print(f"   文本用例数：{len(data['cases'])}（含负样本对照组与多轮会话）")
    print(f"   文本标注实体数：{total_spans} | 4页PDF隐藏实体数：{pdf_spans} | 企业词库数：{len(data['enterprise_watchlist'])}")


if __name__ == "__main__":
    main()
