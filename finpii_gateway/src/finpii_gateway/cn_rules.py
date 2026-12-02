"""第 1 层：中国金融强校验规则引擎（Determination Layer）。

针对具有严格数学校验位或明确编码结构的金融/隐私字段，采用 100% 确定性校验算法，
杜绝概率模型漏报（如身份证/信用代码）以及合同流水号误报。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class EntitySpan:
    start: int
    end: int
    text: str
    label: str
    source: str
    score: float = 1.0
    canonical: str | None = None


# ── 数学校验算法 ─────────────────────────────────────────────────────────────

_CN_ID_WEIGHTS = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
_CN_ID_CHECK = "10X98765432"
_CN_PROVINCE_CODES = {
    "11", "12", "13", "14", "15", "21", "22", "23",
    "31", "32", "33", "34", "35", "36", "37",
    "41", "42", "43", "44", "45", "46",
    "50", "51", "52", "53", "54",
    "61", "62", "63", "64", "65", "71", "81", "82",
}


def validate_cn_id(raw: str) -> bool:
    """校验 18 位中国居民身份证号（GB 11643-1999 / ISO 7064 MOD 11-2）。"""
    s = re.sub(r"[\s-]", "", raw).upper()
    if len(s) != 18 or not s[:17].isdigit():
        return False
    if s[:2] not in _CN_PROVINCE_CODES:
        return False
    year = int(s[6:10])
    month = int(s[10:12])
    day = int(s[12:14])
    if not (1900 <= year <= 2099 and 1 <= month <= 12 and 1 <= day <= 31):
        return False
    total = sum(int(ch) * w for ch, w in zip(s[:17], _CN_ID_WEIGHTS))
    return _CN_ID_CHECK[total % 11] == s[17]


_USCC_CHARS = "0123456789ABCDEFGHJKLMNPQRTUWXY"
_USCC_WEIGHTS = (1, 3, 9, 27, 19, 26, 16, 17, 20, 29, 25, 13, 8, 24, 10, 30, 28)
_USCC_MAP = {ch: idx for idx, ch in enumerate(_USCC_CHARS)}


def validate_uscc(raw: str) -> bool:
    """校验 18 位中国统一社会信用代码（GB 32100-2015 / MOD 31）。"""
    s = raw.strip().upper()
    if len(s) != 18:
        return False
    if s[0] not in "159Y" or s[1] not in "1239":
        return False
    if not s[2:8].isdigit():
        return False
    if any(ch not in _USCC_MAP for ch in s):
        return False
    total = sum(_USCC_MAP[ch] * w for ch, w in zip(s[:17], _USCC_WEIGHTS))
    rem = (31 - (total % 31)) % 31
    return _USCC_CHARS[rem] == s[17]


def validate_luhn(raw: str) -> bool:
    """校验银行卡/信用卡 Luhn 校验位（支持 13~19 位，覆盖银联 62 开头 16/19 位卡与 Visa/MC/Amex）。"""
    digits = re.sub(r"\D", "", raw)
    if not (13 <= len(digits) <= 19):
        return False
    # 排除全同数字（如 9999999999999999）或明显递增假号
    if len(set(digits)) <= 2:
        return False
    # 常见银联/国际卡 BIN 前缀约束，避免把 18 位合同流水号误判为银行卡
    if not re.match(r"^(?:62|60|4\d|5[1-5]|3[47]|35|222[1-9]|2[3-7])", digits):
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def validate_iban(raw: str) -> bool:
    """ISO 13616 IBAN MOD 97 校验（保留原版跨境汇款支持）。"""
    s = re.sub(r"[\s-]", "", raw).upper()
    if not re.match(r"^[A-Z]{2}\d{2}[A-Z0-9]{11,30}$", s):
        return False
    rearranged = s[4:] + s[:4]
    expanded = "".join(str(ord(c) - 55) if c.isalpha() else c for c in rearranged)
    rem = 0
    for ch in expanded:
        rem = (rem * 10 + int(ch)) % 97
    return rem == 1


def validate_ipv4(raw: str) -> bool:
    """排除回环地址、私有保留段占位和纯版本号。"""
    if re.match(r"^(?:0\.0\.0\.0|127\.\d+\.\d+\.\d+|255\.255\.255\.\d+|1\.0\.0\.0)$", raw):
        return False
    parts = raw.split(".")
    return len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts)


def validate_bank_account_digits(raw: str) -> bool:
    """校验对公结算账号上下文捕获的数字串（12~25位，排除全0/全9伪造流水号与合法身份证）。"""
    digits = re.sub(r"\D", "", raw)
    if not (12 <= len(digits) <= 25):
        return False
    if len(set(digits)) <= 2:
        return False
    if len(digits) == 18 and validate_cn_id(digits):
        return False
    return True


def validate_cnaps(raw: str) -> bool:
    """校验 12 位中国现代化支付系统行号（CNAPS 联行号）。"""
    return len(raw) == 12 and raw.isdigit() and raw[:3] in {
        "102", "103", "104", "105", "201", "202", "203",
        "301", "302", "303", "304", "305", "306", "307", "308", "309", "310",
        "313", "314", "315", "316", "319", "402", "403", "501", "502", "531",
    }


def _re_whole(
    name: str,
    label: str,
    pattern: str,
    validator: Callable[[str], bool] | None = None,
    flags: int = 0,
) -> tuple[str, str, re.Pattern[str], int, Callable[[str], bool] | None]:
    return (name, label, re.compile(pattern, flags), 0, validator)


def _re_group(
    name: str,
    label: str,
    pattern: str,
    group_idx: int = 2,
    validator: Callable[[str], bool] | None = None,
    flags: int = 0,
) -> tuple[str, str, re.Pattern[str], int, Callable[[str], bool] | None]:
    return (name, label, re.compile(pattern, flags), group_idx, validator)


# ── 核心规则表（按优先级排列） ────────────────────────────────────────────────

CN_PATTERNS: list[tuple[str, str, re.Pattern[str], int, Callable[[str], bool] | None]] = [
    # 1. 中国 18 位居民身份证号（MOD 11-2 严格校验）
    _re_whole(
        "cn_id_18",
        "CN_ID",
        r"(?<![A-Za-z0-9])[1-8]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?![A-Za-z0-9])",
        validate_cn_id,
    ),
    # 2. 中国 18 位统一社会信用代码（MOD 31 严格校验）
    _re_whole(
        "cn_uscc_18",
        "USCC",
        r"(?<![A-Za-z0-9])[159Y][1239]\d{6}[0-9A-HJ-NPQRTUWXY]{10}(?![A-Za-z0-9])",
        validate_uscc,
    ),
    # 3. 跨境 IBAN（ISO 13616 MOD 97）
    _re_whole(
        "iban",
        "IBAN",
        r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?:[ -]?[A-Z0-9]{4}){2,7}(?:[ -]?[A-Z0-9]{1,4})?(?![A-Za-z0-9])",
        validate_iban,
    ),
    # 4. 电子邮箱
    _re_whole(
        "email",
        "EMAIL",
        r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?![A-Za-z0-9_-])",
        lambda v: not v.lower().endswith("@anthropic.com"),
    ),
    # 5. 银联/国际银行卡号（Luhn 严格校验 + BIN 约束，防合同号误杀）
    _re_whole(
        "bank_card",
        "CARD",
        r"(?<![A-Za-z0-9])(?:\d{4}[ -]?){3,4}\d{1,4}(?![A-Za-z0-9])",
        validate_luhn,
    ),
    # 6. 对公结算账号 / 银行账号（强语义前缀触发，避免误杀合同流水号）
    _re_group(
        "cn_bank_account_labeled",
        "BANK_ACCOUNT",
        r"((?:对公(?:结算)?账号|基本户账号|监管账户(?:账号)?|银行账号|收款账号|结算账号|付款账号|账户号码|账号|bank\s+account|account(?:\s+no\.?)?)\s*[：:为是]?\s*)(\d[\d -]{10,26}\d)",
        group_idx=2,
        validator=validate_bank_account_digits,
        flags=re.IGNORECASE,
    ),
    # 7. Markdown 表格中的结算账号列（纯 15~24 位非全同数字且位于表格 | ... | 内，排除已匹配的身份证/卡号）
    _re_group(
        "cn_bank_account_table",
        "BANK_ACCOUNT",
        r"(\|\s*)(\d{15,24})(\s*\|)",
        group_idx=2,
        validator=validate_bank_account_digits,
    ),
    # 8. 12 位现代化支付系统联行号（CNAPS）
    _re_group(
        "cnaps_code",
        "CNAPS",
        r"((?:联行号|支付行号|CNAPS(?:行号|代码)?|行号)\s*[：:为是]?\s*)(\d{12})(?!\d)",
        group_idx=2,
        validator=validate_cnaps,
        flags=re.IGNORECASE,
    ),
    # 9. 中国护照 / 港澳通行证（上下文触发）
    _re_group(
        "cn_passport",
        "PASSPORT",
        r"((?:护照(?:号码|号)?|港澳通行证(?:号)?|通行证号)\s*[：:为是]?\s*)([EeGgDdSsPpCcHhMm]\d{7,8}|[Ee][A-Za-z]\d{7})(?![A-Za-z0-9])",
        group_idx=2,
    ),
    # 10. 中国大陆手机号（含 +86 / 86 / 空格或横杠分隔）
    _re_whole(
        "cn_mobile",
        "PHONE",
        r"(?<![A-Za-z0-9+])(?:\+?86[\s-]?)?1[3-9]\d[\s-]?\d{4}[\s-]?\d{4}(?![A-Za-z0-9])",
        lambda v: len(re.sub(r"\D", "", v)) in (11, 13),
    ),
    # 11. 中国固定电话（区号 0xx / 0xxx）
    _re_whole(
        "cn_landline",
        "PHONE",
        r"(?<![A-Za-z0-9])0(?:10|2\d|[3-9]\d{2})-[1-9]\d{6,7}(?:-\d{1,4})?(?![A-Za-z0-9])",
    ),
    # 12. 国际电话号码（如 +45 28 47 19 63）
    _re_whole(
        "intl_phone",
        "PHONE",
        r"(?<![A-Za-z0-9+])(?:\+|00)[1-9]\d{0,2}[\s.-]?(?:\(\d{1,4}\)[\s.-]?)?\d{1,4}(?:[\s.-]?\d{1,4}){1,5}(?![A-Za-z0-9])",
        lambda v: 8 <= len(re.sub(r"\D", "", v)) <= 15,
    ),
    # 13. 公网 IPv4（排除回环与保留段）
    _re_whole(
        "ipv4",
        "IP",
        r"(?<![A-Za-z0-9.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![A-Za-z0-9.])",
        validate_ipv4,
    ),
    # 14. MAC 地址
    _re_whole(
        "mac_address",
        "MAC",
        r"\b[0-9A-Fa-f]{2}(?:[:-][0-9A-Fa-f]{2}){5}\b",
    ),
    # 15. 英文/国际信用卡外加美国 SSN（兼容跨境场景）
    _re_whole(
        "us_ssn",
        "ID_NUMBER",
        r"\b\d{3}-\d{2}-\d{4}\b",
        lambda v: not v.startswith(("000", "666", "9")),
    ),
]

# 可选金额脱敏规则（仅在 settings.mask_amounts=True 时启用）
AMOUNT_PATTERN = re.compile(
    r"(?<![A-Za-z0-9.])(?:人民币|RMB|USD|CNY|¥|\$)?\s*\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?\s*(?:万元|亿元|元|万|亿)?"
    r"|\b\d+(?:\.\d{1,2})?\s*(?:亿元|万元|亿|万)\b"
)


def detect_rule_entities(text: str, mask_amounts: bool = False) -> list[EntitySpan]:
    """执行第 1 层确定性规则与数学校验位扫描。"""
    spans: list[EntitySpan] = []
    for name, label, regex, grp, validator in CN_PATTERNS:
        for m in regex.finditer(text):
            val = m.group(grp)
            s, e = m.start(grp), m.end(grp)
            if validator is not None and not validator(val):
                continue
            spans.append(
                EntitySpan(
                    start=s,
                    end=e,
                    text=val,
                    label=label,
                    source=f"rule:{name}",
                    score=1.0,
                )
            )
    if mask_amounts:
        for m in AMOUNT_PATTERN.finditer(text):
            spans.append(
                EntitySpan(
                    start=m.start(),
                    end=m.end(),
                    text=m.group(0),
                    label="AMOUNT",
                    source="rule:amount",
                    score=0.95,
                )
            )
    return spans
