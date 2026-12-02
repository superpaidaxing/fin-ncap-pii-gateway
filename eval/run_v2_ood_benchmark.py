#!/usr/bin/env python3
"""V2 全面实测脚本：在严格未见 OOD 口语/反正则绕过考卷 (exam_d_pii_fin_cn_v2_ood) 与结构化考卷 (exam_d_pii_fin_cn_v1) 上，
同场实测 3 档引擎并输出真实 CPU 耗时与内存账本：
1. 纯规则+词库版（v0.2 builtin，验证“纯规则极易被口语与未入库实体绕过”）
2. 微调 FinPII-MacBERT-CN INT8 ONNX 纯小模型裸跑（103 MB，零 PyTorch，纯 CPU）
3. 完整融合版 FinPII-Gateway v0.3（L1 强校验 + L2 词库 + L3 INT8 ONNX 小模型 + L4 会话记忆）
"""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR / "finpii_gateway" / "src"))

from finpii_gateway.config import GatewaySettings  # noqa: E402
from finpii_gateway.engine import FinPIIEngine  # noqa: E402
from finpii_gateway.onnx_ner import OnnxFinPIINer  # noqa: E402
from finpii_gateway.vault import VaultManager  # noqa: E402
from finpii_gateway.watchlist import EnterpriseWatchlist  # noqa: E402

BENCH_V1 = LAB_DIR.parent.parent / "benchmarks" / "exam_d_pii_fin_cn_v1" / "exam_d_pii_fin_cn_v1.json"
BENCH_V2 = LAB_DIR.parent.parent / "benchmarks" / "exam_d_pii_fin_cn_v2_ood" / "exam_d_pii_fin_cn_v2_ood.json"
MODEL_DIR = LAB_DIR / "models" / "finpii_macbert_cn_int8"
OUT_REPORT = LAB_DIR / "runs" / "after" / "v2_ood_comparison_report.json"


def score_engine_on_suite(bench: dict[str, Any], engine_mode: str) -> dict[str, Any]:
    cfg = GatewaySettings(
        watchlist_path=str(LAB_DIR / "finpii_gateway" / "config" / "sample_watchlist.json"),
        ner_backend="builtin" if engine_mode == "rules_only" else "onnx_macbert",
        onnx_model_dir=str(MODEL_DIR),
        mask_organizations=True,
        mask_amounts=False,
        fail_closed=True,
    )
    wl = EnterpriseWatchlist(cfg.watchlist_path)
    vm = VaultManager()
    engine = FinPIIEngine(cfg, wl, vm)
    standalone_onnx = OnnxFinPIINer(MODEL_DIR, min_confidence=0.55) if engine_mode == "onnx_only" else None

    # 预热一次 ONNX 会话，测稳定态真实推理延迟
    if standalone_onnx is not None:
        standalone_onnx.detect("预热测试文本")
    elif engine_mode == "hybrid_v3" and engine.onnx_ner:
        engine.onnx_ner.detect("预热测试文本")

    total_exp = 0
    total_hit = 0
    wild_exp = 0
    wild_hit = 0
    fp_checks = 0
    fp_hits: list[dict[str, Any]] = []
    by_label: dict[str, dict[str, int]] = {}
    latencies_ms: list[float] = []
    case_rows: list[dict[str, Any]] = []

    for c in bench["cases"]:
        cid = c["id"]
        text = c["text"]
        is_wild = c.get("difficulty") == "wild_zero_template"
        vault = vm.get_or_create(f"eval-{engine_mode}-{cid}")

        t0 = time.perf_counter()
        if engine_mode == "onnx_only":
            assert standalone_onnx is not None
            spans = standalone_onnx.detect(text, mask_organizations=True)
            # 简单按非重叠替换构造 masked_text
            spans.sort(key=lambda sp: (-(sp.end - sp.start), sp.start))
            chosen = []
            for sp in spans:
                if any(not (sp.end <= x.start or sp.start >= x.end) for x in chosen):
                    continue
                chosen.append(sp)
            chosen.sort(key=lambda sp: sp.start)
            parts, cur = [], 0
            for sp in chosen:
                parts.append(text[cur:sp.start])
                parts.append(vault.get_or_create_placeholder(sp.text, sp.label, sp.source))
                cur = sp.end
            parts.append(text[cur:])
            masked = "".join(parts)
            entities = [{"text": sp.text, "label": sp.label, "source": sp.source, "score": sp.score} for sp in chosen]
        else:
            res = engine.mask_text(text, vault)
            masked = res.masked_text
            entities = res.entities
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        c_exp = len(c["expected"])
        c_hit = 0
        missed = []
        for item in c["expected"]:
            val = item["text"]
            lbl = item["label"]
            total_exp += 1
            if is_wild:
                wild_exp += 1
            slot = by_label.setdefault(lbl, {"expected": 0, "masked": 0})
            slot["expected"] += 1
            if val not in masked:
                total_hit += 1
                c_hit += 1
                slot["masked"] += 1
                if is_wild:
                    wild_hit += 1
            else:
                missed.append({"text": val, "label": lbl})

        c_fp = []
        for keep in c.get("must_not_mask", []):
            if keep not in text:
                continue
            fp_checks += 1
            if keep not in masked:
                c_fp.append(keep)
                fp_hits.append({"case": cid, "term": keep})

        case_rows.append(
            {
                "id": cid,
                "title": c["title"],
                "difficulty": c.get("difficulty", "standard"),
                "expected": c_exp,
                "masked": c_hit,
                "recall": round(c_hit / c_exp, 4) if c_exp else 1.0,
                "missed": missed,
                "false_positives": c_fp,
                "latency_ms": round(lat_ms, 2),
                "masked_text": masked,
                "entities_found": entities,
            }
        )

    peak_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    return {
        "engine_mode": engine_mode,
        "benchmark_id": bench["benchmark_id"],
        "summary": {
            "entities_expected": total_exp,
            "entities_masked": total_hit,
            "recall": round(total_hit / total_exp, 4) if total_exp else 1.0,
            "wild_zero_template_expected": wild_exp,
            "wild_zero_template_masked": wild_hit,
            "wild_zero_template_recall": round(wild_hit / wild_exp, 4) if wild_exp else None,
            "fp_checks": fp_checks,
            "fp_count": len(fp_hits),
            "fp_rate": round(len(fp_hits) / fp_checks, 4) if fp_checks else 0.0,
            "avg_cpu_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
            "p95_cpu_ms": round(sorted(latencies_ms)[int(len(latencies_ms) * 0.95) - 1], 2) if latencies_ms else 0.0,
            "peak_rss_mb": peak_mb,
        },
        "by_label": {
            k: {
                "expected": v["expected"],
                "masked": v["masked"],
                "recall": round(v["masked"] / v["expected"], 4) if v["expected"] else 1.0,
            }
            for k, v in sorted(by_label.items())
        },
        "false_positives": fp_hits,
        "cases": case_rows,
    }


def main() -> None:
    b1 = json.loads(BENCH_V1.read_text(encoding="utf-8"))
    b2 = json.loads(BENCH_V2.read_text(encoding="utf-8"))

    v2_rules = score_engine_on_suite(b2, "rules_only")
    v2_onnx = score_engine_on_suite(b2, "onnx_only")
    v2_hybrid = score_engine_on_suite(b2, "hybrid_v3")
    v1_hybrid = score_engine_on_suite(b1, "hybrid_v3")

    payload = {
        "model_dir": "models/finpii_macbert_cn_int8",
        "model_size_mb": round((MODEL_DIR / "model_int8.onnx").stat().st_size / 1e6, 2),
        "v2_ood": {
            "rules_only": v2_rules,
            "onnx_only": v2_onnx,
            "hybrid_v3": v2_hybrid,
        },
        "v1_structured": {
            "hybrid_v3": v1_hybrid,
        },
    }
    OUT_REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    r_s = v2_rules["summary"]
    o_s = v2_onnx["summary"]
    h_s = v2_hybrid["summary"]
    v1_s = v1_hybrid["summary"]

    print("\n" + "=" * 86)
    print("📊 V2 严格未见 OOD 口语/反绕过魔鬼考场对比 (exam_d_pii_fin_cn_v2_ood · 61 未见实体)")
    print("=" * 86)
    print(f"{'指标':<24} | {'v0.2 纯规则+词库':<18} | {'INT8 ONNX 单独裸跑':<18} | {'v0.3 完整融合版':<18}")
    print("-" * 86)
    print(f"{'OOD 总召回率 (61实体)':<22} | {r_s['recall']*100:>6.1f}% ({r_s['entities_masked']:>2}/61)   | {o_s['recall']*100:>6.1f}% ({o_s['entities_masked']:>2}/61)   | {h_s['recall']*100:>6.1f}% ({h_s['entities_masked']:>2}/61)")
    print(f"{'零模板野外题 (17实体)':<21} | {r_s['wild_zero_template_recall']*100:>6.1f}% ({r_s['wild_zero_template_masked']:>2}/17)   | {o_s['wild_zero_template_recall']*100:>6.1f}% ({o_s['wild_zero_template_masked']:>2}/17)   | {h_s['wild_zero_template_recall']*100:>6.1f}% ({h_s['wild_zero_template_masked']:>2}/17)")
    print(f"{'硬负样本误杀率 (63词)':<21} | {r_s['fp_rate']*100:>6.1f}% ({r_s['fp_count']:>2}/63)   | {o_s['fp_rate']*100:>6.1f}% ({o_s['fp_count']:>2}/63)   | {h_s['fp_rate']*100:>6.1f}% ({h_s['fp_count']:>2}/63)")
    print(f"{'纯 CPU 平均耗时':<23} | {str(r_s['avg_cpu_ms'])+' ms':<18} | {str(o_s['avg_cpu_ms'])+' ms':<18} | {str(h_s['avg_cpu_ms'])+' ms':<18}")
    print("=" * 86)
    print(f"📌 回测 V1 结构化考卷 (v0.3 完整融合版): 召回 {v1_s['entities_masked']}/{v1_s['entities_expected']} ({v1_s['recall']*100:.1f}%) | 误杀 {v1_s['fp_count']}/{v1_s['fp_checks']} ({v1_s['fp_rate']*100:.1f}%) | CPU 均值 {v1_s['avg_cpu_ms']} ms | 进程峰值内存 {v1_s['peak_rss_mb']} MB")

    print("\n🔍 v0.3 融合版 OOD 漏报/误报明细（诚实留痕）：")
    for row in v2_hybrid["cases"]:
        if row["missed"] or row["false_positives"]:
            print(f"  {row['id']} ({row['difficulty']}): missed={row['missed']} fp={row['false_positives']}")


if __name__ == "__main__":
    main()
