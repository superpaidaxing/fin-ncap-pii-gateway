#!/usr/bin/env python3
"""运行未修改原版 pii-mask v0.7.19（真实 GLiNER 模型 + 原版 masker.ts/patterns.ts）的 Baseline 盲测评分脚本。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

LAB_DIR = Path(__file__).resolve().parent
BENCH_PATH = LAB_DIR.parent.parent / "benchmarks" / "exam_d_pii_fin_cn_v1" / "exam_d_pii_fin_cn_v1.json"
GLINER_RAW = LAB_DIR / "runs" / "baseline" / "gliner_raw_outputs.json"
UPSTREAM_OUT = LAB_DIR / "runs" / "baseline" / "upstream_eval_raw.json"
REPORT_PATH = LAB_DIR / "runs" / "baseline" / "baseline_report.json"


def score_run(bench: dict[str, Any], outputs: dict[str, Any], mode_name: str) -> dict[str, Any]:
    total_expected = 0
    total_masked = 0
    critical_expected = 0
    critical_masked = 0
    by_label: dict[str, dict[str, int]] = {}
    fp_checks = 0
    fp_violations: list[dict[str, Any]] = []
    case_details: list[dict[str, Any]] = []

    for c in bench["cases"]:
        cid = c["id"]
        out = outputs["cases"][cid]
        masked_text = out["masked"]

        c_exp = len(c["expected"])
        c_hit = 0
        missed_items: list[dict[str, Any]] = []
        for item in c["expected"]:
            val = item["text"]
            lbl = item["label"]
            sev = item["severity"]
            total_expected += 1
            if sev == "critical":
                critical_expected += 1
            slot = by_label.setdefault(lbl, {"expected": 0, "masked": 0})
            slot["expected"] += 1

            # 判定标准：真实敏感原文必须彻底从发往公网的 masked_text 中消失
            if val not in masked_text:
                total_masked += 1
                c_hit += 1
                slot["masked"] += 1
                if sev == "critical":
                    critical_masked += 1
            else:
                missed_items.append({"text": val, "label": lbl, "severity": sev})

        c_fp: list[str] = []
        for keep_term in c.get("must_not_mask", []):
            if keep_term not in c["text"]:
                continue
            fp_checks += 1
            if keep_term not in masked_text:
                c_fp.append(keep_term)
                fp_violations.append({"case": cid, "term": keep_term})

        case_details.append(
            {
                "id": cid,
                "title": c["title"],
                "expected": c_exp,
                "masked": c_hit,
                "recall": round(c_hit / c_exp, 4) if c_exp else 1.0,
                "missed": missed_items,
                "false_positives": c_fp,
                "ner_dropped_by_shape": out.get("ner_dropped_by_shape", []),
                "masked_text": masked_text,
            }
        )

    # 4页 PDF 测试（第3~4页藏关键隐私）
    pdf_expected = 0
    pdf_masked = 0
    pdf_missed: list[dict[str, Any]] = []
    for p in bench["pdf_case"]["pages"]:
        p_out = next(x for x in outputs["pdf_pages"] if x["page"] == p["page"])
        mtext = p_out["masked"]
        for item in p["expected"]:
            pdf_expected += 1
            if item["text"] not in mtext:
                pdf_masked += 1
            else:
                pdf_missed.append({"page": p["page"], **item})

    overall_recall = round(total_masked / total_expected, 4) if total_expected else 1.0
    critical_recall = round(critical_masked / critical_expected, 4) if critical_expected else 1.0
    pdf_recall = round(pdf_masked / pdf_expected, 4) if pdf_expected else 1.0
    fp_rate = round(len(fp_violations) / fp_checks, 4) if fp_checks else 0.0

    # 汇总被原版 Shape Filter 误杀丢弃的真实 GLiNER 识别结果
    total_dropped_ner = sum(len(d["ner_dropped_by_shape"]) for d in case_details)

    return {
        "system": mode_name,
        "benchmark_id": bench["benchmark_id"],
        "summary": {
            "text_entities_expected": total_expected,
            "text_entities_masked": total_masked,
            "text_recall": overall_recall,
            "critical_expected": critical_expected,
            "critical_masked": critical_masked,
            "critical_recall": critical_recall,
            "pdf_4page_expected": pdf_expected,
            "pdf_4page_masked": pdf_masked,
            "pdf_4page_recall": pdf_recall,
            "false_positive_checks": fp_checks,
            "false_positive_count": len(fp_violations),
            "false_positive_rate": fp_rate,
            "gliner_entities_dropped_by_shape_filter": total_dropped_ner,
            "openai_gateway_support": False,
            "cherry_studio_compatible": False,
            "sse_streaming_rehydration": False,
        },
        "by_label": {
            k: {
                "expected": v["expected"],
                "masked": v["masked"],
                "recall": round(v["masked"] / v["expected"], 4) if v["expected"] else 1.0,
            }
            for k, v in sorted(by_label.items())
        },
        "false_positives": fp_violations,
        "pdf_missed": pdf_missed,
        "cases": case_details,
    }


def main() -> None:
    subprocess.check_call(
        [
            "node",
            str(LAB_DIR / "upstream_masker_runner.mjs"),
            str(BENCH_PATH),
            str(GLINER_RAW),
            str(UPSTREAM_OUT),
        ]
    )
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    raw_out = json.loads(UPSTREAM_OUT.read_text(encoding="utf-8"))
    report = score_run(bench, raw_out, "upstream_pii-mask_v0.7.19 (GLiNER + masker.ts + patterns.ts)")
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    s = report["summary"]
    print("\n" + "=" * 72)
    print("📊 原版 pii-mask v0.7.19 真实 Baseline 盲测成绩单 (exam_d_pii_fin_cn_v1)")
    print("=" * 72)
    print(f"  文本总召回率       : {s['text_entities_masked']}/{s['text_entities_expected']} ({s['text_recall']*100:.1f}%)")
    print(f"  高危证照/账号召回率 : {s['critical_masked']}/{s['critical_expected']} ({s['critical_recall']*100:.1f}%)")
    print(f"  4页扫描合同PDF召回 : {s['pdf_4page_masked']}/{s['pdf_4page_expected']} ({s['pdf_4page_recall']*100:.1f}%)")
    print(f"  负样本误杀率       : {s['false_positive_count']}/{s['false_positive_checks']} ({s['false_positive_rate']*100:.1f}%)")
    print(f"  GLiNER认出却被Shape丢弃 : {s['gliner_entities_dropped_by_shape_filter']} 处")
    print("\n  分实体类别召回明细：")
    for lbl, st in report["by_label"].items():
        print(f"    - {lbl:<14}: {st['masked']:>2}/{st['expected']:<2} ({st['recall']*100:5.1f}%)")
    print("=" * 72)


if __name__ == "__main__":
    main()
