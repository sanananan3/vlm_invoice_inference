#!/usr/bin/env python3
"""Re-parse saved raw outputs and re-score profile result folders."""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import intern_profile as base


def write_csv(path: Path, rows):
    if not rows:
        return
    fieldnames = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def find_predictions_json(result_dir: Path):
    matches = sorted(result_dir.glob("*_predictions_profile_2.json"))
    if not matches:
        raise FileNotFoundError(f"No *_predictions_profile_2.json in {result_dir}")
    return matches[0]


def reparse_dir(result_dir: Path, address_threshold: float, output_root: Path | None = None):
    pred_json = find_predictions_json(result_dir)
    predictions = json.loads(pred_json.read_text(encoding="utf-8"))
    rows = []
    reparsed_predictions = []

    for item in predictions:
        raw_output = item.get("raw_output", "")
        gt = item.get("ground_truth", {})
        pred, parse_ok = base.extract_prediction(raw_output)
        judged = base.judge_fields(pred, gt, address_threshold=address_threshold)
        timing = dict(item.get("timing", {}))

        row = {
            "model": item.get("model", ""),
            "image": item.get("image", ""),
            "json_parse_success": int(parse_ok),
            "pred_name": pred.get("name", ""),
            "gt_name": gt.get("name", ""),
            "pred_address": base.first_nonempty(pred.get("address"), pred.get("room_number")),
            "gt_address": base.first_nonempty(gt.get("address"), gt.get("room_number")),
            "pred_room_number": pred.get("room_number", ""),
            "gt_room_number": base.first_nonempty(gt.get("room_number"), gt.get("address")),
            "pred_phone": pred.get("phone", ""),
            "gt_phone": gt.get("phone", ""),
            **judged,
            **timing,
            "raw_output": raw_output.replace("\n", "\\n"),
        }
        rows.append(row)
        reparsed_predictions.append(
            {
                **item,
                "prediction_original": item.get("prediction", {}),
                "metrics_original": item.get("metrics", {}),
                "prediction": pred,
                "metrics": judged,
                "json_parse_success": int(parse_ok),
            }
        )

    summary = base.summarize(rows)
    summary["model"] = rows[0].get("model", result_dir.name) if rows else result_dir.name
    summary["result_dir"] = str(result_dir)
    summary["source_predictions_json"] = str(pred_json)
    summary["address_threshold"] = address_threshold

    write_dir = result_dir if output_root is None else output_root / result_dir.name
    detail_csv = write_dir / "reparsed_per_image_profile_2.csv"
    summary_csv = write_dir / "reparsed_summary_profile_2.csv"
    reparsed_json = write_dir / "reparsed_predictions_profile_2.json"
    write_csv(detail_csv, rows)
    write_csv(summary_csv, [summary])
    reparsed_json.write_text(json.dumps(reparsed_predictions, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary, detail_csv, summary_csv, reparsed_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dirs", nargs="+", type=Path)
    parser.add_argument("--address_threshold", type=float, default=0.88)
    parser.add_argument("--output_root", type=Path, default=Path("results_profile_compare/reparsed_static_compare"))
    parser.add_argument("--aggregate_csv", type=Path, default=Path("results_profile_compare/static_trt_reparsed_summary.csv"))
    args = parser.parse_args()

    summaries = []
    for result_dir in args.result_dirs:
        summary, detail_csv, summary_csv, reparsed_json = reparse_dir(
            result_dir,
            args.address_threshold,
            output_root=args.output_root,
        )
        summaries.append(summary)
        print(f"[OK] {result_dir}")
        print(f"  address_accuracy_mean={summary.get('address_accuracy_mean', 0):.4f}")
        print(f"  field_score_mean={summary.get('field_score_mean', 0):.4f}")
        print(f"  latency_ms_mean={summary.get('latency_ms_mean', 0):.2f}")
        print(f"  saved: {detail_csv}")
        print(f"  saved: {summary_csv}")
        print(f"  saved: {reparsed_json}")

    write_csv(args.aggregate_csv, summaries)
    print(f"[SAVED] aggregate: {args.aggregate_csv}")


if __name__ == "__main__":
    main()
