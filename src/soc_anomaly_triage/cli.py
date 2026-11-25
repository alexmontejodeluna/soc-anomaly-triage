"""CLI entrypoint for running the full SOC Anomaly Triage pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .generator import generate_security_events
from .models import CostMatrix, run_benchmark
from .plotting import render_benchmark_dashboard
from .triage import build_triage_queue
from .warehouse import SecurityWarehouse


def cmd_run(
    db_path: Path,
    output_dir: Path,
    chart_path: Path,
    days: int,
    fp_cost: float,
    fn_cost: float,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    events = generate_security_events(days=days, seed=42)
    warehouse = SecurityWarehouse(db_path)
    loaded = warehouse.load_events(events, reset=True)
    dept_df = warehouse.department_summary()
    features_df = warehouse.build_user_daily_features()

    cm = CostMatrix(false_positive_eur=fp_cost, false_negative_eur=fn_cost)
    benchmark = run_benchmark(features_df, cost_matrix=cm)
    triage_df = build_triage_queue(benchmark["scored_test_df"])

    triage_csv = output_dir / "triage_queue.csv"
    triage_df.to_csv(triage_csv, index=False)

    render_benchmark_dashboard(benchmark, output_path=chart_path)

    summary = {
        "raw_events_loaded": loaded,
        "user_day_feature_rows": len(features_df),
        "department_telemetry": dept_df.to_dict(orient="records"),
        "split_summary": benchmark["split_summary"],
        "cost_matrix": benchmark["cost_matrix"],
        "models": benchmark["models"],
        "attack_recall": benchmark["attack_recall"],
        "triage_queue_rows": len(triage_df),
        "triage_queue_top5": triage_df.head(5).to_dict(orient="records"),
        "artifacts": {
            "chart": str(chart_path),
            "triage_csv": str(triage_csv),
        },
    }
    summary_json = output_dir / "benchmark_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="soc-anomaly-triage",
        description="SQL + scikit-learn cybersecurity anomaly detection & cost-sensitive SOC triage",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run end-to-end telemetry ingestion, SQL features, ML benchmark, and chart")
    p_run.add_argument("--db-path", type=Path, default=Path("data/soc_telemetry.db"))
    p_run.add_argument("--output-dir", type=Path, default=Path("outputs"))
    p_run.add_argument("--chart-path", type=Path, default=Path("assets/soc_triage_overview.png"))
    p_run.add_argument("--days", type=int, default=45)
    p_run.add_argument("--fp-cost", type=float, default=25.0)
    p_run.add_argument("--fn-cost", type=float, default=2500.0)

    args = parser.parse_args()
    if args.command == "run":
        summary = cmd_run(
            db_path=args.db_path,
            output_dir=args.output_dir,
            chart_path=args.chart_path,
            days=args.days,
            fp_cost=args.fp_cost,
            fn_cost=args.fn_cost,
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
