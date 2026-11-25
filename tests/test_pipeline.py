"""Unit and integration tests for SQL leakage prevention, ML benchmark, and ISO 27001 triage."""

from __future__ import annotations

from pathlib import Path

from soc_anomaly_triage.generator import generate_security_events
from soc_anomaly_triage.models import CostMatrix, run_benchmark
from soc_anomaly_triage.triage import build_triage_queue
from soc_anomaly_triage.warehouse import SecurityWarehouse


def test_sql_window_features_have_zero_lookahead_leakage(tmp_path: Path) -> None:
    """Modifying a future day's egress must never alter an earlier day's rolling baseline."""
    events_base = generate_security_events(days=25, seed=42)
    wh1 = SecurityWarehouse(tmp_path / "base.db")
    wh1.load_events(events_base)
    f1 = wh1.build_user_daily_features()

    # Mutate day 25 egress drastically for emp_001
    events_mut = [dict(e) for e in events_base]
    for e in events_mut:
        if e["user_id"] == "emp_001" and e["day_num"] == 25:
            e["egress_mb"] = 99999.0

    wh2 = SecurityWarehouse(tmp_path / "mut.db")
    wh2.load_events(events_mut)
    f2 = wh2.build_user_daily_features()

    early1 = f1[(f1["user_id"] == "emp_001") & (f1["day_num"] <= 20)].reset_index(drop=True)
    early2 = f2[(f2["user_id"] == "emp_001") & (f2["day_num"] <= 20)].reset_index(drop=True)

    assert early1["egress_vs_baseline_ratio"].equals(early2["egress_vs_baseline_ratio"])
    assert early1["sensitive_vs_baseline_ratio"].equals(early2["sensitive_vs_baseline_ratio"])


def test_benchmark_cost_tuned_iforest_beats_static_rules(tmp_path: Path) -> None:
    events = generate_security_events(days=45, seed=42)
    wh = SecurityWarehouse(tmp_path / "bench.db")
    wh.load_events(events)
    features_df = wh.build_user_daily_features()

    result = run_benchmark(features_df, cost_matrix=CostMatrix(25.0, 2500.0))

    assert result["split_summary"]["train_user_days"] == 900
    assert result["split_summary"]["val_user_days"] == 600
    assert result["split_summary"]["test_user_days"] == 750
    assert result["split_summary"]["test_incidents"] == 30

    static_m = result["models"]["static_siem_rules"]
    iso_m = result["models"]["iforest_cost_tuned"]

    # Cost-tuned Isolation Forest should materially lower SOC operational cost vs static rules
    assert iso_m["total_cost_eur"] < static_m["total_cost_eur"]
    assert iso_m["recall"] >= 0.85
    assert iso_m["pr_auc"] is not None and iso_m["pr_auc"] >= 0.85

    # Low-and-slow exfiltration stays below the 500 MB static rule, so ML recall should beat static
    assert (
        result["attack_recall"]["slow_exfiltration"]["iforest_cost_tuned"]
        > result["attack_recall"]["slow_exfiltration"]["static_rules"]
    )


def test_triage_queue_maps_iso27001_controls_and_priorities(tmp_path: Path) -> None:
    events = generate_security_events(days=45, seed=42)
    wh = SecurityWarehouse(tmp_path / "triage.db")
    wh.load_events(events)
    features_df = wh.build_user_daily_features()

    result = run_benchmark(features_df)
    queue = build_triage_queue(result["scored_test_df"])

    assert len(queue) == result["models"]["iforest_cost_tuned"]["alerts_raised"]
    assert set(queue["priority"].unique()).issubset({"P1_CRITICAL", "P2_HIGH", "P3_MEDIUM"})
    assert queue["iso27001_control"].str.startswith("ISO 27001 A.").all()
    assert (queue["top_signals"].str.len() > 5).all()
