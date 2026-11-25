"""ISO/IEC 27001:2022 aligned alert prioritization and analyst triage queue."""

from __future__ import annotations

from typing import Any

import pandas as pd


def _classify_alert(row: pd.Series) -> tuple[str, str, list[str]]:
    """Infer suspected threat pattern, ISO 27001 control, and analyst signals."""
    signals: list[str] = []
    if row["priv_esc_count"] >= 1:
        signals.append(f"privilege escalations={int(row['priv_esc_count'])}")
    if row["failed_logins"] >= 5 or row["failed_login_ratio"] >= 0.30:
        signals.append(
            f"failed_logins={int(row['failed_logins'])} ({row['failed_login_ratio'] * 100:.0f}%)"
        )
    if row["egress_vs_baseline_ratio"] >= 2.5:
        signals.append(
            f"egress={row['total_egress_mb']:.1f}MB ({row['egress_vs_baseline_ratio']:.1f}x 14d baseline)"
        )
    if row["sensitive_vs_baseline_ratio"] >= 2.5:
        signals.append(
            f"sensitive_hits={int(row['sensitive_access_count'])} ({row['sensitive_vs_baseline_ratio']:.1f}x baseline)"
        )
    if row["off_hours_ratio"] >= 0.35:
        signals.append(f"off_hours_ratio={row['off_hours_ratio']:.2f}")
    if row["unique_ips"] >= 4:
        signals.append(f"unique_ips={int(row['unique_ips'])}")
    if row["max_geo_km"] >= 400:
        signals.append(f"max_geo_jump={row['max_geo_km']:.0f}km")

    if row["priv_esc_count"] >= 1 and row["off_hours_ratio"] >= 0.30:
        return (
            "Off-Hours Privilege Escalation",
            "ISO 27001 A.8.2 (Privileged Access Rights)",
            signals or ["elevated multivariate anomaly score"],
        )
    if row["failed_logins"] >= 6 and row["unique_ips"] >= 4:
        return (
            "Credential Stuffing / Password Spray",
            "ISO 27001 A.8.5 (Secure Authentication)",
            signals or ["elevated multivariate anomaly score"],
        )
    if row["egress_vs_baseline_ratio"] >= 3.0 and row["sensitive_access_count"] >= 4:
        return (
            "Low-and-Slow Data Exfiltration",
            "ISO 27001 A.8.12 (Data Leakage Prevention)",
            signals or ["elevated multivariate anomaly score"],
        )
    return (
        "Anomalous Behavioral Cluster",
        "ISO 27001 A.8.16 (Monitoring Activities)",
        signals or ["multivariate deviation from 14d user baseline"],
    )


def build_triage_queue(scored_test_df: pd.DataFrame) -> pd.DataFrame:
    """Build a prioritized SOC analyst triage queue from cost-tuned Isolation Forest alerts."""
    flagged = scored_test_df[scored_test_df["flagged_iforest_tuned"] == 1].copy()
    if flagged.empty:
        return pd.DataFrame(
            columns=[
                "priority",
                "event_date",
                "user_id",
                "department",
                "anomaly_score",
                "suspected_pattern",
                "iso27001_control",
                "top_signals",
            ]
        )

    flagged = flagged.sort_values("anomaly_score", ascending=False).reset_index(drop=True)
    q75 = float(flagged["anomaly_score"].quantile(0.70))
    q40 = float(flagged["anomaly_score"].quantile(0.35))

    records: list[dict[str, Any]] = []
    for _, row in flagged.iterrows():
        score = float(row["anomaly_score"])
        if score >= q75 or row["priv_esc_count"] >= 1:
            priority = "P1_CRITICAL"
        elif score >= q40:
            priority = "P2_HIGH"
        else:
            priority = "P3_MEDIUM"

        pattern, control, signals = _classify_alert(row)
        records.append(
            {
                "priority": priority,
                "event_date": row["event_date"],
                "user_id": row["user_id"],
                "department": row["department"],
                "anomaly_score": round(score, 4),
                "suspected_pattern": pattern,
                "iso27001_control": control,
                "top_signals": "; ".join(signals[:4]),
            }
        )

    return pd.DataFrame(records)
