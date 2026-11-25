"""Publication-grade Matplotlib benchmark visual for SOC Anomaly Triage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def render_benchmark_dashboard(
    benchmark: dict[str, Any],
    output_path: Path,
) -> Path:
    """Render a 4-panel executive benchmark dashboard from verified holdout outputs."""
    models = benchmark["models"]
    cost_curve = benchmark["cost_curve"]
    attack_recall = benchmark["attack_recall"]
    split = benchmark["split_summary"]
    cm = benchmark["cost_matrix"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.4), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1 (Top-Left): Holdout Precision, Recall, F1 Comparison
    ax1 = axes[0, 0]
    ax1.set_facecolor("#F8FAFC")
    model_keys = [
        ("static_siem_rules", "Static SIEM\nRules"),
        ("rolling_zscore", "Rolling\nZ-Score"),
        ("iforest_default", "Isolation Forest\n(Default Cutoff)"),
        ("iforest_cost_tuned", "Isolation Forest\n(Cost-Tuned)"),
    ]
    x = np.arange(len(model_keys))
    width = 0.25

    precs = [models[k]["precision"] * 100 for k, _ in model_keys]
    recs = [models[k]["recall"] * 100 for k, _ in model_keys]
    f1s = [models[k]["f1"] * 100 for k, _ in model_keys]

    b1 = ax1.bar(x - width, precs, width, label="Precision (%)", color="#2563EB", alpha=0.9)
    b2 = ax1.bar(x, recs, width, label="Recall (%)", color="#059669", alpha=0.9)
    b3 = ax1.bar(x + width, f1s, width, label="F1 Score (%)", color="#7C3AED", alpha=0.9)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color="#0F172A",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in model_keys], fontsize=8.5, color="#1E293B")
    ax1.set_ylim(0, 126)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Score (%)", fontsize=9.5, color="#334155")
    ax1.set_title(
        "1. Out-of-Time Holdout Metrics (Days 31–45)",
        fontsize=10.8,
        fontweight="bold",
        color="#0F172A",
        loc="left",
        pad=8,
    )
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax1.legend(loc="upper center", frameon=True, facecolor="#FFFFFF", fontsize=8.0, ncol=3)

    # Panel 2 (Top-Right): Cost-Sensitive Threshold Optimization Curve (Validation Split)
    ax2 = axes[0, 1]
    ax2.set_facecolor("#F8FAFC")
    thresholds = cost_curve["threshold"].to_numpy()
    costs = cost_curve["total_cost_eur"].to_numpy()
    opt_thresh = models["iforest_cost_tuned"]["threshold"]
    opt_idx = int(np.argmin(np.abs(thresholds - opt_thresh)))
    opt_cost_val = float(costs[opt_idx])

    ax2.plot(thresholds, costs, color="#0F766E", linewidth=2.2, label="Validation SOC Cost (€)")
    ax2.axvline(0.0, color="#64748B", linestyle="--", linewidth=1.3, label="Default sklearn Cutoff (0.0)")
    ax2.axvline(
        opt_thresh,
        color="#DC2626",
        linestyle="-",
        linewidth=1.5,
        label=f"Cost-Optimal Cutoff ({opt_thresh:.3f})",
    )
    ax2.scatter([opt_thresh], [opt_cost_val], s=65, color="#DC2626", edgecolor="#FFFFFF", zorder=5)

    ax2.annotate(
        f"Optimal cutoff\n{opt_thresh:.3f} (€{opt_cost_val:,.0f})",
        xy=(opt_thresh, opt_cost_val),
        xytext=(14, 24),
        textcoords="offset points",
        fontsize=8.3,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEE2E2", edgecolor="#DC2626", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1),
    )

    ax2.set_xlabel("Isolation Forest Anomaly Score Threshold", fontsize=9.2, color="#334155")
    ax2.set_ylabel("Expected Operational Cost (€)", fontsize=9.2, color="#334155")
    ax2.set_title(
        f"2. Cost-Matrix Calibration (Days 19–30: €{cm['false_positive_eur']:.0f} FP vs €{cm['false_negative_eur']:,.0f} FN)",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        loc="left",
        pad=8,
    )
    ax2.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", fontsize=8.0)

    # Panel 3 (Bottom-Left): Total Holdout SOC Operational Cost (€)
    ax3 = axes[1, 0]
    ax3.set_facecolor("#F8FAFC")
    cost_vals = [models[k]["total_cost_eur"] for k, _ in model_keys]
    alert_counts = [models[k]["alerts_raised"] for k, _ in model_keys]
    fn_counts = [models[k]["fn"] for k, _ in model_keys]
    bar_colors = ["#DC2626", "#D97706", "#3B82F6", "#16A34A"]

    c_bars = ax3.bar(
        [lbl for _, lbl in model_keys],
        cost_vals,
        color=bar_colors,
        alpha=0.88,
        width=0.55,
    )
    max_cost = max(cost_vals or [1.0])
    ax3.set_ylim(0, max_cost * 1.24)
    for bar, val, alerts_n, fn_n in zip(c_bars, cost_vals, alert_counts, fn_counts):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            val + max_cost * 0.02,
            f"€{val:,.0f}\n({alerts_n} alerts | {fn_n} FN)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#0F172A",
        )

    ax3.set_ylabel("Total Holdout Risk Cost (€)", fontsize=9.5, color="#334155")
    ax3.tick_params(axis="x", labelsize=8.5)
    ax3.set_title(
        "3. Estimated SOC Operational Cost on Unseen Holdout",
        fontsize=10.8,
        fontweight="bold",
        color="#0F172A",
        loc="left",
        pad=8,
    )
    ax3.grid(True, axis="y", linestyle="--", alpha=0.35, color="#94A3B8")

    # Panel 4 (Bottom-Right): Recall by Attack Scenario
    ax4 = axes[1, 1]
    ax4.set_facecolor("#F8FAFC")
    scenario_labels = [
        ("credential_stuffing", "Credential\nStuffing"),
        ("off_hours_priv_esc", "Off-Hours\nPriv Esc"),
        ("slow_exfiltration", "Low-and-Slow\nExfiltration"),
    ]
    sx = np.arange(len(scenario_labels))
    sw = 0.25

    s_static = [attack_recall[k]["static_rules"] * 100 for k, _ in scenario_labels]
    s_z = [attack_recall[k]["zscore_baseline"] * 100 for k, _ in scenario_labels]
    s_iso = [attack_recall[k]["iforest_cost_tuned"] * 100 for k, _ in scenario_labels]

    sb1 = ax4.bar(sx - sw, s_static, sw, label="Static SIEM Rules", color="#DC2626", alpha=0.86)
    sb2 = ax4.bar(sx, s_z, sw, label="Rolling Z-Score", color="#D97706", alpha=0.88)
    sb3 = ax4.bar(sx + sw, s_iso, sw, label="Isolation Forest (Cost-Tuned)", color="#16A34A", alpha=0.90)

    for bars in (sb1, sb2, sb3):
        for bar in bars:
            h = bar.get_height()
            ax4.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.8,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#0F172A",
            )

    ax4.set_xticks(sx)
    ax4.set_xticklabels([lbl for _, lbl in scenario_labels], fontsize=8.8, color="#1E293B")
    ax4.set_ylim(0, 128)
    ax4.set_yticks([0, 20, 40, 60, 80, 100])
    ax4.set_ylabel("Detection Recall (%)", fontsize=9.5, color="#334155")
    ax4.set_title(
        "4. Holdout Detection Recall by Attack Scenario",
        fontsize=10.8,
        fontweight="bold",
        color="#0F172A",
        loc="left",
        pad=8,
    )
    ax4.grid(True, axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax4.legend(loc="upper center", frameon=True, facecolor="#FFFFFF", fontsize=7.8, ncol=3)

    iso_m = models["iforest_cost_tuned"]
    stat_m = models["static_siem_rules"]
    cost_saving_pct = (
        round((1.0 - iso_m["total_cost_eur"] / stat_m["total_cost_eur"]) * 100.0, 1)
        if stat_m["total_cost_eur"] > 0
        else 0.0
    )

    fig.suptitle(
        "SOC Anomaly Triage — SQL Behavioral Features, scikit-learn Benchmark & Cost-Sensitive Alerting",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    fig.text(
        0.5,
        0.946,
        f"Holdout: {split['test_user_days']} user-days ({split['test_incidents']} incidents)  |  "
        f"Cost-Tuned Isolation Forest PR-AUC: {iso_m['pr_auc']:.3f}  |  "
        f"SOC Cost Reduction vs Static Rules: {cost_saving_pct:.1f}%",
        ha="center",
        fontsize=9.3,
        color="#475569",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.93])
    fig.savefig(output_path, dpi=180, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return output_path
