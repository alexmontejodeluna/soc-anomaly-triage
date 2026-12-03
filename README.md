# SOC Anomaly Triage

**Cybersecurity log analytics, SQL window-function feature engineering, `scikit-learn` anomaly detection benchmark, and cost-sensitive alert triage mapped to ISO/IEC 27001 controls.**

Small and mid-size security teams face two competing failures with static SIEM rules: **alert fatigue** from benign power-user spikes (engineering backups, sales travel) and **blind spots** against stealthy attacks such as low-and-slow data exfiltration or off-hours privilege escalation. **SOC Anomaly Triage** ingests 45 days of multi-department authentication and network egress logs into SQLite (27,664 raw events), computes per-user 14-day behavioral baselines using backward-looking SQL window functions (zero lookahead leakage), benchmarks Static SIEM Rules, Rolling Z-Score, and `scikit-learn` Isolation Forest on a strict 3-way temporal split, and optimizes alert thresholds using an explicit Security Operations cost matrix (€25 false positive vs €2,500 missed incident).

![SOC Anomaly Triage Benchmark Overview](assets/soc_triage_overview.png)

---

## Quickstart (Run Locally in 60 Seconds)

```bash
git clone https://github.com/alexmontejodeluna/soc-anomaly-triage.git
cd soc-anomaly-triage

python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# macOS / Linux:        source .venv/bin/activate

pip install -e ".[dev]"

# Run the end-to-end SQL + scikit-learn benchmark, triage queue export, and dashboard chart
python -m soc_anomaly_triage.cli run

# Run the automated test suite (including SQL zero-lookahead leakage tests)
python -m pytest -v
```

Generated outputs:
- `outputs/triage_queue.csv` — Prioritized `P1_CRITICAL` / `P2_HIGH` / `P3_MEDIUM` analyst queue mapped to ISO 27001 Annex A controls
- `outputs/benchmark_summary.json` — Full verified holdout metrics and department telemetry
- `assets/soc_triage_overview.png` — 4-panel executive benchmark dashboard

---

## Verified Out-of-Time Holdout Results (Days 31–45: 750 User-Days, 30 Incidents)

All models are trained strictly on Days 1–18 (unsupervised baseline, 900 user-days), thresholds are calibrated on Days 19–30 (600 user-days, 24 incidents), and metrics below are measured on completely unseen Days 31–45:

| Detector | Precision | Recall | F1 Score | PR-AUC | Alerts Raised | False Negatives | Est. SOC Cost (€) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static SIEM Rules** | 9.5% | 33.3% | 14.8% | — | 105 | 20 | €52,375 |
| **Rolling Z-Score (Cost-Tuned)** | 78.4% | 96.7% | 86.6% | 0.965 | 37 | 1 | €2,700 |
| **Isolation Forest (Default Cutoff `0.0`)** | 71.4% | 100.0% | 83.3% | 0.991 | 42 | 0 | €300 |
| **Isolation Forest (Cost-Tuned Cutoff `0.0053`)** | **76.9%** | **100.0%** | **87.0%** | **0.991** | **39** | **0** | **€225** |

- **99.6% reduction in estimated operational risk cost** vs static SIEM rules (€52,375 → €225), and **62.9% fewer analyst alerts** (105 → 39).
- **100% holdout recall across all 3 attack scenarios** (Credential Stuffing, Off-Hours Privilege Escalation, and Low-and-Slow Exfiltration), whereas static rules caught 0% of low-and-slow exfiltration staying under the 500 MB global egress cap.

---

## Sample Prioritized ISO 27001 Triage Queue (`outputs/triage_queue.csv`)

| Priority | Date | User | Department | Score | Suspected Pattern | ISO 27001 Control | Top Behavioral Signals |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| `P1_CRITICAL` | 2026-02-02 | `emp_034` | Operations | `0.1218` | Low-and-Slow Data Exfiltration | ISO 27001 A.8.12 | `egress=239.7MB (4.4x 14d baseline); sensitive_hits=6 (7.0x baseline); unique_ips=7` |
| `P1_CRITICAL` | 2026-02-14 | `emp_033` | Operations | `0.1195` | Low-and-Slow Data Exfiltration | ISO 27001 A.8.12 | `egress=272.4MB (5.7x 14d baseline); sensitive_hits=8 (6.6x baseline); unique_ips=7` |
| `P1_CRITICAL` | 2026-02-09 | `emp_013` | IT_Admin | `0.1003` | Credential Stuffing / Password Spray | ISO 27001 A.8.5 | `failed_logins=8 (44%); off_hours_ratio=0.39; unique_ips=11; max_geo_jump=936km` |

---

## Key Technical Decisions

1. **Zero-lookahead SQL window features:** User baselines (`egress_vs_baseline_ratio`, `sensitive_vs_baseline_ratio`, `unique_ips_delta`, `off_hours_delta`) are computed inside SQLite using `ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING`, verified by an automated mutation test (`test_sql_window_features_have_zero_lookahead_leakage`).
2. **Strict 3-way temporal evaluation:** Unsupervised fitting (Days 1–18), cost-matrix calibration (Days 19–30), and out-of-time evaluation (Days 31–45) are strictly separated to prevent both temporal and threshold leakage.
3. **Asymmetric cost-sensitive thresholding:** Instead of relying on `scikit-learn`'s default `0.0` score cutoff, the decision boundary minimizes expected SOC operational cost (`€25 × FP + €2,500 × FN`), balancing analyst workload against breach impact.
4. **Actionable ISO/IEC 27001:2022 mapping:** Every flagged alert is enriched with human-readable contributing signals and mapped to Annex A controls (`A.8.2`, `A.8.5`, `A.8.12`, `A.8.16`) so analysts know *why* a session was escalated.

---

## Project Structure

```text
soc-anomaly-triage/
├── assets/
│   └── soc_triage_overview.png      # 4-panel verified benchmark dashboard
├── src/soc_anomaly_triage/
│   ├── generator.py                 # Deterministic 45-day SME security log generator
│   ├── warehouse.py                 # SQLite schema & backward-looking SQL window features
│   ├── models.py                    # Static rules, Z-score, Isolation Forest & cost optimizer
│   ├── triage.py                    # ISO 27001 Annex A mapping & analyst triage queue
│   ├── plotting.py                  # Executive Matplotlib benchmark dashboard renderer
│   └── cli.py                       # Single-command reproducible pipeline runner
└── tests/
    └── test_pipeline.py             # SQL leakage test, holdout benchmark & triage tests
```

## Author

**Alejandro Montejo de Luna**

## License

MIT — see [LICENSE](LICENSE).
