"""Deterministic synthetic SME security telemetry generator (auth + network egress).

Produces 45 days of realistic multi-department security logs (~25k+ raw events)
spanning three temporal regimes:
  - Days 1-18:  Clean operational baseline (for unsupervised model training)
  - Days 19-30: Validation window with injected attacks (for cost-matrix threshold tuning)
  - Days 31-45: Unseen out-of-time holdout test window with injected attacks

Benign power-user spikes (Engineering/IT backups, Sales travel) are intentionally
modeled so naive static SIEM rules suffer realistic false positives and false negatives.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import random
from typing import Any


@dataclass(frozen=True)
class EmployeeProfile:
    user_id: str
    department: str
    base_events_per_day: int
    base_egress_mb: float
    base_sensitive_hits: float
    base_off_hours_prob: float
    base_travel_prob: float
    base_fail_prob: float


DEPARTMENTS: list[tuple[str, int, float, float, float, float, float]] = [
    # dept, count, base_egress_mb, sensitive_hits, off_hours_prob, travel_prob, fail_prob
    ("Engineering", 12, 185.0, 2.2, 0.14, 0.04, 0.04),
    ("IT_Admin", 6, 210.0, 3.5, 0.18, 0.03, 0.03),
    ("Finance", 10, 32.0, 1.8, 0.04, 0.03, 0.05),
    ("Operations", 10, 48.0, 1.2, 0.06, 0.06, 0.06),
    ("Sales", 12, 40.0, 1.0, 0.08, 0.14, 0.08),
]

ATTACK_TYPES = (
    "credential_stuffing",
    "off_hours_priv_esc",
    "slow_exfiltration",
)


def build_employee_roster(seed: int = 42) -> list[EmployeeProfile]:
    """Create 50 deterministic SME employee behavioral profiles across 5 departments."""
    rng = random.Random(seed)
    roster: list[EmployeeProfile] = []
    idx = 1
    for dept, count, egress, sens, off_h, travel, fail_p in DEPARTMENTS:
        for _ in range(count):
            roster.append(
                EmployeeProfile(
                    user_id=f"emp_{idx:03d}",
                    department=dept,
                    base_events_per_day=rng.randint(10, 16),
                    base_egress_mb=round(egress * rng.uniform(0.75, 1.25), 2),
                    base_sensitive_hits=round(sens * rng.uniform(0.7, 1.3), 2),
                    base_off_hours_prob=round(off_h * rng.uniform(0.8, 1.2), 3),
                    base_travel_prob=round(travel * rng.uniform(0.8, 1.2), 3),
                    base_fail_prob=round(fail_p * rng.uniform(0.8, 1.2), 3),
                )
            )
            idx += 1
    return roster


def generate_security_events(days: int = 45, seed: int = 42) -> list[dict[str, Any]]:
    """Generate raw security telemetry events with ground-truth attack labels."""
    rng = random.Random(seed)
    roster = build_employee_roster(seed=seed)
    start_day = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

    # Plan deterministic attack injections strictly after the 18-day training baseline:
    # Validation (days 19-30): 24 incident user-days (8 per attack type)
    # Holdout test (days 31-45): 30 incident user-days (10 per attack type)
    incident_schedule: dict[tuple[str, int], str] = {}
    non_tech_users = [u for u in roster if u.department in ("Finance", "Operations", "Sales")]
    all_users = list(roster)

    def _schedule_window(day_start: int, day_end: int, per_type: int) -> None:
        for attack_type in ATTACK_TYPES:
            pool = non_tech_users if attack_type in ("slow_exfiltration", "off_hours_priv_esc") else all_users
            placed = 0
            while placed < per_type:
                day_num = rng.randint(day_start, day_end)
                emp = rng.choice(pool)
                key = (emp.user_id, day_num)
                if key not in incident_schedule:
                    incident_schedule[key] = attack_type
                    placed += 1

    _schedule_window(19, 30, per_type=8)
    _schedule_window(31, 45, per_type=10)

    events: list[dict[str, Any]] = []
    event_id = 1

    for day_idx in range(days):
        day_num = day_idx + 1
        day_date = start_day + timedelta(days=day_idx)
        day_str = day_date.strftime("%Y-%m-%d")

        for emp in roster:
            attack = incident_schedule.get((emp.user_id, day_num), "benign")
            home_ip_prefix = f"10.{10 + (int(emp.user_id.split('_')[1]) % 40)}"
            n_events = max(6, int(rng.gauss(emp.base_events_per_day, 2.0)))

            # Realistic benign operational spikes so static rules & univariate z-scores face genuine noise
            is_benign_backup_day = (
                attack == "benign"
                and emp.department in ("Engineering", "IT_Admin")
                and rng.random() < 0.14
            )
            is_benign_travel_day = (
                attack == "benign"
                and rng.random() < emp.base_travel_prob
            )
            is_benign_lockout_day = (
                attack == "benign"
                and rng.random() < 0.035
            )
            is_benign_audit_day = (
                attack == "benign"
                and emp.department in ("Finance", "Operations")
                and rng.random() < 0.03
            )

            # Determine daily event count and behavioral parameters
            if attack == "credential_stuffing":
                n_events += rng.randint(6, 12)
            elif attack == "off_hours_priv_esc":
                n_events += rng.randint(3, 6)
            elif attack == "slow_exfiltration":
                n_events += rng.randint(4, 7)

            for ev_i in range(n_events):
                is_off_hours = 1 if rng.random() < emp.base_off_hours_prob else 0
                hour = rng.choice([1, 2, 3, 4, 22, 23]) if is_off_hours else rng.randint(8, 18)
                minute = rng.randint(0, 59)
                ts = day_date.replace(hour=hour, minute=minute, second=rng.randint(0, 59))

                login_failed = 1 if rng.random() < emp.base_fail_prob else 0
                source_ip = f"{home_ip_prefix}.1.{rng.choice([10, 11])}"
                geo_distance_km = round(rng.uniform(0.0, 25.0), 1)
                egress_mb = round(max(0.2, rng.gauss(emp.base_egress_mb / n_events, 3.5)), 2)
                sensitive_access = 1 if rng.random() < (emp.base_sensitive_hits / n_events) else 0
                priv_escalation = 0

                if is_benign_backup_day and ev_i == 0:
                    # Legitimate large engineering/IT backup (often > 500 MB)
                    egress_mb = round(rng.uniform(470.0, 760.0), 2)
                if is_benign_travel_day and ev_i < 3:
                    source_ip = f"172.20.{rng.randint(1, 5)}.{rng.randint(10, 200)}"
                    geo_distance_km = round(rng.uniform(220.0, 620.0), 1)
                if is_benign_lockout_day and ev_i < 6:
                    login_failed = 1
                if is_benign_audit_day and ev_i < 4:
                    # Quarter-end legitimate finance/ops report pulls (single-axis egress/sensitive spike)
                    egress_mb = round(rng.uniform(22.0, 38.0), 2)
                    sensitive_access = 1

                # Inject stealthy, realistic attack signatures onto targeted subset of day's events
                if attack == "credential_stuffing" and ev_i < 9:
                    login_failed = 1 if ev_i < 7 else 0
                    source_ip = f"198.51.{rng.randint(10, 240)}.{rng.randint(2, 250)}"
                    geo_distance_km = round(rng.uniform(280.0, 1100.0), 1)
                    if ev_i >= 5:
                        is_off_hours = 1
                        ts = day_date.replace(hour=rng.choice([2, 3, 4]), minute=minute, second=ev_i)
                elif attack == "off_hours_priv_esc" and ev_i < 4:
                    is_off_hours = 1
                    ts = day_date.replace(hour=rng.choice([1, 2, 3, 23]), minute=minute, second=ev_i)
                    priv_escalation = 1 if ev_i == 0 else 0
                    sensitive_access = 1
                    source_ip = f"203.0.113.{rng.randint(10, 45)}"
                    geo_distance_km = round(rng.uniform(90.0, 390.0), 1)
                    egress_mb = round(rng.uniform(10.0, 24.0), 2)
                elif attack == "slow_exfiltration" and ev_i < 6:
                    # Stealthy low-and-slow egress (~180-290 MB total, domestic proxy IP < 260 km):
                    # stays BELOW both static 500 MB and 500 km SIEM rules, yet 4x-8x user baseline!
                    egress_mb = round(rng.uniform(28.0, 46.0), 2)
                    sensitive_access = 1
                    if ev_i < 3:
                        is_off_hours = 1
                        ts = day_date.replace(hour=rng.choice([22, 23, 1, 2]), minute=minute, second=ev_i)
                    source_ip = f"192.0.2.{rng.randint(20, 45)}"
                    geo_distance_km = round(rng.uniform(40.0, 260.0), 1)

                events.append(
                    {
                        "event_id": event_id,
                        "event_ts": ts.isoformat(),
                        "event_date": day_str,
                        "day_num": day_num,
                        "user_id": emp.user_id,
                        "department": emp.department,
                        "source_ip": source_ip,
                        "login_failed": login_failed,
                        "is_off_hours": is_off_hours,
                        "geo_distance_km": geo_distance_km,
                        "egress_mb": egress_mb,
                        "sensitive_access": sensitive_access,
                        "priv_escalation": priv_escalation,
                        "attack_label": attack,
                    }
                )
                event_id += 1

    return events
