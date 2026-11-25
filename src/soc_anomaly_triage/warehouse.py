"""SQLite security telemetry warehouse and SQL window-function feature engineering."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Any, Iterator

import pandas as pd

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS security_events (
    event_id INTEGER PRIMARY KEY,
    event_ts TEXT NOT NULL,
    event_date TEXT NOT NULL,
    day_num INTEGER NOT NULL,
    user_id TEXT NOT NULL,
    department TEXT NOT NULL,
    source_ip TEXT NOT NULL,
    login_failed INTEGER NOT NULL CHECK (login_failed IN (0, 1)),
    is_off_hours INTEGER NOT NULL CHECK (is_off_hours IN (0, 1)),
    geo_distance_km REAL NOT NULL,
    egress_mb REAL NOT NULL,
    sensitive_access INTEGER NOT NULL CHECK (sensitive_access IN (0, 1)),
    priv_escalation INTEGER NOT NULL CHECK (priv_escalation IN (0, 1)),
    attack_label TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_user_day
    ON security_events (user_id, day_num, event_date);

CREATE INDEX IF NOT EXISTS idx_events_day
    ON security_events (day_num);
"""

# Backward-looking SQL CTE + window-function feature engineering (ZERO lookahead leakage).
# Each user's daily metrics are compared against their own strictly prior 14-day rolling mean.
USER_DAILY_FEATURES_SQL = """
WITH daily_agg AS (
    SELECT
        day_num,
        event_date,
        user_id,
        department,
        COUNT(*) AS total_events,
        SUM(login_failed) AS failed_logins,
        ROUND(1.0 * SUM(login_failed) / COUNT(*), 4) AS failed_login_ratio,
        COUNT(DISTINCT source_ip) AS unique_ips,
        ROUND(MAX(geo_distance_km), 2) AS max_geo_km,
        ROUND(1.0 * SUM(is_off_hours) / COUNT(*), 4) AS off_hours_ratio,
        ROUND(SUM(egress_mb), 2) AS total_egress_mb,
        SUM(sensitive_access) AS sensitive_access_count,
        SUM(priv_escalation) AS priv_esc_count,
        MAX(CASE WHEN attack_label != 'benign' THEN 1 ELSE 0 END) AS is_incident,
        MAX(CASE WHEN attack_label != 'benign' THEN attack_label ELSE 'benign' END) AS attack_type
    FROM security_events
    GROUP BY day_num, event_date, user_id, department
),
with_baselines AS (
    SELECT
        *,
        COALESCE(
            AVG(total_egress_mb) OVER (
                PARTITION BY user_id
                ORDER BY day_num
                ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING
            ),
            total_egress_mb
        ) AS baseline_egress_14d,
        COALESCE(
            AVG(sensitive_access_count) OVER (
                PARTITION BY user_id
                ORDER BY day_num
                ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING
            ),
            sensitive_access_count
        ) AS baseline_sensitive_14d,
        COALESCE(
            AVG(unique_ips) OVER (
                PARTITION BY user_id
                ORDER BY day_num
                ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING
            ),
            unique_ips
        ) AS baseline_ips_14d,
        COALESCE(
            AVG(off_hours_ratio) OVER (
                PARTITION BY user_id
                ORDER BY day_num
                ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING
            ),
            off_hours_ratio
        ) AS baseline_off_hours_14d
    FROM daily_agg
)
SELECT
    day_num,
    event_date,
    user_id,
    department,
    total_events,
    failed_logins,
    failed_login_ratio,
    unique_ips,
    max_geo_km,
    off_hours_ratio,
    total_egress_mb,
    sensitive_access_count,
    priv_esc_count,
    ROUND(total_egress_mb / MAX(baseline_egress_14d, 1.0), 3) AS egress_vs_baseline_ratio,
    ROUND(sensitive_access_count / MAX(baseline_sensitive_14d, 0.5), 3) AS sensitive_vs_baseline_ratio,
    ROUND(unique_ips - baseline_ips_14d, 3) AS unique_ips_delta,
    ROUND(off_hours_ratio - baseline_off_hours_14d, 4) AS off_hours_delta,
    is_incident,
    attack_type
FROM with_baselines
ORDER BY day_num ASC, user_id ASC;
"""

DEPARTMENT_SUMMARY_SQL = """
SELECT
    department,
    COUNT(DISTINCT user_id) AS employees,
    COUNT(*) AS raw_events,
    ROUND(SUM(egress_mb), 1) AS total_egress_mb,
    SUM(login_failed) AS total_failed_logins,
    SUM(priv_escalation) AS total_priv_esc_events
FROM security_events
GROUP BY department
ORDER BY raw_events DESC;
"""


class SecurityWarehouse:
    """SQLite analytical warehouse for raw security telemetry and SQL feature tables."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        if str(db_path) != ":memory:":
            db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def load_events(self, events: list[dict[str, Any]], reset: bool = True) -> int:
        rows = [
            (
                e["event_id"],
                e["event_ts"],
                e["event_date"],
                e["day_num"],
                e["user_id"],
                e["department"],
                e["source_ip"],
                e["login_failed"],
                e["is_off_hours"],
                e["geo_distance_km"],
                e["egress_mb"],
                e["sensitive_access"],
                e["priv_escalation"],
                e["attack_label"],
            )
            for e in events
        ]
        with self.connect() as conn:
            if reset:
                conn.execute("DELETE FROM security_events;")
            conn.executemany(
                """
                INSERT INTO security_events (
                    event_id, event_ts, event_date, day_num, user_id, department,
                    source_ip, login_failed, is_off_hours, geo_distance_km,
                    egress_mb, sensitive_access, priv_escalation, attack_label
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            return len(rows)

    def build_user_daily_features(self) -> pd.DataFrame:
        """Execute SQL CTE + window-function feature query into a pandas DataFrame."""
        with self.connect() as conn:
            return pd.read_sql_query(USER_DAILY_FEATURES_SQL, conn)

    def department_summary(self) -> pd.DataFrame:
        """Return raw telemetry KPIs aggregated by department."""
        with self.connect() as conn:
            return pd.read_sql_query(DEPARTMENT_SUMMARY_SQL, conn)
