"""Live data for the engine: a fresh read-only pull into the engine's own snapshot files.

Part I's snapshot (exports/revenue_forecast/snapshot_*.csv, pulled 21 Dec 2026) is never overwritten. The live
pull is used for two things only:

1. a *prospective check*: the forecasts made at the frozen origin (19 Dec 2026) scored against days that matured
   after the snapshot was taken; and
2. a *live forecast* from the latest mature day (today minus the two-day buffer).

The SQL is Part I section 3.1 verbatim (dashboard date and VAT rules; online hours net of Bolt breaks), and the
January 2026 reconciliation must still pass.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C
from .data import WEEKDAYS

LIVE_DIR = C.ENGINE_DIR / "live"

DAILY_BY_SOURCE_SQL = """
SELECT d2.date AS trip_date,
       LOWER(TRIM(t.source)) AS source,
       COUNT(*) AS rows_n,
       COUNT(t.trip_price_in_pound) AS priced_rows,
       SUM(t.trip_price_in_pound) AS gross_price
FROM rep_fact_trips t
JOIN dim_date d2 ON (
    (LOWER(t.source) IN ('autocab', 'cabtreasure') AND DATE(t.pickupduetime) = d2.date)
    OR (LOWER(t.source) = 'uber' AND t.dim_booking_date_id = d2.dim_date_id)
    OR (LOWER(t.source) NOT IN ('autocab', 'cabtreasure', 'uber') AND t.dim_actual_date_id = d2.dim_date_id)
)
WHERE d2.date >= :start
GROUP BY 1, 2
ORDER BY 1, 2
"""

DAILY_HOURS_SQL = """
WITH perf_day AS (
    SELECT f.dim_driver_id AS driver_id, d.date, SUM(f.online_time_in_hrs) AS online_hours
    FROM rep_fact_driver_performance f
    JOIN dim_date d ON f.dim_date_id = d.dim_date_id
    WHERE d.date >= :start
    GROUP BY 1, 2
),
breaks AS (
    SELECT b.dim_driver_id AS driver_id, b.shift_start_datetime::date AS date,
           SUM(COALESCE(b.break_time_min, 0)) / 60.0 AS break_hours
    FROM fact_shift_activity b
    WHERE b.shift_start_datetime >= :start
    GROUP BY 1, 2
)
SELECT p.date,
       SUM(GREATEST(COALESCE(p.online_hours, 0) - COALESCE(b.break_hours, 0), 0)) AS online_hours,
       SUM(p.online_hours) AS raw_online_hours,
       COUNT(DISTINCT p.driver_id) AS drivers
FROM perf_day p
LEFT JOIN breaks b ON b.driver_id = p.driver_id AND b.date = p.date
GROUP BY 1
ORDER BY 1
"""

ARRIVAL_SQL = """
SELECT d.date AS trip_date, SUM(t.trip_price_in_pound) AS price,
       SUM(t.trip_price_in_pound) FILTER (WHERE t.created_at < d.date + INTERVAL '30 hours') AS price_by_0600_next_day,
       MAX(t.created_at) AS last_created_at
FROM rep_fact_trips t
JOIN dim_date d ON t.dim_actual_date_id = d.dim_date_id
WHERE LOWER(t.source) = 'bolt' AND d.date >= :start
GROUP BY 1
ORDER BY 1
"""


def pull_live(env_file=None) -> dict:
    """Read-only pull of the daily revenue-by-source, hours and Bolt arrival tables into LIVE_DIR."""
    from dotenv import dotenv_values
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import URL

    env = dotenv_values(env_file or (C.PROJECT_DIR / ".env"))
    engine = create_engine(
        URL.create("postgresql+psycopg", username=env["DWH_USER"], password=env["DWH_PASSWORD"],
                   host=env["DWH_HOST"], port=int(env["DWH_PORT"]), database=env["DWH_NAME"]),
        pool_pre_ping=True,
        connect_args={"sslmode": "require", "connect_timeout": 30, "options": "-c default_transaction_read_only=on"})
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    with engine.connect() as connection:
        assert connection.execute(text("SHOW transaction_read_only")).scalar_one() == "on", "session must be read-only"
        server_now = connection.execute(text("SELECT now()")).scalar_one()
        by_source = pd.read_sql(text(DAILY_BY_SOURCE_SQL), connection, params={"start": C.HISTORY_START.date()})
        hours = pd.read_sql(text(DAILY_HOURS_SQL), connection, params={"start": C.HISTORY_START.date()})
        arrival = pd.read_sql(text(ARRIVAL_SQL), connection,
                              params={"start": (C.FORECAST_ORIGIN - pd.Timedelta(days=30)).date()})
    engine.dispose()
    by_source.to_csv(LIVE_DIR / "live_daily_revenue_by_source.csv", index=False)
    hours.to_csv(LIVE_DIR / "live_daily_online_hours.csv", index=False)
    arrival.to_csv(LIVE_DIR / "live_revenue_arrival.csv", index=False)
    meta = {"pulled_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "server_time": str(server_now)}
    (LIVE_DIR / "live_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_live_daily() -> pd.DataFrame:
    """The live pull, transformed exactly like data.load_daily (dashboard rules), with the reconciliation check.
    attrs['last_mature_day'] = server date minus 2 days (the Part I buffer rule)."""
    by_source = pd.read_csv(LIVE_DIR / "live_daily_revenue_by_source.csv", parse_dates=["trip_date"])
    assert not by_source.duplicated(["trip_date", "source"]).any()
    no_priced = by_source["priced_rows"].eq(0)
    by_source["gross_price_filled"] = by_source["gross_price"].where(~no_priced, 0.0)
    divide = by_source["source"].isin(C.VAT_ALWAYS_SOURCES) | (by_source["trip_date"] < C.VAT_BASIS_CHANGE)
    by_source["dashboard_revenue"] = np.where(divide, by_source["gross_price_filled"] / C.VAT_DIVISOR,
                                              by_source["gross_price_filled"])
    last_day = by_source["trip_date"].max()
    spine = pd.date_range(C.HISTORY_START, last_day, freq="D", name="date")
    daily = pd.DataFrame(index=spine)
    grouped = by_source.groupby("trip_date")
    daily["revenue"] = grouped["dashboard_revenue"].sum().reindex(spine)
    daily["gross_price"] = grouped["gross_price_filled"].sum().reindex(spine)
    daily["bolt_revenue"] = (by_source[by_source["source"] == "bolt"].groupby("trip_date")["dashboard_revenue"]
                             .sum().reindex(spine))
    hours = pd.read_csv(LIVE_DIR / "live_daily_online_hours.csv", parse_dates=["date"]).set_index("date")
    daily["online_hours"] = hours["online_hours"].reindex(spine)
    daily["drivers"] = hours["drivers"].reindex(spine)
    daily["weekday"] = pd.Categorical(np.array(WEEKDAYS)[spine.day_of_week], categories=WEEKDAYS)
    jan = daily.loc["2026-01"]
    assert abs(jan["revenue"].sum() - 81_359.90) <= 0.05, "live pull: January 2026 revenue no longer reconciles"
    meta = json.loads((LIVE_DIR / "live_meta.json").read_text())
    server_day = pd.Timestamp(meta["server_time"][:10])
    daily.attrs["latest_warehouse_day"] = last_day
    daily.attrs["last_mature_day"] = min(server_day - pd.Timedelta(days=2), last_day)
    daily.attrs["pulled_at_utc"] = meta["pulled_at_utc"]
    return daily


def revisions_against_snapshot(live: pd.DataFrame, snapshot: pd.DataFrame) -> pd.DataFrame:
    """Days whose revenue changed between the Part I snapshot and the live pull (warehouse revisions)."""
    common = snapshot.index.intersection(live.index)
    diff = (live.loc[common, "revenue"] - snapshot.loc[common, "revenue"]).abs()
    out = pd.DataFrame({"snapshot": snapshot.loc[common, "revenue"], "live": live.loc[common, "revenue"], "abs diff": diff})
    return out[out["abs diff"] > 0.01]
