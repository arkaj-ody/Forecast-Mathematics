"""Data loading for the engine: the dashboard revenue series and its companions, from the Part I snapshot.

Two access modes keep the holdout honest *mechanically*:

* ``load_daily("research")`` returns data only up to the holdout origin (6 Nov 2026). The holdout window is
  not merely unused, it is absent, so no research code can peek at it.
* ``load_daily("final", reason=...)`` returns everything and appends a row to the holdout ledger first.

The dashboard rules are those of Part I section 3.3 (reconciled to the penny for January 2026).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C

WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _dashboard_daily() -> pd.DataFrame:
    by_source = pd.read_csv(C.SNAPSHOT_DIR / "snapshot_daily_revenue_by_source.csv", parse_dates=["trip_date"])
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
    hours = pd.read_csv(C.SNAPSHOT_DIR / "snapshot_daily_online_hours.csv", parse_dates=["date"]).set_index("date")
    assert not hours.index.duplicated().any()
    daily["online_hours"] = hours["online_hours"].reindex(spine)
    daily["drivers"] = hours["drivers"].reindex(spine)
    daily["weekday"] = pd.Categorical(np.array(WEEKDAYS)[spine.day_of_week], categories=WEEKDAYS)
    daily.attrs["latest_warehouse_day"] = last_day
    # Reconciliation with the dashboard page (Part I section 3.3): the target must be the number the business uses.
    jan = daily.loc["2026-01"]
    assert abs(jan["revenue"].sum() - 81_359.90) <= 0.05, "January 2026 revenue no longer reconciles"
    assert abs(jan["online_hours"].sum() - 4_608.84) <= 0.05, "January 2026 online hours no longer reconcile"
    return daily


def load_daily(mode: str = "research", reason: str | None = None, through: pd.Timestamp | None = None) -> pd.DataFrame:
    """Daily frame indexed by date: revenue (dashboard, ex VAT), gross_price, bolt_revenue, online_hours,
    drivers, weekday. Early (Uber-era) days can be NaN where no trips were recorded.

    mode="research": truncated at the holdout origin (inclusive). mode="final": everything up to the last
    mature day (FORECAST_ORIGIN by default), and the access is written to the holdout ledger.
    """
    daily = _dashboard_daily()
    if mode == "research":
        out = daily.loc[:C.HOLDOUT_ORIGIN].copy()
    elif mode == "final":
        if not reason:
            raise ValueError("final mode opens the holdout window: give a reason, which is written to the ledger")
        log_holdout_look(what="forecast_engine.load_daily(final)", why=reason)
        out = daily.loc[:(through or C.FORECAST_ORIGIN)].copy()
    elif mode == "everything":
        # For the prospective check only (immature days after the forecast origin). Never for fitting.
        if not reason:
            raise ValueError("give a reason")
        log_holdout_look(what="forecast_engine.load_daily(everything)", why=reason)
        out = daily.copy()
    else:
        raise ValueError(f"unknown mode {mode!r}")
    out.attrs = dict(daily.attrs)
    out.attrs["mode"] = mode
    return out


def log_holdout_look(what: str, why: str) -> None:
    """Append one row to the shared holdout ledger (same columns as Part I section 2.3)."""
    window = (f"{(C.HOLDOUT_ORIGIN + pd.Timedelta(days=1)):%Y-%m-%d}.."
              f"{(C.HOLDOUT_ORIGIN + pd.Timedelta(days=C.HORIZON)):%Y-%m-%d}")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    row = pd.DataFrame([{"logged_at_utc": now, "notebook_run_started_utc": now, "holdout_window": window,
                         "what": what, "why": why}])
    row.to_csv(C.LEDGER_PATH, mode="a", header=not C.LEDGER_PATH.exists(), index=False)


def load_driver_day(mode: str = "research") -> pd.DataFrame:
    """Driver x day panel (anonymous codes) from the Part I snapshot, Bolt only, dashboard VAT basis.
    Columns: date, driver, online_hours, pob_hours, waiting_hours, revenue, paid_trips, central/airport price."""
    raw = pd.read_csv(C.SNAPSHOT_DIR / "snapshot_driver_day.csv", parse_dates=["date"])
    assert not raw.duplicated(["driver", "date"]).any()
    vat = np.where(raw["date"] < C.VAT_BASIS_CHANGE, C.VAT_DIVISOR, 1.0)
    raw["revenue"] = raw["price"] / vat
    if mode == "research":
        raw = raw[raw["date"] <= C.HOLDOUT_ORIGIN]
    elif mode != "final":
        raise ValueError(mode)
    return raw.reset_index(drop=True)


def snapshot_meta() -> dict:
    return json.loads((C.SNAPSHOT_DIR / "snapshot_meta.json").read_text())
