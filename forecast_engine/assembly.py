"""Assembly: the frozen selection rule of the pre-registered plan, applied mechanically.

Rule (research_notes/Forecasting engine/forecast-engine-plan.md, "Selection rule"):

1. Pool = holiday-capable candidates with complete tune, early and festive backtests and finite output, plus the
   incumbent.
2. Hansen-Lunde-Nason T_max model confidence set at alpha = 0.25 on per-origin tune MAE.
3. Engine = equal-weight log-scale combination of the MCS members, at most the four with the lowest tune MAE; if
   the combination's tune MAE is above the best single member's, the engine is that member.
4. Guards: engine early-fold MAE <= 1.05 x incumbent's; engine festive-fold MAE <= incumbent's. If a guard fails,
   step 3 is repeated without the member that most worsens the guard.
5. Calendar-free bases are paired with the overlay of lowest leave-one-season-out error (done before step 1 by
   re-backtesting each base with that overlay; see `repair_bases`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from .protocol import Forecast, combine, model_confidence_set, per_origin_scores

INCUMBENT = "sarimax_airline_x"
FOLDS = ("tune", "early", "festive")
EXPECTED_ROWS = {fold: len(origins) * C.HORIZON for fold, origins in C.FOLDS.items()}


def complete_models(errors: pd.DataFrame) -> list:
    """Models with every fold present in full and finite point forecasts."""
    ok = []
    for name, frame in errors.groupby("model"):
        counts = frame.groupby("fold").size().to_dict()
        if all(counts.get(f, 0) == EXPECTED_ROWS[f] for f in FOLDS) and np.isfinite(frame["point_log"]).all():
            ok.append(name)
    return ok


def fold_mae(errors: pd.DataFrame, fold: str) -> pd.Series:
    scores = per_origin_scores(errors[errors["fold"] == fold])
    return scores.groupby("model")["MAE"].mean()


@dataclass
class Selection:
    pool: list
    mcs: pd.DataFrame
    members: list
    engine_name: str
    engine_errors: pd.DataFrame
    trace: list = field(default_factory=list)


def select_engine(errors: pd.DataFrame, pool: list, alpha: float = 0.25, k_max: int = 4,
                  engine_name: str = "engine") -> Selection:
    """Apply rule steps 2-4 to the backtests of `pool` (which must include the incumbent)."""
    assert INCUMBENT in pool
    trace = []
    errors = errors[errors["model"].isin(pool)]
    tune_scores = per_origin_scores(errors[errors["fold"] == "tune"])
    losses = tune_scores.pivot(index="origin", columns="model", values="MAE")[pool]
    mcs = model_confidence_set(losses, alpha=alpha)
    in_set = mcs.index[mcs[f"in {1 - alpha:.0%} MCS"]].tolist()          # sorted by mean loss
    trace.append(f"MCS({1 - alpha:.0%}) over {len(pool)} pooled models keeps {len(in_set)}: {in_set}")
    members = in_set[:k_max]
    if len(in_set) > k_max:
        trace.append(f"capped at the {k_max} lowest-MAE members: {members}")

    mae = {f: fold_mae(errors, f) for f in FOLDS}
    excluded = []
    while True:
        if len(members) == 1:
            engine_errors = errors[errors["model"] == members[0]].assign(model=engine_name)
            trace.append(f"single member: engine = {members[0]}")
        else:
            engine_errors = combine(errors, members, engine_name)
            comb = {f: fold_mae(engine_errors, f)[engine_name] for f in FOLDS}
            best_single = min(members, key=lambda m: mae["tune"][m])
            trace.append(f"combination of {members}: tune MAE {comb['tune']:.2f} vs best single "
                         f"{best_single} {mae['tune'][best_single]:.2f}")
            if comb["tune"] > mae["tune"][best_single]:
                trace.append("combination does not beat its best member on tune: engine = best single member")
                members = [best_single]
                continue
        eng = {f: fold_mae(engine_errors, f)[engine_name] for f in FOLDS}
        early_ok = eng["early"] <= 1.05 * mae["early"][INCUMBENT]
        festive_ok = eng["festive"] <= mae["festive"][INCUMBENT]
        trace.append(f"guards: early {eng['early']:.2f} <= 1.05 x {mae['early'][INCUMBENT]:.2f} -> {early_ok}; "
                     f"festive {eng['festive']:.2f} <= {mae['festive'][INCUMBENT]:.2f} -> {festive_ok}")
        if early_ok and festive_ok:
            break
        fold = "early" if not early_ok else "festive"
        if len(members) == 1:
            # The only member fails a guard: move to the next MCS model not yet tried.
            excluded.append(members[0])
            remaining = [m for m in in_set if m not in excluded] or [INCUMBENT]
            trace.append(f"single member {members[0]} fails the {fold} guard; trying {remaining[0]}")
            members = [remaining[0]]
            if remaining[0] == INCUMBENT:
                engine_errors = errors[errors["model"] == INCUMBENT].assign(model=engine_name)
                trace.append("fallback: engine = incumbent")
                break
            continue
        worst = max(members, key=lambda m: mae[fold][m])
        trace.append(f"{fold} guard fails: dropping {worst}")
        members = [m for m in members if m != worst]
    return Selection(pool, mcs, members, engine_name, engine_errors, trace)


class CombinedModel:
    """Equal-weight log-scale combination of member models (callables hist, horizon -> Forecast)."""

    def __init__(self, members: dict):
        self.members = members

    def __call__(self, hist, horizon):
        outs = {name: fn(hist, horizon) for name, fn in self.members.items()}
        point = pd.concat([o.point_log for o in outs.values()], axis=1).mean(axis=1)
        overlay_sd = None
        sds = [o.info.get("overlay_sd") for o in outs.values() if o.info.get("overlay_sd") is not None]
        if sds:
            overlay_sd = pd.concat(sds, axis=1).mean(axis=1)
        return Forecast(point, None, {"members": {k: v.point_log for k, v in outs.items()}, "overlay_sd": overlay_sd})
