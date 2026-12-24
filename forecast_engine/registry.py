"""Candidate registry. Each research stream adds models with the @register decorator in its own module under
forecast_engine/candidates/, so streams never edit a shared file. `load_candidates()` imports them all."""
from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from typing import Callable

CANDIDATES: dict = {}


@dataclass(frozen=True)
class Candidate:
    name: str
    fn: Callable
    stream: str
    family: str
    holiday_capable: bool
    description: str


def register(name: str, stream: str, family: str, holiday_capable: bool, description: str):
    def wrap(fn):
        if name in CANDIDATES and CANDIDATES[name].fn is not fn:
            raise ValueError(f"candidate {name!r} registered twice")
        CANDIDATES[name] = Candidate(name, fn, stream, family, holiday_capable, description)
        return fn
    return wrap


def load_candidates() -> dict:
    from . import candidates as pkg
    for info in pkgutil.iter_modules(pkg.__path__):
        if not info.name.startswith("_"):
            importlib.import_module(f"{pkg.__name__}.{info.name}")
    return CANDIDATES
