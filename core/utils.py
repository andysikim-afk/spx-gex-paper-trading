from __future__ import annotations

import math
import os
from decimal import Decimal
from typing import Any, Iterable

import numpy as np


def safe_float(x: Any, default: float = np.nan) -> float:
    if x is None:
        return default
    if isinstance(x, Decimal):
        x = float(x)
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def is_valid_number(x: Any) -> bool:
    try:
        return np.isfinite(float(x))
    except Exception:
        return False


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return default


def env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return default


def getattr_any(obj: Any, names: Iterable[str], default: Any = None) -> Any:
    if obj is None:
        return default
    for name in names:
        dashed = name.replace("_", "-")
        camel = "".join([name.split("_")[0]] + [p.capitalize() for p in name.split("_")[1:]])
        if isinstance(obj, dict):
            for key in (name, dashed, camel):
                if key in obj:
                    return obj[key]
        for attr in (name, dashed, camel):
            if hasattr(obj, attr):
                return getattr(obj, attr)
    return default


def normalize_iv(iv: Any) -> float:
    x = safe_float(iv, np.nan)
    if not is_valid_number(x) or x <= 0:
        return np.nan
    return x / 100.0 if x > 3.0 else x


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_gamma(spot: float, strike: float, dte_days: int, iv: float, rate: float = 0.045) -> float:
    spot = safe_float(spot)
    strike = safe_float(strike)
    iv = normalize_iv(iv)
    if not is_valid_number(spot) or not is_valid_number(strike) or not is_valid_number(iv) or spot <= 0 or strike <= 0 or iv <= 0:
        return np.nan
    t = max(float(dte_days) / 365.0, 1.0 / 365.0)
    d1 = (math.log(spot / strike) + (rate + 0.5 * iv * iv) * t) / (iv * math.sqrt(t))
    return norm_pdf(d1) / (spot * iv * math.sqrt(t))


def round_to_step(x: float, step: float = 5.0) -> float:
    if not is_valid_number(x):
        return np.nan
    return round(float(x) / step) * step


def fmt_price(x: Any, decimals: int = 2) -> str:
    v = safe_float(x)
    if not is_valid_number(v):
        return "n/a"
    return f"{v:,.{decimals}f}"


def fmt_level(x: Any) -> str:
    v = safe_float(x)
    if not is_valid_number(v):
        return "n/a"
    return f"{v:,.0f}"


def fmt_money(x: Any) -> str:
    v = safe_float(x)
    if not is_valid_number(v):
        return "n/a"
    sign = "-" if v < 0 else ""
    v = abs(v)
    if v >= 1e9:
        return f"{sign}${v/1e9:,.1f}B"
    if v >= 1e6:
        return f"{sign}${v/1e6:,.1f}M"
    return f"{sign}${v:,.0f}"


def pct_level(level: Any, spot: Any) -> str:
    l = safe_float(level)
    s = safe_float(spot)
    if not is_valid_number(l) or not is_valid_number(s) or s <= 0:
        return "n/a"
    return f"{(l / s - 1.0) * 100.0:+.2f}%"
