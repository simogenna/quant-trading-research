"""Kenneth French Data Library loaders (daily and monthly), with local cache.

Files have free-text headers followed by tables; for industry portfolios
the first table holds value-weighted returns, which is what is read here.
Returns are converted from percent to decimals; the library's missing-value
codes (-99.99, -999) become NaN.
"""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path("data/raw")
URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip"
HEADERS = {"User-Agent": "Mozilla/5.0 (research; github.com/simogenna)"}


def parse_french(text: str) -> pd.DataFrame:
    """Parse the first table of a French CSV: monthly (YYYYMM) or daily (YYYYMMDD)."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines)
                 if ln.strip().startswith(",") and any(c.isalpha() for c in ln))
    header = [h.strip() for h in lines[start].split(",")[1:]]
    rows, width = [], None
    for ln in lines[start + 1:]:
        parts = [p.strip() for p in ln.split(",")]
        key = parts[0]
        if not key.isdigit() or len(key) not in (6, 8) or (width and len(key) != width):
            break
        width = len(key)
        rows.append([key, *parts[1:len(header) + 1]])
    df = pd.DataFrame(rows, columns=["date", *header])
    if width == 8:
        idx = pd.to_datetime(df.pop("date"), format="%Y%m%d")
    else:
        idx = pd.to_datetime(df.pop("date"), format="%Y%m") + pd.offsets.MonthEnd(0)
    df.index = idx
    df.index.name = "date"
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.mask(df <= -99.99)
    return df / 100.0


def french(name: str) -> pd.DataFrame:
    path = CACHE / f"{name}.zip"
    if not path.exists():
        req = urllib.request.Request(URL.format(name=name), headers=HEADERS)
        with urllib.request.urlopen(req, timeout=90) as resp:
            payload = resp.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    with zipfile.ZipFile(path) as zf:
        text = zf.read(zf.namelist()[0]).decode("latin-1")
    return parse_french(text)


def market_daily() -> pd.DataFrame:
    """Daily market excess return and risk-free rate, from 1926."""
    return french("F-F_Research_Data_Factors_daily")[["Mkt-RF", "RF"]]


def industries_daily(n: int = 49) -> pd.DataFrame:
    return french(f"{n}_Industry_Portfolios_daily")


def industries_monthly(n: int = 49) -> pd.DataFrame:
    return french(f"{n}_Industry_Portfolios")


def rf_monthly() -> pd.Series:
    return french("F-F_Research_Data_Factors")["RF"]


def to_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """Compound daily returns to Friday-ending weeks."""
    return (1 + daily).resample("W-FRI").prod(min_count=1) - 1


def ensure_numeric(df: pd.DataFrame) -> pd.DataFrame:
    return df.astype(float).replace([np.inf, -np.inf], np.nan)
