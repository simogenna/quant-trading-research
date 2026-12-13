import numpy as np
import pandas as pd
import pytest

from qtr import data, pipeline
from qtr import volatility as vol


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(0)
    days = pd.bdate_range("1970-01-02", "1993-12-31")
    g = vol.GarchFit(2e-6, 0.03, 0.10, 0.90, 6.0, 0.0003)
    mkt = pd.DataFrame({"Mkt-RF": vol.simulate_gjr(g, len(days), seed=1), "RF": 0.0002}, index=days)
    d49 = days[days < "1974-01-01"]
    common = rng.normal(0, 0.008, (len(d49), 1))
    ind_d = pd.DataFrame(common + rng.normal(0, 0.006, (len(d49), 49)), index=d49,
                         columns=[f"Ind{i}" for i in range(49)])
    months = pd.date_range("1955-01-31", "1990-12-31", freq="ME")
    ind_m = pd.DataFrame(rng.normal(0.008, 0.05, (len(months), 49)), index=months,
                         columns=[f"Ind{i}" for i in range(49)])
    m10 = pd.date_range("1950-01-31", "1985-12-31", freq="ME")
    ind10 = pd.DataFrame(rng.normal(0.008, 0.045, (len(m10), 10)), index=m10,
                         columns=[f"I{i}" for i in range(10)])
    rf = pd.Series(0.003, index=m10)
    return mkt, ind_d, ind_m, ind10, rf


def test_all_notes_run_offline(synthetic, tmp_path, monkeypatch):
    mkt, ind_d, ind_m, ind10, rf = synthetic
    monkeypatch.setattr(data, "market_daily", lambda: mkt)
    monkeypatch.setattr(data, "industries_daily", lambda n=49: ind_d)
    monkeypatch.setattr(data, "industries_monthly", lambda n=49: ind_m if n == 49 else ind10)
    monkeypatch.setattr(data, "rf_monthly", lambda: rf)
    out = pipeline.main(str(tmp_path))
    assert {"note001", "note002", "note003", "note004", "note005"} <= set(out)
    for f in ["001_vol_forecasts.png", "001_var_exceptions.png", "002_regimes.png", "003_statarb.png",
              "004_ml_rotation.png", "005_bayesian_portfolios.png"]:
        assert (tmp_path / "docs" / f).exists(), f
    for n in ["001", "002", "003", "004", "005"]:
        assert (tmp_path / "results" / n / "summary.md").exists()
    assert out["note002"]["n_variants"] == 3 and out["note003"]["n_variants"] == 4
