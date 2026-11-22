"""Pruebas del escenario de comparación justa (emisión D-1 08:00 UTC). Responsable: Ernesto (B)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models_stats import _fit_sarimax, sarimax_fold, state_space_day_ahead  # noqa: E402
from src.validation import FAIR_GAP, fair_emissions, forecast_origins, load_folds  # noqa: E402
from tests.test_models_stats import FOLD, _daily_series, _zone_panel  # noqa: E402


def test_fair_emissions_are_16h_before_each_day():
    fold = load_folds()[0]
    e = fair_emissions(fold)
    assert FAIR_GAP == 16
    assert (forecast_origins(fold) - e == pd.Timedelta(hours=16)).all()
    assert e[0].hour == 8


def test_state_space_gap_matches_forecast_from_last_observed_hour():
    s = _daily_series()
    res, mu = _fit_sarimax(s.iloc[: 24 * 40], (2, 0, 1))
    res_full = res.apply((s - mu).asfreq("h"))
    origin = s.index[24 * 50]
    mine = state_space_day_ahead(res_full, [origin], mu, gap=16)
    last_obs = origin - pd.Timedelta(hours=17)
    ref = res.apply((s.loc[:last_obs] - mu).asfreq("h")).get_forecast(40)
    assert len(mine) == 24
    assert (mine["ds"].iloc[0] == origin)
    assert np.allclose(mine["y_hat"], ref.predicted_mean.iloc[16:] + mu)
    assert np.allclose(mine["upper_95"], ref.conf_int(alpha=0.05).iloc[16:, 1] + mu)


def test_sarimax_fold_fair_ignores_hours_after_emission():
    """Cambiar la demanda entre D-1 08:00 y D-1 23:00 no altera el pronóstico justo del día D."""
    zp = _zone_panel()
    a, _ = sarimax_fold(zp, FOLD, order=(2, 0, 0), window_days=28, gap=16)
    b_panel = zp.copy()
    day = pd.Timestamp("2019-01-20", tz="UTC")
    late = (b_panel["ds"] >= day - pd.Timedelta(hours=16)) & (b_panel["ds"] < day)
    b_panel.loc[late, "y"] += 10_000
    b, _ = sarimax_fold(b_panel, FOLD, order=(2, 0, 0), window_days=28, gap=16)
    same_day = (a["ds"] >= day) & (a["ds"] < day + pd.Timedelta(days=1))
    assert np.allclose(a.loc[same_day, "y_hat"], b.loc[same_day, "y_hat"])
    # en el escenario principal ese cambio sí se ve (control)
    c, _ = sarimax_fold(zp, FOLD, order=(2, 0, 0), window_days=28)
    d, _ = sarimax_fold(b_panel, FOLD, order=(2, 0, 0), window_days=28)
    assert not np.allclose(c.loc[same_day, "y_hat"], d.loc[same_day, "y_hat"])
