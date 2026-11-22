"""Pruebas de src/models_stats.py. Responsable: Adrián (A)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models_stats import (  # noqa: E402
    arima_forecast,
    entsoe_benchmark,
    ets_day_ahead,
    ets_fold,
    ets_forecast,
    make_predictions,
    recent_residuals,
    residual_diagnostics,
    run_or_load,
    save_train_times,
    seasonal_naive,
    sarimax_fold,
    sarimax_forecast,
    seasonal_naive_fold,
    state_space_day_ahead,
)
from src.schema import PREDICTION_COLUMNS, validate_predictions  # noqa: E402

DS = pd.date_range("2018-01-01", "2019-01-31 23:00", freq="h", tz="UTC")
FOLD = {"fold": "2019-01", "train_start": DS[0],
        "train_end": pd.Timestamp("2018-12-30 23:00", tz="UTC"),
        "test_start": pd.Timestamp("2019-01-01 00:00", tz="UTC"),
        "test_end": pd.Timestamp("2019-01-31 23:00", tz="UTC")}


def _zone_panel(bias=100.0, seed=42):
    rng = np.random.default_rng(seed)
    y = 1000 + 200 * np.sin(np.arange(len(DS)) * 2 * np.pi / 24)
    forecast = y - bias + rng.normal(0, 50, len(DS))  # el operador subestima en `bias` MW
    return pd.DataFrame({"zone": "DE", "ds": DS, "y": y, "tso_forecast": forecast})


def test_recent_residuals_window_and_nans():
    r = pd.Series(np.arange(24 * 10, dtype=float), index=DS[: 24 * 10])
    r.iloc[5] = np.nan
    end = DS[24 * 10 - 1]
    assert len(recent_residuals(r, end)) == 24 * 10 - 1          # toda la historia, sin el NaN
    assert len(recent_residuals(r, end, days=2)) == 48           # solo los últimos 2 días
    assert recent_residuals(r, DS[100]).index.max() == DS[100]   # nunca pasa de `end`


def test_entsoe_benchmark_follows_contract():
    preds = entsoe_benchmark(_zone_panel(), FOLD)
    assert list(preds.columns) == PREDICTION_COLUMNS
    assert validate_predictions(preds)
    assert len(preds) == 31 * 24
    assert (preds["model"] == "ENTSOE").all() and (preds["fold"] == "2019-01").all()


def test_entsoe_benchmark_band_corrects_the_bias():
    """Si el operador subestima 100 MW en train, la banda se corre hacia arriba ≈ 100 MW."""
    preds = entsoe_benchmark(_zone_panel(bias=100.0), FOLD)
    center = ((preds["lower_95"] + preds["upper_95"]) / 2 - preds["y_hat"]).mean()
    assert center == pytest.approx(100, abs=10)


def test_entsoe_benchmark_uses_only_train_residuals():
    """Cambiar los errores del test no altera la banda (los residuos vienen solo del train)."""
    a = _zone_panel()
    b = a.copy()
    in_test = b["ds"] >= FOLD["test_start"]
    b.loc[in_test, "y"] += 5000  # el test cambia muchísimo
    pa, pb = entsoe_benchmark(a, FOLD), entsoe_benchmark(b, FOLD)
    assert np.allclose(pa["upper_95"] - pa["y_hat"], pb["upper_95"] - pb["y_hat"])


def test_make_predictions_is_utc_and_ordered():
    test = pd.DataFrame({"ds": DS[:3], "y": [1.0, 2.0, 3.0]})
    band = pd.DataFrame({"lower_80": [0, 1, 2], "upper_80": [2, 3, 4],
                         "lower_95": [-1, 0, 1], "upper_95": [3, 4, 5]})
    out = make_predictions(test, [1, 2, 3], band, "DE", "2019-01", "X")
    assert str(out["ds"].dt.tz) == "UTC"
    assert list(out.columns) == PREDICTION_COLUMNS


def test_save_train_times_replaces_only_same_model(tmp_path):
    path = tmp_path / "train_times.csv"
    save_train_times([{"model": "A", "zone": "DE", "fold": "2019-01", "seconds": 1.0}], path)
    save_train_times([{"model": "B", "zone": "DE", "fold": "2019-01", "seconds": 2.0}], path)
    save_train_times([{"model": "A", "zone": "DE", "fold": "2019-01", "seconds": 9.0}], path)
    df = pd.read_csv(path)
    assert set(df["model"]) == {"A", "B"}
    assert df.loc[df["model"] == "A", "seconds"].tolist() == [9.0]


# --------------------------------------------------------------------------- seasonal naive
def test_seasonal_naive_copies_the_value_one_season_back():
    idx = pd.date_range("2019-01-01", periods=24 * 14, freq="h", tz="UTC")
    train = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    out = seasonal_naive(train, horizon=24, season=168)
    assert out.index[0] == idx[-1] + pd.Timedelta(hours=1)
    assert out["y_hat"].tolist() == train.iloc[-168:-144].tolist()  # misma hora, una semana antes
    assert {"lower_80", "upper_80", "lower_95", "upper_95"} <= set(out.columns)


def test_seasonal_naive_refuses_horizon_longer_than_season():
    idx = pd.date_range("2019-01-01", periods=100, freq="h", tz="UTC")
    with pytest.raises(ValueError):
        seasonal_naive(pd.Series(1.0, index=idx), horizon=48, season=24)


def test_seasonal_naive_fold_is_day_ahead_and_follows_contract():
    zp = _zone_panel()
    preds = seasonal_naive_fold(zp, FOLD, season=24)
    assert validate_predictions(preds)
    assert (preds["model"] == "SNaive24").all()
    s = zp.set_index("ds")["y"]
    expected = s.reindex(preds["ds"] - pd.Timedelta(hours=24)).to_numpy()
    assert np.allclose(preds["y_hat"], expected)
    # cada valor copiado es anterior al origen de su día (00:00 del día pronosticado)
    origin = preds["ds"].dt.floor("D")
    assert ((preds["ds"] - pd.Timedelta(hours=24)) < origin).all()


def test_seasonal_naive_fold_band_uses_only_train():
    a = _zone_panel()
    b = a.copy()
    b.loc[b["ds"] >= FOLD["test_start"], "y"] *= 3
    pa, pb = seasonal_naive_fold(a, FOLD), seasonal_naive_fold(b, FOLD)
    assert np.allclose(pa["upper_95"] - pa["y_hat"], pb["upper_95"] - pb["y_hat"])


# --------------------------------------------------------------------------- ETS
def _daily_series(days=60, seed=7):
    idx = pd.date_range("2018-11-01", periods=24 * days, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    y = 1000 + 300 * np.sin(np.arange(len(idx)) * 2 * np.pi / 24) + rng.normal(0, 20, len(idx)).cumsum() * 0.1
    return pd.Series(y, index=idx, name="y")


def test_ets_forecast_has_native_nested_intervals():
    out = ets_forecast(_daily_series(), horizon=24)
    assert len(out) == 24
    assert (out["lower_95"] <= out["lower_80"]).all() and (out["upper_80"] <= out["upper_95"]).all()


def test_ets_day_ahead_matches_statsmodels():
    """El atajo con estados filtrados reproduce el pronóstico de statsmodels (media y banda)."""
    import warnings

    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    s = _daily_series()
    train = s.iloc[: 24 * 40]
    spec = dict(error="add", trend=None, seasonal="add", seasonal_periods=24)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ETSModel(train.asfreq("h"), **spec).fit(disp=False)
    origin = s.index[24 * 50]
    upto = s.loc[: origin - pd.Timedelta(hours=1)]
    ref_res = ETSModel(upto.asfreq("h"), **spec).smooth(res.params)
    ref = ref_res.get_prediction(start=len(upto), end=len(upto) + 23).summary_frame(alpha=0.05)
    states = ETSModel(s.asfreq("h"), **spec).smooth(res.params).states
    alpha = dict(zip(res.param_names, np.asarray(res.params)))["smoothing_level"]
    mine = ets_day_ahead(states, [origin], alpha, ref_res.mse)
    assert np.allclose(mine["y_hat"], ref["mean"])
    assert np.allclose(mine["upper_95"], ref["pi_upper"])


def test_ets_fold_is_causal_and_follows_contract():
    zp = _zone_panel()
    a, _ = ets_fold(zp, FOLD, window_days=28)
    assert validate_predictions(a)
    assert (a["model"] == "ETS").all() and len(a) == 31 * 24
    b_panel = zp.copy()
    b_panel.loc[b_panel["ds"] >= pd.Timestamp("2019-01-20", tz="UTC"), "y"] += 10_000
    b, _ = ets_fold(b_panel, FOLD, window_days=28)
    before = a["ds"] < pd.Timestamp("2019-01-20", tz="UTC")
    assert np.allclose(a.loc[before, "y_hat"], b.loc[before, "y_hat"])  # el futuro no cambia el pasado


# --------------------------------------------------------------------------- ARIMA / SARIMA(X)
def _stationary_daily(days=60, seed=11):
    idx = pd.date_range("2018-11-01", periods=24 * days, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    return pd.Series(1000 + 300 * np.sin(np.arange(len(idx)) * 2 * np.pi / 24)
                     + rng.normal(0, 20, len(idx)), index=idx, name="y")


def test_arima_forecast_native_intervals_and_sparse_lags():
    out = arima_forecast(_stationary_daily(), horizon=24, order=([1, 2, 24], 0, 0))
    assert out.notna().all().all()
    assert len(out) == 24
    assert (out["lower_95"] <= out["lower_80"]).all() and (out["upper_80"] <= out["upper_95"]).all()


def test_state_space_day_ahead_matches_refit_free_forecast():
    """La predicción dinámica desde cada origen = filtrar hasta o - 1h y pronosticar (mismos parámetros)."""
    from src.models_stats import _fit_sarimax

    s = _daily_series()
    res, mu = _fit_sarimax(s.iloc[: 24 * 40], (2, 0, 1))
    res_full = res.apply((s - mu).asfreq("h"))
    origin = s.index[24 * 50]
    mine = state_space_day_ahead(res_full, [origin], mu)
    ref = res.apply((s.loc[: origin - pd.Timedelta(hours=1)] - mu).asfreq("h")).get_forecast(24)
    assert np.allclose(mine["y_hat"], ref.predicted_mean + mu)
    assert np.allclose(mine["upper_95"], ref.conf_int(alpha=0.05).iloc[:, 1] + mu)


def test_sarimax_fold_is_causal_and_follows_contract():
    zp = _zone_panel()
    a, info = sarimax_fold(zp, FOLD, order=(2, 0, 0), window_days=28)
    assert validate_predictions(a)
    assert (a["model"] == "ARIMA").all() and len(a) == 31 * 24
    assert {"seconds", "aic", "converged"} <= set(info)
    b_panel = zp.copy()
    b_panel.loc[b_panel["ds"] >= pd.Timestamp("2019-01-20", tz="UTC"), "y"] += 10_000
    b, _ = sarimax_fold(b_panel, FOLD, order=(2, 0, 0), window_days=28)
    before = a["ds"] < pd.Timestamp("2019-01-20", tz="UTC")
    assert np.allclose(a.loc[before, "y_hat"], b.loc[before, "y_hat"])


def test_sarimax_fold_with_exog_uses_it():
    zp = _zone_panel(bias=0.0)
    with_x, _ = sarimax_fold(zp, FOLD, order=(1, 0, 0), window_days=28, model_name="SARIMAX",
                             exog_col="tso_forecast")
    without, _ = sarimax_fold(zp, FOLD, order=(1, 0, 0), window_days=28)
    err = lambda p: (p["y"] - p["y_hat"]).abs().mean()
    assert err(with_x) < err(without)  # la exógena informativa ayuda


def test_sarimax_forecast_with_exog_and_argument_checks():
    s = _stationary_daily()
    x = s + np.random.default_rng(3).normal(0, 30, len(s))   # exógena informativa
    out = sarimax_forecast(s.iloc[:-24], 24, (1, 0, 0), (0, 0, 0, 0), x.iloc[:-24], x.iloc[-24:])
    assert out.notna().all().all() and len(out) == 24
    with pytest.raises(ValueError):
        sarimax_forecast(s.iloc[:-24], 24, (1, 0, 0), (0, 0, 0, 0), exog_train=x.iloc[:-24])


def test_sarimax_fold_imputes_missing_exog_causally():
    """Un día sin pronóstico del operador en el train no rompe el ajuste (decisión D1)."""
    zp = _zone_panel(bias=0.0)
    hole = (zp["ds"] >= pd.Timestamp("2018-12-10", tz="UTC")) & (zp["ds"] < pd.Timestamp("2018-12-11", tz="UTC"))
    zp.loc[hole, "tso_forecast"] = np.nan
    preds, info = sarimax_fold(zp, FOLD, order=(1, 0, 0), window_days=28, model_name="SARIMAX",
                               exog_col="tso_forecast")
    assert validate_predictions(preds) and preds.notna().all().all()
    assert info["beta_exog"] > 0   # la exógena entra con signo positivo (más pronóstico, más demanda)


# --------------------------------------------------------------------------- correr o cargar
def test_run_or_load_computes_once_then_reads(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return entsoe_benchmark(_zone_panel(), FOLD), [
            {"model": "ENTSOE", "zone": "DE", "fold": "2019-01", "seconds": 0.1}]

    times = tmp_path / "times.csv"
    a = run_or_load("ENTSOE", compute, recalculate=True, out_dir=tmp_path, times_path=times)
    b = run_or_load("ENTSOE", compute, recalculate=False, out_dir=tmp_path, times_path=times)
    assert len(calls) == 1                       # la segunda vez no recalcula
    assert times.exists() and len(a) == len(b)
    assert np.allclose(a["y_hat"], b["y_hat"], atol=0.005)


# --------------------------------------------------------------------------- diagnóstico de residuos
def test_residual_diagnostics_accepts_white_noise():
    r = np.random.default_rng(42).normal(0, 1, 5000)
    d = residual_diagnostics(r).set_index("prueba")
    assert not d["rechaza_H0"].any()   # ruido blanco normal: ningún test debería rechazar


def test_residual_diagnostics_detects_problems():
    rng = np.random.default_rng(42)
    e = rng.standard_t(df=3, size=5000)                 # colas pesadas -> no normal
    ar = np.zeros(5000)
    for t in range(1, 5000):
        ar[t] = 0.7 * ar[t - 1] + e[t]                  # autocorrelación
    vol = e * np.repeat(rng.uniform(0.5, 3, 50), 100)   # varianza por tramos -> ARCH
    assert residual_diagnostics(ar).set_index("prueba").loc["Ljung-Box (rezago 24)", "rechaza_H0"]
    assert residual_diagnostics(e).set_index("prueba").loc["Jarque-Bera", "rechaza_H0"]
    assert residual_diagnostics(vol).set_index("prueba").loc["ARCH LM (24 rezagos)", "rechaza_H0"]


def test_sarimax_fold_can_return_fitted_results():
    preds, info, res = sarimax_fold(_zone_panel(), FOLD, order=(1, 0, 0), window_days=28, return_results=True)
    assert len(res.resid) == 28 * 24 and validate_predictions(preds)
