"""Pruebas de Etapa C (Diego): pinball_loss, crps_approx, kupiec_test, lgbm_quantile,
evaluate_intervals, drift_report y plot_coverage_by_model.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import build_panel  # noqa: E402
from src.features import build_features, make_fold_dataset  # noqa: E402
from src.metrics import crps_approx, kupiec_test, mae, pinball_loss  # noqa: E402
from src.plots import plot_coverage_by_model  # noqa: E402
from src.probabilistic import (  # noqa: E402
    QUANTILES,
    drift_report,
    evaluate_intervals,
    fix_quantile_crossing,
    lgbm_quantile,
    lgbm_quantile_fold,
)
from src.schema import PREDICTION_COLUMNS, ZONES, validate_predictions  # noqa: E402
from src.validation import load_folds  # noqa: E402


# --------------------------------------------------------------------------- pinball_loss & crps_approx
def test_pinball_loss_hand_and_asymmetry():
    y = np.array([100.0, 100.0])
    q = np.array([90.0, 110.0])  # subestima por 10, sobreestima por 10
    # tau = 0.90: subestimar cuesta 0.9 * 10 = 9; sobreestimar cuesta 0.1 * 10 = 1 -> media 5.0
    assert pinball_loss(y, q, 0.90) == pytest.approx(5.0)
    # tau = 0.10: subestimar cuesta 0.1 * 10 = 1; sobreestimar cuesta 0.9 * 10 = 9 -> media 5.0
    assert pinball_loss(y, q, 0.10) == pytest.approx(5.0)
    # solo subestimación: tau=0.9 penaliza 9 veces más que tau=0.1
    assert pinball_loss([100.0], [90.0], 0.90) == pytest.approx(9.0)
    assert pinball_loss([100.0], [90.0], 0.10) == pytest.approx(1.0)


def test_pinball_loss_at_median_is_half_mae():
    rng = np.random.default_rng(42)
    y = rng.normal(1000, 150, 500)
    q50 = y + rng.normal(0, 30, 500)
    assert pinball_loss(y, q50, 0.50) == pytest.approx(0.5 * mae(y, q50))


def test_pinball_loss_edge_cases():
    assert pinball_loss([10.0, 20.0], [10.0, 20.0], 0.5) == 0.0
    assert np.isnan(pinball_loss([10.0, np.nan], [10.0, 20.0], 0.5))
    with pytest.raises(ValueError):
        pinball_loss([10.0], [10.0], 0.0)
    with pytest.raises(ValueError):
        pinball_loss([10.0], [10.0], 1.0)
    with pytest.raises(ValueError):
        pinball_loss([10.0, 20.0], [10.0], 0.5)
    with pytest.raises(ValueError):
        pinball_loss([], [], 0.5)


def test_crps_approx_formats_and_scaled_flag():
    y = np.array([100.0, 200.0])
    q_dict = {
        0.025: np.array([80.0, 180.0]),
        0.10: np.array([90.0, 190.0]),
        0.50: np.array([100.0, 200.0]),
        0.90: np.array([110.0, 210.0]),
        0.975: np.array([120.0, 220.0]),
    }
    expected_losses = [pinball_loss(y, q_dict[t], t) for t in QUANTILES]
    expected_mean = float(np.mean(expected_losses))

    assert crps_approx(y, q_dict) == pytest.approx(expected_mean)
    assert crps_approx(y, q_dict, scaled=True) == pytest.approx(2.0 * expected_mean)

    df_contract = pd.DataFrame(
        {
            "lower_95": q_dict[0.025],
            "lower_80": q_dict[0.10],
            "y_hat": q_dict[0.50],
            "upper_80": q_dict[0.90],
            "upper_95": q_dict[0.975],
        }
    )
    assert crps_approx(y, df_contract) == pytest.approx(expected_mean)

    mat = np.column_stack([q_dict[t] for t in QUANTILES])
    assert crps_approx(y, mat) == pytest.approx(expected_mean)


# --------------------------------------------------------------------------- kupiec_test
def test_kupiec_exact_match_gives_zero_stat_and_pvalue_one():
    res = kupiec_test(n_violations=50, n_obs=1000, alpha=0.05)
    stat, pval = res
    assert stat == pytest.approx(0.0, abs=1e-12)
    assert pval == pytest.approx(1.0, abs=1e-12)
    assert res["violation_rate"] == pytest.approx(0.05)
    assert res["expected_rate"] == pytest.approx(0.05)


def test_kupiec_analytical_value_and_extremes():
    # Caso analítico conocido: n=100, x=10, alpha=0.05
    # LR = 2 * [10*ln(0.10/0.05) + 90*ln(0.90/0.95)] = 2 * [10*0.69314718 + 90*(-0.05406722)] = 4.13085
    res = kupiec_test(10, 100, 0.05)
    expected_lr = 2.0 * (10 * np.log(0.10 / 0.05) + 90 * np.log(0.90 / 0.95))
    assert res["lr_stat"] == pytest.approx(expected_lr, rel=1e-6)
    assert 0.0 < res["p_value"] < 0.05

    # Extremo x = 0: LR = -2 * n * ln(1 - alpha)
    res_zero = kupiec_test(0, 100, 0.05)
    assert res_zero["lr_stat"] == pytest.approx(-2.0 * 100 * np.log(0.95), rel=1e-6)
    assert np.isfinite(res_zero["p_value"])

    # Extremo x = n: LR = -2 * n * ln(alpha)
    res_all = kupiec_test(100, 100, 0.05)
    assert res_all["lr_stat"] == pytest.approx(-2.0 * 100 * np.log(0.05), rel=1e-6)
    assert 0.0 <= res_all["p_value"] < 1e-50


def test_kupiec_invalid_inputs():
    with pytest.raises(ValueError):
        kupiec_test(0, 0, 0.05)
    with pytest.raises(ValueError):
        kupiec_test(-1, 100, 0.05)
    with pytest.raises(ValueError):
        kupiec_test(101, 100, 0.05)
    with pytest.raises(ValueError):
        kupiec_test(5, 100, 0.0)
    with pytest.raises(ValueError):
        kupiec_test(5, 100, 1.0)


# --------------------------------------------------------------------------- fix_quantile_crossing & synthetic tests
def test_fix_quantile_crossing_restores_monotonicity_and_counts():
    # Fila 0 ordenada; fila 1 con P10 > P50; fila 2 totalmente invertida
    raw = pd.DataFrame(
        [
            [80.0, 90.0, 100.0, 110.0, 120.0],
            [80.0, 105.0, 100.0, 110.0, 120.0],
            [120.0, 110.0, 100.0, 90.0, 80.0],
        ],
        columns=QUANTILES,
    )
    fixed, info = fix_quantile_crossing(raw)
    assert info["n_rows"] == 3
    assert info["n_crossed_rows"] == 2
    assert info["crossing_pct"] == pytest.approx(200.0 / 3.0)
    assert (np.diff(fixed.to_numpy(), axis=1) >= 0).all()
    assert list(fixed.columns) == QUANTILES


def test_dst_transitions_march_and_october_have_no_duplicates_or_nans():
    """En los cambios de horario de Berlín (marzo 23h locales, octubre 25h locales),
    el índice UTC y las features de calendario mantienen continuidad sin duplicados ni NaN.
    """
    for start_date in ("2019-03-30", "2019-10-26"):
        ds = pd.date_range(start_date, periods=72, freq="h", tz="UTC")
        panel = pd.DataFrame({"zone": "DE", "ds": ds, "y": np.linspace(1000, 1200, 72), "tso_forecast": 1100.0})
        feats = build_features(panel)
        assert len(feats) == 72
        assert not feats.duplicated(["zone", "ds"]).any()
        cal_cols = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday"]
        assert not feats[cal_cols].isna().any().any()


def test_lgbm_quantile_matrix_mode_monotonic_and_reproducible():
    rng = np.random.default_rng(42)
    X_tr = pd.DataFrame({"x1": rng.uniform(0, 10, 300), "x2": rng.normal(0, 1, 300)})
    y_tr = 500 + 20 * X_tr["x1"] + rng.normal(0, 15, 300)
    X_te = pd.DataFrame({"x1": np.linspace(1, 9, 40), "x2": np.zeros(40)})

    out1, info1 = lgbm_quantile((X_tr, y_tr), X_te, return_details=True)
    out2 = lgbm_quantile((X_tr, y_tr), X_te)

    pd.testing.assert_frame_equal(out1, out2)
    q_arr = out1[QUANTILES].to_numpy()
    assert (np.diff(q_arr, axis=1) >= 0).all()
    assert "crossing_pct" in info1


@pytest.fixture(scope="module")
def pilot_fold_case():
    panel = build_panel()
    panel = panel[panel["ds"] >= pd.Timestamp("2018-01-01", tz="UTC")]
    fold = next(f for f in load_folds() if f["fold"] == "2019-01")
    return panel, fold


def test_lgbm_quantile_fold_pilot_contract_causality_and_reproducibility(pilot_fold_case):
    panel, fold = pilot_fold_case
    fast_params = {"n_estimators": 80, "n_jobs": 4}
    preds1, times1, details1 = lgbm_quantile_fold(
        panel, fold, params=fast_params, return_details=True
    )
    preds2, _ = lgbm_quantile_fold(panel, fold, params=fast_params)

    assert validate_predictions(preds1)
    assert list(preds1.columns) == PREDICTION_COLUMNS
    assert len(preds1) == 31 * 24 * 5
    assert set(preds1["zone"]) == set(ZONES)
    assert set(preds1["model"]) == {"LGBM_quantile"}
    assert str(preds1["ds"].dt.tz) == "UTC"
    assert not preds1.duplicated(["zone", "ds", "fold", "model"]).any()
    assert not preds1[["y", "y_hat", "lower_80", "upper_80", "lower_95", "upper_95"]].isna().any().any()
    # Monotonicidad completa: lower_95 <= lower_80 <= y_hat <= upper_80 <= upper_95
    assert (preds1["lower_95"] <= preds1["lower_80"]).all()
    assert (preds1["lower_80"] <= preds1["y_hat"]).all()
    assert (preds1["y_hat"] <= preds1["upper_80"]).all()
    assert (preds1["upper_80"] <= preds1["upper_95"]).all()
    # Reproducibilidad exacta con SEED=42
    pd.testing.assert_frame_equal(preds1, preds2)
    assert len(times1) == 5
    assert 0.0 <= details1["crossing_pct"] <= 100.0

    # Causalidad / anti-leakage: alterar una observación del test en t0 no cambia predicciones <= t0 + 23h
    altered = panel.copy()
    t0 = pd.Timestamp("2019-01-15 00:00", tz="UTC")
    altered.loc[altered["ds"] >= t0, "y"] += 50_000.0
    preds_alt, _ = lgbm_quantile_fold(altered, fold, params=fast_params)
    mask_before = preds1["ds"] <= t0 + pd.Timedelta(hours=23)
    pd.testing.assert_frame_equal(
        preds1.loc[mask_before, ["zone", "ds", "y_hat", "lower_80", "upper_80", "lower_95", "upper_95"]],
        preds_alt.loc[mask_before, ["zone", "ds", "y_hat", "lower_80", "upper_80", "lower_95", "upper_95"]],
    )


# --------------------------------------------------------------------------- evaluate_intervals, drift_report & plot
def _synthetic_predictions():
    ds_19 = pd.date_range("2019-01-01", periods=240, freq="h", tz="UTC")
    ds_20 = pd.date_range("2020-04-01", periods=240, freq="h", tz="UTC")
    ds = ds_19.append(ds_20)
    fold = np.where(ds.year == 2019, "2019-01", "2020-04")
    frames = []
    for zone in ["DE", "amprion"]:
        y = np.full(len(ds), 1000.0)
        for model, err, half in [("LGBM_quantile", 5.0, 25.0), ("LGBM_global", 15.0, 20.0)]:
            y_hat = y + err
            frames.append(
                pd.DataFrame(
                    {
                        "zone": zone,
                        "ds": ds,
                        "fold": fold,
                        "model": model,
                        "y": y,
                        "y_hat": y_hat,
                        "lower_80": y_hat - half * 0.6,
                        "upper_80": y_hat + half * 0.6,
                        "lower_95": y_hat - half,
                        "upper_95": y_hat + half,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def test_evaluate_intervals_and_drift_report_columns_and_logic():
    preds = _synthetic_predictions()
    ev = evaluate_intervals(preds)
    required = {
        "model",
        "zone",
        "n",
        "small_sample",
        "mae",
        "coverage_80",
        "coverage_95",
        "n_viol_upper_95",
        "n_viol_lower_95",
        "width_80",
        "width_95",
        "pinball_50",
        "crps_approx",
        "kupiec_pvalue_80",
        "kupiec_pvalue_95",
        "quantile_source",
    }
    assert required <= set(ev.columns)
    assert ev["small_sample"].all()  # n=480 < 500
    q_row = ev[(ev["model"] == "LGBM_quantile") & (ev["zone"] == "DE")].iloc[0]
    g_row = ev[(ev["model"] == "LGBM_global") & (ev["zone"] == "DE")].iloc[0]
    assert q_row["quantile_source"] == "direct_quantiles"
    assert g_row["quantile_source"] == "band_endpoints_approx"

    dr = drift_report(preds)
    assert {"model", "zone", "mae_2019", "mae_2020", "mae_pct_change", "coverage_95_diff"} <= set(dr.columns)
    assert len(dr) == 4


def test_plot_coverage_by_model_returns_axes():
    preds = _synthetic_predictions()
    ev = evaluate_intervals(preds)
    ax = plot_coverage_by_model(ev)
    assert ax is not None
    assert "Cobertura empírica" in ax.get_title()
    assert len(ax.patches) >= 4


def test_saved_lgbm_quantile_predictions_pass_contract():
    csv_path = ROOT / "outputs" / "predictions" / "LGBM_quantile.csv"
    assert csv_path.exists(), "Falta outputs/predictions/LGBM_quantile.csv"
    df = pd.read_csv(csv_path, dtype={"fold": str, "zone": str, "model": str})
    assert validate_predictions(df)
    assert len(df) == 69_480
    assert set(df["zone"]) == set(ZONES)
    assert df["fold"].nunique() == 19


