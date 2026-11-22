"""Pruebas anti-leakage del pipeline de features. Responsable: Ernesto (B).

Se saltan mientras ``src/features.py`` no esté implementado; al implementarlo deben pasar.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")

from src import features  # noqa: E402
from src.schema import HORIZON  # noqa: E402


def _toy_panel(hours=24 * 30):
    ds = pd.date_range("2019-01-01", periods=hours, freq="h", tz="UTC")
    frames = []
    for i, zone in enumerate(["50hertz", "amprion"]):
        y = 1000 * (i + 1) + 100 * np.sin(2 * np.pi * np.arange(hours) / 24)
        frames.append(pd.DataFrame({"zone": zone, "ds": ds, "y": y, "tso_forecast": y * 1.01}))
    return pd.concat(frames, ignore_index=True)


def _build(panel):
    try:
        return features.build_features(panel)
    except NotImplementedError:
        pytest.skip("build_features aún no implementado (etapa de Ernesto)")


def test_lags_are_at_least_horizon():
    assert min(features.LAGS) >= HORIZON


def test_future_change_does_not_alter_past_features():
    """Si cambia y en t0, ninguna feature hasta t0 + 23 h puede cambiar."""
    panel = _toy_panel()
    base = _build(panel)
    t0 = panel["ds"].iloc[24 * 20]
    altered = panel.copy()
    altered.loc[altered["ds"] == t0, "y"] += 1e6
    changed = _build(altered)
    cols = [c for c in base.columns if c not in ("y", "zone", "ds")]
    mask = base["ds"] <= t0 + pd.Timedelta(hours=HORIZON - 1)
    pd.testing.assert_frame_equal(
        base.loc[mask, cols].reset_index(drop=True),
        changed.loc[mask, cols].reset_index(drop=True),
    )


def test_no_contemporaneous_target_in_features():
    out = _build(_toy_panel())
    cols = [c for c in out.columns if c not in ("y", "zone", "ds")]
    assert not any("actual" in c for c in cols)


def test_pipeline_fit_ignores_test_block():
    """Cambiar datos posteriores al train no debe cambiar lo aprendido por ``fit``."""
    panel = _toy_panel()
    cut = panel["ds"].iloc[24 * 20]
    try:
        p1 = features.FeaturePipeline().fit(panel[panel["ds"] < cut])
    except NotImplementedError:
        pytest.skip("FeaturePipeline aún no implementado (etapa de Ernesto)")
    altered = panel.copy()
    altered.loc[altered["ds"] >= cut, "y"] *= 10
    p2 = features.FeaturePipeline().fit(altered[altered["ds"] < cut])
    x1, _ = p1.transform(panel)
    x2, _ = p2.transform(panel)
    pd.testing.assert_frame_equal(x1, x2)


# --- Etapa B: pasos sin estado -------------------------------------------------

def test_lags_for_scenarios():
    assert features.lags_for(24) == [24, 48, 168]
    assert features.lags_for(48) == [48, 72, 168]


def test_holiday_uses_berlin_local_date():
    ds = pd.date_range("2019-12-20", "2019-12-28", freq="h", tz="UTC")
    panel = pd.DataFrame({"zone": "DE", "ds": ds, "y": 1.0, "tso_forecast": 1.0})
    out = features.build_features(panel)
    row = out[out["ds"] == pd.Timestamp("2019-12-24 23:00", tz="UTC")]
    assert row["is_holiday"].item() == 1
    row = out[out["ds"] == pd.Timestamp("2019-12-24 22:00", tz="UTC")]
    assert row["is_holiday"].item() == 0


def test_fair_scenario_has_no_leakage():
    panel = _toy_panel()
    t0 = panel["ds"].iloc[24 * 20]
    altered = panel.copy()
    altered.loc[altered["ds"] == t0, "y"] += 1e6
    a = features.build_features(panel, min_lag=48)
    b = features.build_features(altered, min_lag=48)
    cols = [c for c in a.columns if c not in ("y", "zone", "ds")]
    mask = a["ds"] <= t0 + pd.Timedelta(hours=47)
    pd.testing.assert_frame_equal(
        a.loc[mask, cols].reset_index(drop=True),
        b.loc[mask, cols].reset_index(drop=True),
    )


def test_without_tso_has_no_operator_columns():
    out = features.build_features(_toy_panel(), use_tso=False)
    assert not [c for c in out.columns if c.startswith("tso")]


def test_build_features_keeps_rows_and_order():
    panel = _toy_panel()
    out = features.build_features(panel)
    assert len(out) == len(panel)
    assert list(out[["zone", "ds"]].itertuples(index=False)) == sorted(
        panel[["zone", "ds"]].itertuples(index=False))


# --- Etapa B: pipeline con estado ------------------------------------------------

def test_inverse_transform_uses_each_zone_scale():
    pipe = features.FeaturePipeline().fit(_toy_panel())
    out = pipe.inverse_transform_target(np.array([1.0, 1.0]), ["50hertz", "amprion"])
    assert out[0] == pytest.approx(pipe.zone_scale_["50hertz"])
    assert out[1] == pytest.approx(pipe.zone_scale_["amprion"])
    assert pipe.zone_scale_["amprion"] > pipe.zone_scale_["50hertz"]


def test_transform_scales_mw_columns_and_keeps_zone_index():
    panel = _toy_panel()
    pipe = features.FeaturePipeline().fit(panel)
    X, y = pipe.transform(panel)
    assert list(X.index.names) == ["zone", "ds"]
    assert X["zone"].dtype.name == "category"
    assert not X.drop(columns="zone").isna().any().any()
    raw = features.build_features(panel).set_index(["zone", "ds"]).loc[y.index]
    scale = pipe.zone_scale_["amprion"]
    first_amprion = y.loc["amprion"].index[0]
    assert y.loc[("amprion", first_amprion)] == pytest.approx(raw.loc[("amprion", first_amprion), "y"] / scale)
    assert X.loc[("amprion", first_amprion), "lag_24"] == pytest.approx(
        raw.loc[("amprion", first_amprion), "lag_24"] / scale)


def test_make_fold_dataset_on_real_fold_has_no_nan_and_full_test():
    from src.data import build_panel
    from src.validation import load_folds

    panel = build_panel()
    fold = next(f for f in load_folds() if f["fold"] == "2019-01")
    Xtr, ytr, Xte, yte, pipe = features.make_fold_dataset(panel, fold)
    assert not Xte.drop(columns="zone").isna().any().any()
    assert len(Xte) == 31 * 24 * 5
    assert Xtr.index.get_level_values("ds").max() <= fold["train_end"]
    assert Xte.index.get_level_values("ds").min() == fold["test_start"]


def test_make_fold_dataset_imputes_missing_operator_forecast():
    """El 2018-09-24 falta el pronóstico del operador en TransnetBW (decisión D1)."""
    from src.data import build_panel
    from src.validation import load_folds

    panel = build_panel()
    fold = next(f for f in load_folds() if f["fold"] == "2019-01")
    Xtr, *_ = features.make_fold_dataset(panel, fold)
    day = Xtr.xs("transnetbw", level="zone").loc["2018-09-24"]
    assert len(day) == 24 and not day["tso_forecast"].isna().any()
