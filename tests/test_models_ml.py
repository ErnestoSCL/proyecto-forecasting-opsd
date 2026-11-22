"""Pruebas de LightGBM local y global. Responsable: Ernesto (B)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pd = pytest.importorskip("pandas")
pytest.importorskip("lightgbm")

from src.data import build_panel  # noqa: E402
from src.models_ml import lgbm_fold  # noqa: E402
from src.schema import ZONES, validate_predictions  # noqa: E402
from src.validation import load_folds  # noqa: E402


@pytest.fixture(scope="module")
def small_case():
    panel = build_panel()
    panel = panel[panel["ds"] >= pd.Timestamp("2018-01-01", tz="UTC")]
    fold = next(f for f in load_folds() if f["fold"] == "2019-01")
    return panel, fold


def test_lgbm_global_follows_contract_and_covers_full_test(small_case):
    panel, fold = small_case
    preds, times = lgbm_fold(panel, fold, mode="global", model_name="LGBM_global")
    validate_predictions(preds)
    assert len(preds) == 31 * 24 * 5
    assert not preds[["y_hat", "lower_95", "upper_95"]].isna().any().any()
    assert set(preds["model"]) == {"LGBM_global"}
    assert {t["zone"] for t in times} == set(ZONES)
    # el pronóstico vuelve a MW: del orden de la demanda de cada zona
    de = preds[preds["zone"] == "DE"]
    assert abs(de["y_hat"].mean() / de["y"].mean() - 1) < 0.1


def test_lgbm_local_trains_one_model_per_zone(small_case):
    panel, fold = small_case
    preds, times = lgbm_fold(panel, fold, mode="local", model_name="LGBM_local")
    validate_predictions(preds)
    assert len(preds) == 31 * 24 * 5
    assert len(times) == 5 and len({t["seconds"] for t in times}) > 1


def test_lgbm_fold_rejects_unknown_mode(small_case):
    panel, fold = small_case
    with pytest.raises(ValueError):
        lgbm_fold(panel, fold, mode="mixto")


def test_lgbm_global_times_add_up_to_the_fold_time(small_case):
    """En el modelo global, el tiempo del fold se reparte entre zonas: la suma no supera el tiempo real."""
    import time

    panel, fold = small_case
    t0 = time.perf_counter()
    _, times = lgbm_fold(panel, fold, mode="global", model_name="LGBM_global")
    wall = time.perf_counter() - t0
    assert sum(t["seconds"] for t in times) <= wall
