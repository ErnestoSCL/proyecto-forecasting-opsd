"""Pruebas de LSTM y N-BEATS. Responsable: Ernesto (B)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from src.features import FeaturePipeline  # noqa: E402
from src.models_dl import (LSTMForecaster, NBeatsForecaster, build_windows, dl_fold,  # noqa: E402
                           scaled_table)
from src.schema import validate_predictions  # noqa: E402


def _toy_panel(days=30):
    ds = pd.date_range("2019-01-01", periods=24 * days, freq="h", tz="UTC")
    frames = []
    for i, zone in enumerate(["50hertz", "amprion"]):
        y = 1000.0 * (i + 1) + np.arange(len(ds))  # creciente: cada hora tiene un valor único
        frames.append(pd.DataFrame({"zone": zone, "ds": ds, "y": y, "tso_forecast": y + 5}))
    return pd.concat(frames, ignore_index=True)


def test_build_windows_shapes_and_causality():
    panel = _toy_panel()
    pipe = FeaturePipeline().fit(panel)
    table = scaled_table(panel, pipe)
    origins = pd.date_range("2019-01-10", periods=5, freq="D", tz="UTC")
    for gap in (0, 16):
        past, future, target, meta = build_windows(table, origins, gap=gap)
        assert past.shape == (10, 168, 1) and future.shape == (10, 24, 6) and target.shape == (10, 24)
        first = meta.iloc[0]
        scale = pipe.zone_scale_[first["zone"]]
        last_known = first["origin"] - pd.Timedelta(hours=gap + 1)
        expected = panel[(panel["zone"] == first["zone"]) & (panel["ds"] == last_known)]["y"].item()
        assert past[0, -1, 0] == pytest.approx(expected / scale)
        first_target = panel[(panel["zone"] == first["zone"]) & (panel["ds"] == first["origin"])]["y"].item()
        assert target[0, 0] == pytest.approx(first_target / scale)


def test_build_windows_without_tso_has_five_future_features():
    panel = _toy_panel()
    pipe = FeaturePipeline(use_tso=False).fit(panel)
    table = scaled_table(panel, pipe)
    _, future, _, _ = build_windows(table, pd.date_range("2019-01-10", periods=2, freq="D", tz="UTC"),
                                    use_tso=False)
    assert future.shape[2] == 5


def test_models_output_24_values():
    for model in (LSTMForecaster(6), NBeatsForecaster(6)):
        out = model(torch.zeros(4, 168, 1), torch.zeros(4, 24, 6))
        assert out.shape == (4, 24)


@pytest.mark.parametrize("arch,name", [("nbeats", "NBEATS"), ("lstm", "LSTM")])
def test_dl_fold_contract_small(arch, name):
    from src.data import build_panel
    from src.validation import load_folds

    panel = build_panel()
    panel = panel[panel["ds"] >= pd.Timestamp("2018-01-01", tz="UTC")]
    fold = next(f for f in load_folds() if f["fold"] == "2019-01")
    preds, times = dl_fold(panel, fold, arch=arch, model_name=name, epochs=2)
    validate_predictions(preds)
    assert len(preds) == 31 * 24 * 5
    assert not preds[["y_hat", "lower_95", "upper_95"]].isna().any().any()
    assert set(preds["model"]) == {name} and len(times) == 5


def test_dl_fold_times_add_up_to_the_fold_time():
    import time

    from src.data import build_panel
    from src.validation import load_folds

    panel = build_panel()
    panel = panel[panel["ds"] >= pd.Timestamp("2018-01-01", tz="UTC")]
    fold = next(f for f in load_folds() if f["fold"] == "2019-01")
    t0 = time.perf_counter()
    _, times = dl_fold(panel, fold, arch="lstm", model_name="LSTM", epochs=2)
    wall = time.perf_counter() - t0
    assert sum(t["seconds"] for t in times) <= wall
