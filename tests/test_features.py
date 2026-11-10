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
