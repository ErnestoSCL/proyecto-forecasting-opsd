"""Pruebas de contrato del proyecto. Se amplían en cada etapa (anti-leakage en la etapa 2)."""

import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.schema import PREDICTION_COLUMNS, TARGET_COLUMNS, TSO_FORECAST_COLUMNS, ZONES  # noqa: E402

DATA = ROOT / "data" / "germany_energy.csv"
EXPECTED_SHA256 = "b0aa46353d19a7c0d398f737b22ea4bf7a3041666ebfe208de3c7dc9782665ec"


def test_dataset_integrity():
    digest = hashlib.sha256(DATA.read_bytes()).hexdigest()
    assert digest == EXPECTED_SHA256


def test_schema_covers_all_zones():
    assert set(TARGET_COLUMNS) == set(ZONES)
    assert set(TSO_FORECAST_COLUMNS) == set(ZONES)


def test_schema_columns_exist_in_dataset():
    header = DATA.open(encoding="utf-8").readline().strip().split(",")
    for col in [*TARGET_COLUMNS.values(), *TSO_FORECAST_COLUMNS.values()]:
        assert col in header, col


def test_prediction_columns_include_intervals():
    for col in ["lower_80", "upper_80", "lower_95", "upper_95"]:
        assert col in PREDICTION_COLUMNS


def test_validate_predictions_rejects_unnested_intervals():
    pd = pytest.importorskip("pandas")
    from src.schema import validate_predictions

    row = {c: 0 for c in PREDICTION_COLUMNS}
    row.update(zone="DE", model="x", lower_95=10, lower_80=5, upper_80=20, upper_95=30)
    with pytest.raises(ValueError):
        validate_predictions(pd.DataFrame([row]))
