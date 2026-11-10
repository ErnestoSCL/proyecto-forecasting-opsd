"""Carga y contrato de datos. Responsable: Integrante A (etapa 1)."""

from pathlib import Path

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "germany_energy.csv"


def load_raw(path=DATA_PATH):
    """Lee el CSV y usa ``ds_utc`` como índice horario UTC (nunca CET/CEST)."""
    raise NotImplementedError("Etapa 1 — Integrante A")


def build_panel(df):
    """Devuelve formato long ``zone, ds, y, tso_forecast`` para las zonas de ``schema.ZONES``."""
    raise NotImplementedError("Etapa 1 — Integrante A")


def data_contract(df):
    """Reporta filas, rango temporal, nulos por columna, duplicados y gaps de la rejilla."""
    raise NotImplementedError("Etapa 1 — Integrante A")


def impute_causal(series, limit=24, fill_value=None):
    """Forward-fill causal con límite; el respaldo usa solo estadísticos de train del fold."""
    raise NotImplementedError("Etapa 1 — Integrante A")
