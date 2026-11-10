"""Feature engineering temporal sin fugas. Responsable: Integrante B (etapa 2).

Checklist anti-leakage:
1. Lags con ``shift()``; ninguno menor que el horizonte cuando el pronóstico es directo.
2. Ventanas móviles calculadas sobre el pasado (``shift`` antes de ``rolling``), nunca centradas.
3. Escaladores ajustados solo en train.
4. Solo covariables disponibles ex-ante (calendario, feriados, pronóstico ENTSO-E).
"""

LAGS = [24, 48, 168]
WINDOWS = [24, 168]


def add_lags(df, lags=LAGS):
    raise NotImplementedError("Etapa 2 — Integrante B")


def add_rolling(df, windows=WINDOWS):
    raise NotImplementedError("Etapa 2 — Integrante B")


def add_calendar(df):
    """Codificación cíclica (hora, día de semana, mes) y feriados alemanes."""
    raise NotImplementedError("Etapa 2 — Integrante B")


def build_features(df):
    raise NotImplementedError("Etapa 2 — Integrante B")
