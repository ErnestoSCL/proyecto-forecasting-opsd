"""Baselines y modelos estadísticos con intervalos. Responsable: Integrante A (etapa 1)."""


def seasonal_naive(train, horizon, season=168):
    """Seasonal naive con intervalos empíricos a partir de los residuos de train."""
    raise NotImplementedError("Etapa 1 — Integrante A")


def ets_forecast(train, horizon):
    raise NotImplementedError("Etapa 1 — Integrante A")


def arima_forecast(train, horizon, order):
    raise NotImplementedError("Etapa 1 — Integrante A")


def sarimax_forecast(train, horizon, order, seasonal_order, exog_train=None, exog_future=None):
    """SARIMAX; ``exog_future`` debe ser el pronóstico ENTSO-E (disponible ex-ante), no el observado."""
    raise NotImplementedError("Etapa 1 — Integrante A")
