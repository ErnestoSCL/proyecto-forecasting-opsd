"""Intervalos por cuantiles empíricos de residuos. Responsable: Adrián (A) (etapa 1).

Se usa en dos etapas:
- Adrián: Seasonal Naive y benchmark ENTSO-E (residuos de train).
- Ernesto: LightGBM, LSTM y N-BEATS como intervalo conformal (residuos de un bloque
  de calibración al final del train).
"""

from .schema import INTERVAL_LEVELS


def residual_quantiles(residuals, levels=INTERVAL_LEVELS):
    """Cuantiles empíricos de ``y - y_hat`` para cada nivel (P10/P90 y P2.5/P97.5)."""
    raise NotImplementedError("Etapa 1 — Adrián (A)")


def empirical_interval(y_hat, residuals, levels=INTERVAL_LEVELS):
    """Devuelve lower_80, upper_80, lower_95, upper_95 alrededor de ``y_hat``."""
    raise NotImplementedError("Etapa 1 — Adrián (A)")
