"""Intervalos por cuantiles empíricos de residuos. Responsable: Adrián (A) (etapa 1).

Se usa en dos etapas:
- Adrián: Seasonal Naive y benchmark ENTSO-E (residuos de train).
- Ernesto: LightGBM, LSTM y N-BEATS como intervalo conformal (residuos de un bloque
  de calibración al final del train).

Idea: si los errores pasados del modelo (``residuo = y - y_hat``) tuvieron cierta forma, la
banda futura es ``[y_hat + q_inf, y_hat + q_sup]`` con los cuantiles empíricos de esos errores.
No supone normalidad y permite bandas asimétricas.
"""

import numpy as np
import pandas as pd

from .schema import INTERVAL_LEVELS


def _level_name(level):
    """0.80 -> '80', 0.95 -> '95' (sufijo de las columnas del contrato)."""
    return str(int(round(level * 100)))


def residual_quantiles(residuals, levels=INTERVAL_LEVELS):
    """Cuantiles empíricos de ``y - y_hat`` para cada nivel (P10/P90 y P2.5/P97.5).

    Devuelve ``{nivel: (q_inferior, q_superior)}``. Para el nivel 0.80 son los cuantiles
    0.10 y 0.90; para 0.95, los cuantiles 0.025 y 0.975. Ignora NaN en los residuos.
    """
    r = np.asarray(residuals, dtype=float)
    r = r[~np.isnan(r)]
    if r.size == 0:
        raise ValueError("No hay residuos válidos para estimar el intervalo.")
    out = {}
    for level in levels:
        alpha = 1 - level
        q_low, q_high = np.quantile(r, [alpha / 2, 1 - alpha / 2])
        out[level] = (float(q_low), float(q_high))
    return out


def empirical_interval(y_hat, residuals, levels=INTERVAL_LEVELS):
    """Devuelve lower_80, upper_80, lower_95, upper_95 alrededor de ``y_hat``.

    * ``y_hat``: pronóstico puntual (array o Serie).
    * ``residuals``: errores ``y - y_hat`` del modelo en un bloque **anterior** al test
      (train o bloque de calibración). Nunca residuos del test.

    Devuelve un DataFrame con una columna por límite y el mismo índice que ``y_hat`` si era Serie.
    Los intervalos quedan anidados (el 80 % dentro del 95 %) porque los cuantiles son monótonos.
    """
    index = y_hat.index if isinstance(y_hat, pd.Series) else None
    y_hat = np.asarray(y_hat, dtype=float)
    q = residual_quantiles(residuals, levels)
    cols = {}
    for level in levels:
        name = _level_name(level)
        cols[f"lower_{name}"] = y_hat + q[level][0]
        cols[f"upper_{name}"] = y_hat + q[level][1]
    return pd.DataFrame(cols, index=index)
