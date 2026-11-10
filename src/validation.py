"""Backtesting walk-forward con embargo. Responsable: Integrante A (etapa 1).

Los folds se congelan al final de la etapa 1 y todos los modelos usan exactamente los mismos.
"""

from .schema import HORIZON

EMBARGO = 24  # horas


def walk_forward_folds(index, test_start, test_end, freq="MS", horizon=HORIZON, embargo=EMBARGO):
    """Genera folds con train expansivo, embargo y bloque de test de ``horizon`` horas.

    Devuelve una lista de dicts ``{fold, train_end, test_start, test_end}``.
    """
    raise NotImplementedError("Etapa 1 — Integrante A")
