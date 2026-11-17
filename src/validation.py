"""Backtesting walk-forward con embargo. Responsable: Adrián (A) (etapa 1).

Los folds se congelan al final de la etapa 1 y todos los modelos usan exactamente los mismos.
"""

from .schema import HORIZON

EMBARGO = 24  # horas


def walk_forward_folds(index, test_start, test_end, freq="MS", horizon=HORIZON, embargo=EMBARGO):
    """Genera folds con train expansivo, embargo y bloque de test de ``horizon`` horas.

    Devuelve una lista de dicts ``{fold, train_end, test_start, test_end}``.
    """
    raise NotImplementedError("Etapa 1 — Adrián (A)")


def inner_validation_split(train_index, val_days=28):
    """Separa los últimos ``val_days`` días del train para elegir hiperparámetros.

    El test del fold nunca se usa para elegir hiperparámetros.
    """
    raise NotImplementedError("Etapa 1 — Adrián (A)")


def save_folds(folds, path):
    """Guarda la definición de folds (``outputs/folds.csv``) para que todos usen los mismos."""
    raise NotImplementedError("Etapa 1 — Adrián (A)")


def load_folds(path):
    raise NotImplementedError("Etapa 1 — Adrián (A)")
