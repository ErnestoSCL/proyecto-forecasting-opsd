"""LightGBM local y global. Responsable: Integrante B (etapa 2)."""


def lgbm_local(train, test, params=None):
    """Un modelo por zona."""
    raise NotImplementedError("Etapa 2 — Integrante B")


def lgbm_global(train, test, params=None):
    """Un único modelo entrenado sobre las 4 zonas (cross-learning, escalado por serie)."""
    raise NotImplementedError("Etapa 2 — Integrante B")
