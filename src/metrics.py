"""Métricas puntuales y probabilísticas.

Puntuales y cobertura: Integrante A (etapa 1). Pinball, CRPS y Kupiec: Integrante C (etapa 3).
"""


def mae(y, y_hat):
    raise NotImplementedError("Etapa 1 — Integrante A")


def mase(y, y_hat, y_train, m=168):
    """MAE escalado por el MAE del seasonal naive de periodo ``m`` calculado en train."""
    raise NotImplementedError("Etapa 1 — Integrante A")


def coverage(y, lower, upper):
    """Proporción de coberturas: fracción de observaciones con lower <= y <= upper."""
    raise NotImplementedError("Etapa 1 — Integrante A")


def violations(y, lower, upper):
    """Devuelve tasas de violación total, superior (y > upper) e inferior (y < lower)."""
    raise NotImplementedError("Etapa 1 — Integrante A")


def interval_width(lower, upper):
    raise NotImplementedError("Etapa 1 — Integrante A")


def pinball_loss(y, q_pred, tau):
    raise NotImplementedError("Etapa 3 — Integrante C")


def crps_approx(y, quantile_preds):
    """CRPS aproximado promediando pinball loss sobre los cuantiles disponibles."""
    raise NotImplementedError("Etapa 3 — Integrante C")


def kupiec_test(n_violations, n_obs, alpha):
    """Test POF de Kupiec: ¿el número de violaciones es compatible con la tasa nominal?"""
    raise NotImplementedError("Etapa 3 — Integrante C")
