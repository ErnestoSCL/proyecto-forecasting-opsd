"""Pronóstico probabilístico y evaluación de intervalos. Responsable: Integrante C (etapa 3)."""

QUANTILES = [0.025, 0.10, 0.50, 0.90, 0.975]


def lgbm_quantile(train, test, quantiles=QUANTILES, params=None):
    """Un LightGBM por cuantil (objective="quantile"); corrige cruces de cuantiles."""
    raise NotImplementedError("Etapa 3 — Integrante C")


def evaluate_intervals(predictions):
    """Tabla por modelo y zona: cobertura, violaciones sup./inf., ancho, pinball, CRPS, Kupiec."""
    raise NotImplementedError("Etapa 3 — Integrante C")


def drift_report(predictions, split_date="2020-03-01"):
    """Compara error y cobertura antes y después del inicio del COVID."""
    raise NotImplementedError("Etapa 3 — Integrante C")
