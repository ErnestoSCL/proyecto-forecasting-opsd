"""Gráficos estándar del proyecto. Responsable: Integrante A (etapa 1).

Regla del proyecto: todo pronóstico se grafica con su intervalo y con las violaciones marcadas.
"""


def plot_forecast_with_interval(df, zone, model, level=0.95, ax=None):
    """Serie real, pronóstico puntual, banda [lower, upper] sombreada y violaciones en rojo."""
    raise NotImplementedError("Etapa 1 — Integrante A")


def plot_coverage_by_model(summary, ax=None):
    """Cobertura empírica por modelo frente a la nominal."""
    raise NotImplementedError("Etapa 3 — Integrante C")
