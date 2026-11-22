"""Gráficos estándar del proyecto. Responsable: Adrián (A) (etapa 1).

Regla del proyecto: todo pronóstico se grafica con su intervalo y con las violaciones marcadas.
"""

import matplotlib.pyplot as plt
import pandas as pd

from .metrics import coverage, violations

LOCAL_TZ = "Europe/Berlin"
COLORS = {"real": "#1f1f1f", "forecast": "#1f77b4", "band": "#1f77b4", "violation": "#d62728"}


def plot_forecast_with_interval(df, zone, model, level=0.95, ax=None, start=None, end=None,
                                show_inner=True):
    """Serie real, pronóstico puntual, banda [lower, upper] sombreada y violaciones en rojo.

    * ``df``: predicciones con el formato de ``schema.PREDICTION_COLUMNS``.
    * ``zone`` / ``model``: qué serie y qué modelo graficar.
    * ``level``: 0.80 o 0.95. Las violaciones y el título se calculan a ese nivel.
    * ``start`` / ``end``: recorte opcional (p. ej. una semana) para que la serie se lea.
    * ``show_inner``: si ``level=0.95``, dibuja también la banda del 80 % por dentro.

    El eje X va en hora de Berlín (la que entiende el operador); los datos siguen en UTC.
    Devuelve el ``Axes`` de matplotlib.
    """
    lv = str(int(round(level * 100)))
    g = df[(df["zone"] == zone) & (df["model"] == model)].sort_values("ds")
    if start is not None:
        g = g[g["ds"] >= pd.Timestamp(start, tz="UTC")]
    if end is not None:
        g = g[g["ds"] <= pd.Timestamp(end, tz="UTC")]
    if g.empty:
        raise ValueError(f"No hay predicciones para zone={zone!r}, model={model!r} en ese rango.")

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4))
    x = g["ds"].dt.tz_convert(LOCAL_TZ)
    lower, upper = g[f"lower_{lv}"], g[f"upper_{lv}"]

    ax.fill_between(x, lower, upper, color=COLORS["band"], alpha=0.15, lw=0,
                    label=f"Intervalo {lv} %")
    if show_inner and lv == "95":
        ax.fill_between(x, g["lower_80"], g["upper_80"], color=COLORS["band"], alpha=0.25, lw=0,
                        label="Intervalo 80 %")
    ax.plot(x, g["y"], color=COLORS["real"], lw=1.2, label="Demanda real")
    ax.plot(x, g["y_hat"], color=COLORS["forecast"], lw=1.2, label=f"Pronóstico {model}")

    above, below = g["y"] > upper, g["y"] < lower
    ax.scatter(x[above], g.loc[above, "y"], color=COLORS["violation"], marker="^", s=22, zorder=3,
               label=f"Violación superior ({int(above.sum())})")
    ax.scatter(x[below], g.loc[below, "y"], color=COLORS["violation"], marker="v", s=22, zorder=3,
               label=f"Violación inferior ({int(below.sum())})")

    cov = coverage(g["y"], lower, upper)
    v = violations(g["y"], lower, upper)
    ax.set_title(
        f"{model} · {zone} · cobertura {lv} %: {cov:.1%} "
        f"(nominal {level:.0%}) · violaciones sup. {v['upper']:.1%} / inf. {v['lower']:.1%}",
        fontsize=10,
    )
    ax.set_ylabel("Demanda (MW)")
    ax.set_xlabel("Hora local (Berlín)")
    ax.legend(loc="upper left", fontsize=8, ncol=3, frameon=False)
    ax.grid(alpha=0.3)
    return ax


def plot_coverage_by_model(summary, ax=None, levels=(0.80, 0.95)):
    """Cobertura empírica por modelo frente a la nominal (80 % y 95 %).

    * ``summary``: DataFrame devuelto por ``metrics.summarize`` o ``probabilistic.evaluate_intervals``
      (o DataFrame de predicciones crudas que contenga ``y, lower_80, upper_80, lower_95, upper_95``).
    * Muestra barras agrupadas por modelo con la cobertura empírica media al 80 % y 95 %,
      líneas horizontales punteadas en los niveles nominales 0.80 y 0.95 y la banda de
      tolerancia operativa [0.75, 0.85] al 80 %.
    * Devuelve el ``Axes`` de matplotlib.
    """
    import numpy as np

    df = summary.copy()
    if "coverage_80" not in df.columns or "coverage_95" not in df.columns:
        rows = []
        for model, g in df.groupby("model", sort=True):
            rows.append(
                {
                    "model": model,
                    "coverage_80": coverage(g["y"], g["lower_80"], g["upper_80"]),
                    "coverage_95": coverage(g["y"], g["lower_95"], g["upper_95"]),
                }
            )
        agg = pd.DataFrame(rows)
    else:
        agg = (
            df.groupby("model", as_index=False)[["coverage_80", "coverage_95"]]
            .mean()
        )

    agg["gap_95"] = (agg["coverage_95"] - 0.95).abs()
    agg = agg.sort_values(["gap_95", "model"]).reset_index(drop=True)

    if ax is None:
        _, ax = plt.subplots(figsize=(11, 4.8))

    x = np.arange(len(agg))
    width = 0.36

    bars80 = ax.bar(
        x - width / 2,
        agg["coverage_80"],
        width,
        color="#4c78a8",
        alpha=0.88,
        label="Cobertura empírica 80 %",
    )
    bars95 = ax.bar(
        x + width / 2,
        agg["coverage_95"],
        width,
        color="#f58518",
        alpha=0.88,
        label="Cobertura empírica 95 %",
    )

    if 0.80 in levels:
        ax.axhline(0.80, color="#2b5c8f", linestyle="--", lw=1.3, label="Nominal 80 % (0.80)")
        ax.axhspan(0.75, 0.85, color="#4c78a8", alpha=0.08, label="Banda operativa 80 % [0.75–0.85]")
    if 0.95 in levels:
        ax.axhline(0.95, color="#c05c00", linestyle="--", lw=1.3, label="Nominal 95 % (0.95)")

    for bar in bars80:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.008,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#1f3b5c",
        )
    for bar in bars95:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.008,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#7a3a00",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(agg["model"], rotation=25, ha="right", fontsize=9)
    ax.set_ylim(0.55, 1.04)
    ax.set_ylabel("Proporción de cobertura")
    ax.set_title("Cobertura empírica frente a cobertura nominal (80 % y 95 %) por modelo", fontsize=11)
    ax.legend(loc="lower right", fontsize=8, ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.3)
    return ax
