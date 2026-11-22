"""Métricas puntuales y probabilísticas.

Puntuales y cobertura: Adrián (A) (etapa 1). Pinball, CRPS y Kupiec: Diego (C) (etapa 3).
"""

import numpy as np


def _as_float_array(x):
    return np.asarray(x, dtype=float)


def mae(y, y_hat):
    """Error absoluto medio, en las unidades de la serie (MW).

    Si hay NaN en ``y`` o ``y_hat`` el resultado es NaN: un hueco no se ignora en silencio.
    """
    y, y_hat = _as_float_array(y), _as_float_array(y_hat)
    if y.shape != y_hat.shape:
        raise ValueError(f"y e y_hat deben tener el mismo largo: {y.shape} vs {y_hat.shape}")
    return float(np.mean(np.abs(y - y_hat)))


def seasonal_naive_scale(y_train, m=168):
    """MAE del seasonal naive de periodo ``m`` dentro del train: ``mean(|y_t - y_{t-m}|)``.

    Es el denominador del MASE. ``y_train`` debe estar ordenada y en rejilla horaria completa,
    para que ``m`` posiciones atrás sean exactamente ``m`` horas atrás.
    """
    y_train = _as_float_array(y_train)
    if len(y_train) <= m:
        raise ValueError(f"El train necesita más de {m} observaciones para escalar el MASE.")
    return float(np.mean(np.abs(y_train[m:] - y_train[:-m])))


def mase(y, y_hat, y_train, m=168):
    """MAE escalado por el MAE del seasonal naive de periodo ``m`` calculado en train.

    Menor que 1: el modelo supera al seasonal naive; mayor que 1: no lo supera.
    """
    return mae(y, y_hat) / seasonal_naive_scale(y_train, m)


def _interval_arrays(y, lower, upper):
    """Valida y convierte; rechaza intervalos invertidos (lower > upper) y NaN."""
    y, lower, upper = _as_float_array(y), _as_float_array(lower), _as_float_array(upper)
    if not (y.shape == lower.shape == upper.shape):
        raise ValueError("y, lower y upper deben tener el mismo largo.")
    if np.isnan(y).any() or np.isnan(lower).any() or np.isnan(upper).any():
        raise ValueError("Hay NaN en y o en el intervalo; la cobertura no sería confiable.")
    if (lower > upper).any():
        raise ValueError("Hay intervalos invertidos (lower > upper).")
    return y, lower, upper


def coverage(y, lower, upper):
    """Proporción de coberturas: fracción de observaciones con lower <= y <= upper.

    Un intervalo al 95 % bien calibrado debe dar una cobertura cercana a 0.95.
    """
    y, lower, upper = _interval_arrays(y, lower, upper)
    return float(np.mean((y >= lower) & (y <= upper)))


def violations(y, lower, upper):
    """Devuelve tasas de violación total, superior (y > upper) e inferior (y < lower).

    Resultado: ``{"total": ..., "upper": ..., "lower": ...}`` como proporciones (0 a 1).
    Siempre se cumple ``total = upper + lower = 1 - coverage``.

    * Violación superior: la demanda real supera lo previsto -> riesgo de déficit, reserva cara.
    * Violación inferior: la demanda real queda por debajo -> generación pagada y no usada.
    """
    y, lower, upper = _interval_arrays(y, lower, upper)
    above = float(np.mean(y > upper))
    below = float(np.mean(y < lower))
    return {"total": above + below, "upper": above, "lower": below}


def interval_width(lower, upper):
    """Ancho medio del intervalo (``upper - lower``), en las unidades de la serie (MW).

    A igual cobertura, un intervalo más angosto es más útil para decidir.
    """
    lower, upper = _as_float_array(lower), _as_float_array(upper)
    if lower.shape != upper.shape:
        raise ValueError("lower y upper deben tener el mismo largo.")
    if (lower > upper).any():
        raise ValueError("Hay intervalos invertidos (lower > upper).")
    return float(np.mean(upper - lower))


def train_scale_table(panel, folds, m=168):
    """Denominador del MASE por zona y fold: ``seasonal_naive_scale`` sobre el train del fold.

    Devuelve un DataFrame ``zone, fold, scale``. Es el ``train_scale`` que recibe ``summarize``.
    """
    import pandas as pd

    rows = []
    for fold in folds:
        in_train = (panel["ds"] >= fold["train_start"]) & (panel["ds"] <= fold["train_end"])
        for zone, g in panel[in_train].groupby("zone", sort=False):
            rows.append({"zone": zone, "fold": fold["fold"],
                         "scale": seasonal_naive_scale(g.sort_values("ds")["y"], m)})
    return pd.DataFrame(rows)


def _interval_summary(g):
    """Métricas de una tabla de predicciones ya filtrada (un modelo, una zona, un segmento)."""
    row = {"n": len(g), "mae": mae(g["y"], g["y_hat"])}
    if "scale" in g:
        row["mase"] = float(np.mean(np.abs(g["y"] - g["y_hat"]) / g["scale"]))
    for lv in ("80", "95"):
        lo, up = g[f"lower_{lv}"], g[f"upper_{lv}"]
        v = violations(g["y"], lo, up)
        row[f"coverage_{lv}"] = coverage(g["y"], lo, up)
        row[f"viol_upper_{lv}"] = v["upper"]
        row[f"viol_lower_{lv}"] = v["lower"]
        row[f"width_{lv}"] = interval_width(lo, up)
    return row


def summarize(predictions, train_scale, by=("model", "zone")):
    """Tabla por modelo y zona: MAE, MASE, cobertura 80/95 %, violaciones y ancho medio.

    ``train_scale`` es el MAE del Seasonal Naive 168 en train por zona y fold (denominador
    del MASE). Todos usan esta función para que las tablas sean comparables.

    * ``train_scale``: DataFrame ``zone, fold, scale`` (ver ``train_scale_table``).
    * ``by``: columnas de agrupación; por defecto ``("model", "zone")``.

    El MASE se calcula hora a hora con la escala de su propio fold y luego se promedia, de modo
    que cada fold usa solo su train. Columnas: ``n, mae, mase, coverage_80, coverage_95,
    viol_upper_80, viol_lower_80, viol_upper_95, viol_lower_95, width_80, width_95``.
    """
    import pandas as pd

    by = list(by)
    df = predictions.merge(train_scale, on=["zone", "fold"], how="left", validate="many_to_one")
    if df["scale"].isna().any():
        missing = df.loc[df["scale"].isna(), ["zone", "fold"]].drop_duplicates()
        raise ValueError(f"Falta la escala del MASE para:\n{missing.to_string(index=False)}")
    rows = [{**dict(zip(by, key if isinstance(key, tuple) else (key,))), **_interval_summary(g)}
            for key, g in df.groupby(by, sort=True)]
    return pd.DataFrame(rows)


# Definiciones de los casos (decisión D3, docs/decisiones_adrian.md)
PEAK_HOURS_LOCAL = range(8, 20)  # punta: 08:00 a 19:59 hora de Berlín
LOCAL_TZ = "Europe/Berlin"


def add_case_columns(predictions):
    """Agrega las columnas de segmentación usadas por ``best_by_case``.

    * ``tipo_hora``: ``punta`` (08:00–19:59 hora local) o ``valle``.
    * ``tipo_dia``: ``feriado`` (feriado nacional alemán), ``fin_de_semana`` o ``laborable``.
    * ``periodo``: ``2019`` o ``COVID 2020`` según el año de la hora pronosticada.
    """
    import holidays

    df = predictions.copy()
    local = df["ds"].dt.tz_convert(LOCAL_TZ)
    df["tipo_hora"] = np.where(local.dt.hour.isin(PEAK_HOURS_LOCAL), "punta", "valle")
    years = range(local.dt.year.min(), local.dt.year.max() + 1)
    de_holidays = holidays.Germany(years=years)
    is_holiday = local.dt.date.map(lambda d: d in de_holidays)
    is_weekend = local.dt.dayofweek >= 5
    df["tipo_dia"] = np.select([is_holiday, is_weekend], ["feriado", "fin_de_semana"], "laborable")
    df["periodo"] = np.where(df["ds"].dt.year == 2020, "COVID 2020", "2019")
    return df


def best_by_case(predictions, train_times=None):
    """Mejor modelo por caso: zona, tipo de hora (punta/valle), tipo de día
    (laborable/fin de semana/feriado) y periodo (2019 / COVID 2020).

    Devuelve una tabla ``caso, segmento, mejor_modelo_mae, mejor_modelo_cobertura``
    que alimenta la sección 6 del informe final. ``train_times`` (de
    ``outputs/train_times.csv``) permite agregar el caso de recursos disponibles.

    Además de los nombres incluye ``mae`` (del mejor por MAE) y ``cobertura_95`` (del mejor por
    cobertura). El mejor por cobertura es el que más se acerca a 0.95 al nivel 95 %.
    Las definiciones de punta, feriado y periodo están en ``add_case_columns`` (decisión D3).
    """
    import pandas as pd

    df = add_case_columns(predictions)
    rows = []
    for caso, col in [("zona", "zone"), ("tipo_hora", "tipo_hora"),
                      ("tipo_dia", "tipo_dia"), ("periodo", "periodo")]:
        for segmento, g in df.groupby(col, sort=True):
            stats = pd.DataFrame(
                {model: _interval_summary(gm) for model, gm in g.groupby("model")}
            ).T.astype(float)
            gap = (stats["coverage_95"] - 0.95).abs()
            best_mae, best_cov = stats["mae"].idxmin(), gap.idxmin()
            rows.append({"caso": caso, "segmento": segmento,
                         "mejor_modelo_mae": best_mae, "mae": stats.loc[best_mae, "mae"],
                         "mejor_modelo_cobertura": best_cov,
                         "cobertura_95": stats.loc[best_cov, "coverage_95"]})

    if train_times is not None:
        seconds = train_times.groupby("model")["seconds"].sum()
        overall = pd.DataFrame(
            {model: _interval_summary(gm) for model, gm in df.groupby("model")}
        ).T.astype(float)
        overall = overall.join(seconds.rename("seconds"), how="inner")
        cheap = overall[overall["seconds"] <= overall["seconds"].median()]
        for segmento, pool in [("bajo costo", cheap), ("sin restricción", overall)]:
            gap = (pool["coverage_95"] - 0.95).abs()
            best_mae, best_cov = pool["mae"].idxmin(), gap.idxmin()
            rows.append({"caso": "recursos", "segmento": segmento,
                         "mejor_modelo_mae": best_mae, "mae": pool.loc[best_mae, "mae"],
                         "mejor_modelo_cobertura": best_cov,
                         "cobertura_95": pool.loc[best_cov, "coverage_95"]})
    return pd.DataFrame(rows)


def pinball_loss(y, q_pred, tau):
    raise NotImplementedError("Etapa 3 — Diego (C)")


def crps_approx(y, quantile_preds):
    """CRPS aproximado promediando pinball loss sobre los cuantiles disponibles."""
    raise NotImplementedError("Etapa 3 — Diego (C)")


def kupiec_test(n_violations, n_obs, alpha):
    """Test POF de Kupiec: ¿el número de violaciones es compatible con la tasa nominal?"""
    raise NotImplementedError("Etapa 3 — Diego (C)")
