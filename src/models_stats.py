"""Baselines y modelos estadísticos con intervalos. Responsable: Adrián (A) (etapa 1)."""

from pathlib import Path

import numpy as np
import pandas as pd

from .intervals import empirical_interval
from .schema import PREDICTION_COLUMNS

TRAIN_TIMES_PATH = Path(__file__).resolve().parents[1] / "outputs" / "train_times.csv"
TRAIN_TIMES_COLUMNS = ["model", "zone", "fold", "seconds"]


# --------------------------------------------------------------------------- auxiliares comunes
def recent_residuals(residuals, end, days=None):
    """Residuos (Serie indexada por ``ds``) hasta ``end`` inclusive, opcionalmente solo los últimos ``days`` días.

    ``days=None`` usa toda la historia disponible. Los NaN se descartan (no son errores observados).
    """
    r = residuals.loc[:end].dropna()
    if days is not None:
        r = r.loc[end - pd.Timedelta(days=days) + pd.Timedelta(hours=1):]
    return r


def make_predictions(test, y_hat, band, zone, fold, model):
    """Arma un DataFrame con las columnas del contrato (``schema.PREDICTION_COLUMNS``).

    * ``test``: filas del panel en el test (columnas ``ds`` e ``y``), en orden temporal.
    * ``y_hat``: pronóstico puntual alineado con ``test``.
    * ``band``: DataFrame con ``lower_80, upper_80, lower_95, upper_95`` alineado con ``test``.
    """
    out = pd.DataFrame({
        "zone": zone,
        "ds": test["ds"].to_numpy(),
        "fold": fold,
        "model": model,
        "y": test["y"].to_numpy(dtype=float),
        "y_hat": np.asarray(y_hat, dtype=float),
    })
    for col in ["lower_80", "upper_80", "lower_95", "upper_95"]:
        out[col] = np.asarray(band[col], dtype=float)
    out["ds"] = pd.to_datetime(out["ds"], utc=True)
    return out[PREDICTION_COLUMNS]


def save_train_times(times, path=TRAIN_TIMES_PATH):
    """Guarda tiempos de entrenamiento en ``outputs/train_times.csv`` (``model, zone, fold, seconds``).

    Reemplaza las filas de los modelos presentes en ``times`` y conserva las de otros modelos,
    para que cada modelo pueda registrarse por separado sin borrar a los demás.
    """
    path = Path(path)
    times = pd.DataFrame(times)[TRAIN_TIMES_COLUMNS]
    if path.exists():
        old = pd.read_csv(path, dtype={"fold": str})
        old = old[~old["model"].isin(times["model"].unique())]
        times = pd.concat([old, times], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    times.sort_values(["model", "zone", "fold"]).to_csv(path, index=False)
    return path


def run_or_load(model_name, compute, recalculate=False, out_dir=None, times_path=TRAIN_TIMES_PATH):
    """Corre un modelo y guarda sus resultados, o lee los ya guardados.

    * ``compute``: función sin argumentos que devuelve ``(predicciones, tiempos)``; ``tiempos`` es una
      lista de dicts ``model, zone, fold, seconds``.
    * ``recalculate=False``: lee ``outputs/predictions/<model_name>.csv`` (segundos).
      ``recalculate=True``: llama a ``compute``, guarda predicciones y tiempos, y los devuelve.

    Permite ejecutar un notebook completo sin reentrenar todo (la regla del relevo pide que el
    siguiente integrante lo corra antes de empezar) y recalcular cuando haga falta.
    """
    from .schema import load_predictions, save_predictions

    if recalculate:
        preds, times = compute()
        save_predictions(preds, model_name, out_dir=out_dir)
        save_train_times(times, times_path)
        return preds
    return load_predictions([model_name], out_dir=out_dir)


# --------------------------------------------------------------------------- benchmark ENTSO-E
def entsoe_benchmark(zone_panel, fold, residual_days=None):
    """Pronóstico oficial del operador como un modelo más (``model = "ENTSOE"``).

    * Puntual: la columna ``tso_forecast`` del test (se publica el día anterior: es ex-ante).
    * Intervalo: cuantiles empíricos del error ``y - tso_forecast`` en el train del fold,
      usando toda la historia (``residual_days=None``) o solo los últimos ``residual_days`` días.

    ``zone_panel``: panel de una sola zona con ``ds, y, tso_forecast``.
    """
    zone = zone_panel["zone"].iloc[0]
    s = zone_panel.set_index("ds")
    resid = recent_residuals(s["y"] - s["tso_forecast"], fold["train_end"], residual_days)
    test = zone_panel[(zone_panel["ds"] >= fold["test_start"]) & (zone_panel["ds"] <= fold["test_end"])]
    if test["tso_forecast"].isna().any():
        raise ValueError(f"Hay pronósticos del operador faltantes en el test de {zone} {fold['fold']}.")
    band = empirical_interval(test["tso_forecast"].to_numpy(), resid.to_numpy())
    return make_predictions(test, test["tso_forecast"], band, zone, fold["fold"], "ENTSOE")


def seasonal_naive(train, horizon, season=168):
    """Seasonal naive con intervalos empíricos a partir de los residuos de train.

    * ``train``: Serie horaria (índice ``ds`` en rejilla completa) con los valores observados.
    * ``horizon``: horas a pronosticar a partir de la hora siguiente al final de ``train``
      (debe ser ``<= season``: solo se copian valores ya observados).

    Pronóstico: ``y_hat(t) = y(t - season)``. Banda: cuantiles empíricos de los errores
    ``y_t - y_{t-season}`` dentro de ``train`` (decisión D4: toda la historia).
    Devuelve un DataFrame con ``y_hat, lower_80, upper_80, lower_95, upper_95`` indexado por fecha.
    """
    if horizon > season:
        raise ValueError("horizon no puede superar a season: se copiarían valores aún no observados.")
    train = train.sort_index()
    step = pd.Timedelta(hours=1)
    future = pd.date_range(train.index.max() + step, periods=horizon, freq="h", name="ds")
    y_hat = train.reindex(future - pd.Timedelta(hours=season)).to_numpy()
    resid = (train - train.shift(season)).dropna()
    band = empirical_interval(y_hat, resid.to_numpy())
    band.index = future
    band.insert(0, "y_hat", y_hat)
    return band


def seasonal_naive_fold(zone_panel, fold, season=168, residual_days=None):
    """Seasonal naive day-ahead sobre todo el test de un fold (``model = SNaive<season>``).

    Cada día a las 00:00 UTC se pronostican las 24 h siguientes copiando el valor de ``season``
    horas antes, que ya fue observado (decisión D2). La banda usa los errores del mismo naive en
    el train del fold (``<= train_end``), nunca en el test.
    """
    zone = zone_panel["zone"].iloc[0]
    s = zone_panel.set_index("ds")["y"].sort_index()
    resid = recent_residuals(s - s.shift(season), fold["train_end"], residual_days)
    test = zone_panel[(zone_panel["ds"] >= fold["test_start"]) & (zone_panel["ds"] <= fold["test_end"])]
    y_hat = s.reindex(test["ds"] - pd.Timedelta(hours=season)).to_numpy()
    if np.isnan(y_hat).any():
        raise ValueError(f"Faltan valores para copiar en {zone} {fold['fold']}.")
    band = empirical_interval(y_hat, resid.to_numpy())
    return make_predictions(test, y_hat, band, zone, fold["fold"], f"SNaive{season}")


ETS_SPEC = dict(error="add", trend=None, seasonal="add", seasonal_periods=24)  # ETS(A,N,A) con m = 24
Z_80, Z_95 = 1.2815515655446004, 1.959963984540054  # cuantiles normales 0.90 y 0.975


def _ets_model(y):
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    return ETSModel(y.asfreq("h"), **ETS_SPEC)


def ets_forecast(train, horizon):
    """ETS(A,N,A) con estacionalidad 24 e intervalos nativos de statsmodels.

    Ajusta sobre ``train`` (Serie horaria) y pronostica las ``horizon`` horas siguientes.
    Devuelve ``y_hat, lower_80, upper_80, lower_95, upper_95`` indexado por fecha.
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _ets_model(train).fit(disp=False)
    pred = res.get_prediction(start=len(train), end=len(train) + horizon - 1)
    s80, s95 = pred.summary_frame(alpha=0.20), pred.summary_frame(alpha=0.05)
    return pd.DataFrame({"y_hat": s95["mean"], "lower_80": s80["pi_lower"], "upper_80": s80["pi_upper"],
                         "lower_95": s95["pi_lower"], "upper_95": s95["pi_upper"]})


def ets_day_ahead(states, origins, alpha, sigma2, horizon=24):
    """Pronósticos day-ahead de un ETS(A,N,A) con m = 24 a partir de sus estados filtrados.

    Para cada origen ``o`` usa el estado en ``o - 1h`` (calculado solo con datos anteriores a ``o``):
    ``y_hat(o + h - 1) = nivel(o - 1h) + estacional(o + h - 1 - 24)`` y varianza
    ``sigma2 * (1 + (h - 1) * alpha**2)`` para ``h <= 24`` (Hyndman & Athanasopoulos, FPP3 §8.7).
    """
    rows = []
    h = np.arange(1, horizon + 1)
    sd = np.sqrt(sigma2 * (1 + (h - 1) * alpha**2))
    for o in origins:
        targets = pd.date_range(o, periods=horizon, freq="h")
        mean = states.loc[o - pd.Timedelta(hours=1), "level"] + \
            states["seasonal"].reindex(targets - pd.Timedelta(hours=24)).to_numpy()
        rows.append(pd.DataFrame({"ds": targets, "y_hat": mean,
                                  "lower_80": mean - Z_80 * sd, "upper_80": mean + Z_80 * sd,
                                  "lower_95": mean - Z_95 * sd, "upper_95": mean + Z_95 * sd}))
    return pd.concat(rows, ignore_index=True)


def ets_fold(zone_panel, fold, window_days=None):
    """ETS(A,N,A) day-ahead sobre el test de un fold (``model = "ETS"``), según la decisión D2.

    1. Estima los parámetros (y la varianza del error) una vez, con los últimos ``window_days``
       días del train (``None`` = todo el train).
    2. Filtra la serie con esos parámetros fijos desde el inicio de la ventana hasta el fin del
       test. El filtro es causal: el estado en ``t`` solo depende de datos ``<= t``.
    3. Cada día a las 00:00 pronostica las 24 h siguientes con el estado de la hora anterior.

    Devuelve ``(predicciones, segundos de ajuste)``.
    """
    import time
    import warnings

    from .validation import forecast_origins

    zone = zone_panel["zone"].iloc[0]
    s = zone_panel.set_index("ds")["y"].sort_index()
    train = s.loc[:fold["train_end"]]
    if window_days is not None:
        train = train.iloc[-24 * window_days:]
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = _ets_model(train).fit(disp=False)
    seconds = time.perf_counter() - t0
    full = s.loc[train.index[0]:fold["test_end"]]
    states = _ets_model(full).smooth(res.params).states
    alpha = dict(zip(res.param_names, np.asarray(res.params)))["smoothing_level"]
    fc = ets_day_ahead(states, forecast_origins(fold), alpha, res.mse)
    test = zone_panel[(zone_panel["ds"] >= fold["test_start"]) & (zone_panel["ds"] <= fold["test_end"])]
    fc = fc.set_index("ds").reindex(test["ds"])
    return make_predictions(test, fc["y_hat"], fc, zone, fold["fold"], "ETS"), seconds


def _fit_sarimax(y, order, seasonal_order=(0, 0, 0, 0), exog=None):
    """Ajusta un SARIMAX sobre la serie centrada (restando su media) para estabilizar el optimizador.

    Devuelve ``(resultado, media)``. Centrar evita que la constante (decenas de miles de MW) y la
    varianza (millones) traben la optimización; los pronósticos se des-centran sumando la media.
    """
    import warnings

    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    mu = float(y.mean())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        # Inicialización aproximadamente difusa: la estacionaria (ecuación de Lyapunov) es inestable
        # con rezagos lejanos y raíces cercanas al círculo unitario y puede dar varianzas negativas.
        model = SARIMAX(y.asfreq("h") - mu, order=order, seasonal_order=seasonal_order, exog=exog,
                        trend="n", initialization="approximate_diffuse")
        res = model.fit(disp=False, maxiter=200)
    return res, mu


def arima_forecast(train, horizon, order):
    """ARIMA con intervalos nativos de statsmodels. ``order`` admite rezagos sueltos, p. ej. ``([1, 2, 24], 0, 0)``.

    Ajusta sobre ``train`` y pronostica las ``horizon`` horas siguientes. Devuelve
    ``y_hat, lower_80, upper_80, lower_95, upper_95`` indexado por fecha.
    """
    res, mu = _fit_sarimax(train, order)
    fc = res.get_forecast(horizon)
    ci80, ci95 = fc.conf_int(alpha=0.20) + mu, fc.conf_int(alpha=0.05) + mu
    return pd.DataFrame({"y_hat": fc.predicted_mean + mu,
                         "lower_80": ci80.iloc[:, 0], "upper_80": ci80.iloc[:, 1],
                         "lower_95": ci95.iloc[:, 0], "upper_95": ci95.iloc[:, 1]})


def state_space_day_ahead(res_full, origins, mu, horizon=24, exog_full=None, gap=0):
    """Pronósticos day-ahead desde un modelo de espacio de estados filtrado con parámetros fijos.

    Para cada origen ``o``, una predicción *dinámica* desde ``o`` solo usa datos anteriores a ``o``:
    es idéntica a ``res.apply(datos hasta o - 1h).get_forecast(horizon)`` (lo verifica un test).

    ``gap`` (escenario justo): la predicción dinámica empieza en ``o - gap`` (solo usa datos hasta
    ``o - gap - 1h``) y se devuelven únicamente las ``horizon`` horas desde ``o``.
    """
    rows = []
    for o in origins:
        end = o + pd.Timedelta(hours=horizon - 1)
        pred = res_full.get_prediction(start=o - pd.Timedelta(hours=gap), end=end, dynamic=True)
        ci80, ci95 = pred.conf_int(alpha=0.20).iloc[gap:], pred.conf_int(alpha=0.05).iloc[gap:]
        rows.append(pd.DataFrame({
            "ds": pd.date_range(o, periods=horizon, freq="h"),
            "y_hat": pred.predicted_mean.iloc[gap:].to_numpy() + mu,
            "lower_80": ci80.iloc[:, 0].to_numpy() + mu, "upper_80": ci80.iloc[:, 1].to_numpy() + mu,
            "lower_95": ci95.iloc[:, 0].to_numpy() + mu, "upper_95": ci95.iloc[:, 1].to_numpy() + mu,
        }))
    return pd.concat(rows, ignore_index=True)


def sarimax_fold(zone_panel, fold, order, seasonal_order=(0, 0, 0, 0), window_days=365,
                 model_name="ARIMA", exog_col=None, return_results=False, gap=0):
    """ARIMA / SARIMA / SARIMAX day-ahead sobre el test de un fold, según la decisión D2.

    1. Ajusta una vez con los últimos ``window_days`` días del train (serie centrada).
    2. Aplica los parámetros fijos a la serie desde el inicio de la ventana hasta el fin del test
       (filtro de Kalman causal).
    3. Cada día a las 00:00 pronostica las 24 h siguientes con una predicción dinámica.

    ``exog_col``: columna del panel usada como exógena (p. ej. ``"tso_forecast"``, disponible ex-ante).
    ``gap``: 0 en el escenario principal; ``validation.FAIR_GAP`` (16) en el escenario justo.
    Devuelve ``(predicciones, info)`` con ``seconds``, ``aic`` y ``converged``; con
    ``return_results=True`` agrega el resultado de statsmodels ajustado (para diagnosticar residuos).
    """
    import time

    from .validation import forecast_origins

    from .data import impute_causal

    zone = zone_panel["zone"].iloc[0]
    df = zone_panel.set_index("ds").sort_index()
    if exog_col is not None:
        # Decisión D1: misma hora de la semana anterior, luego ffill 24 h y mediana del train.
        # Todo es causal: solo usa valores anteriores a cada hueco y la mediana del train del fold.
        median_train = df.loc[:fold["train_end"], exog_col].median()
        df[exog_col] = impute_causal(df[exog_col], limit=24, fill_value=median_train, seasonal_lag=168)
    train = df.loc[:fold["train_end"]]
    if window_days is not None:
        train = train.iloc[-24 * window_days:]
    exog_train, mx = None, 0.0
    if exog_col is not None:
        mx = float(train[exog_col].mean())   # se centra como la demanda (sin constante en el modelo)
        exog_train = (train[[exog_col]] - mx).asfreq("h")
    t0 = time.perf_counter()
    res, mu = _fit_sarimax(train["y"], order, seasonal_order, exog_train)
    seconds = time.perf_counter() - t0

    full = df.loc[train.index[0]:fold["test_end"]]
    exog_full = None if exog_col is None else (full[[exog_col]] - mx).asfreq("h")
    res_full = res.apply((full["y"] - mu).asfreq("h"), exog=exog_full)
    fc = state_space_day_ahead(res_full, forecast_origins(fold), mu, gap=gap)
    test = zone_panel[(zone_panel["ds"] >= fold["test_start"]) & (zone_panel["ds"] <= fold["test_end"])]
    fc = fc.set_index("ds").reindex(test["ds"])
    if fc.isna().any().any():
        raise ValueError(f"{model_name} produjo valores faltantes en {zone} {fold['fold']} "
                         "(revisar estacionariedad o convergencia).")
    info = {"seconds": seconds, "aic": res.aic, "converged": bool(res.mle_retvals.get("converged", True))}
    if exog_col is not None:
        info["beta_exog"] = float(res.params.get(exog_col, np.nan))
    preds = make_predictions(test, fc["y_hat"], fc, zone, fold["fold"], model_name)
    return (preds, info, res) if return_results else (preds, info)


def residual_diagnostics(resid, lags=(24, 168), arch_lags=24, alpha=0.05):
    """Ljung-Box, Jarque-Bera y ARCH LM sobre residuos (monografía, cap. 2.6).

    * **Ljung-Box** (H0: sin autocorrelación hasta el rezago k): si se rechaza, queda estructura
      que el modelo no capturó.
    * **Jarque-Bera** (H0: normalidad): si se rechaza, los intervalos gaussianos pueden fallar en
      las colas.
    * **ARCH LM** (H0: varianza constante): si se rechaza, la incertidumbre cambia en el tiempo y
      una banda de ancho fijo queda corta en los periodos agitados.

    Devuelve una tabla ``prueba, estadístico, p_valor, rechaza_H0, lectura``.
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    from statsmodels.stats.stattools import jarque_bera

    r = pd.Series(resid).dropna().to_numpy()
    rows = []
    lb = acorr_ljungbox(r, lags=list(lags))
    for k in lags:
        stat, p = float(lb.loc[k, "lb_stat"]), float(lb.loc[k, "lb_pvalue"])
        rows.append({"prueba": f"Ljung-Box (rezago {k})", "estadístico": stat, "p_valor": p,
                     "rechaza_H0": p < alpha,
                     "lectura": "queda autocorrelación" if p < alpha else "sin autocorrelación"})
    jb_stat, jb_p, skew, kurt = jarque_bera(r)
    rows.append({"prueba": "Jarque-Bera", "estadístico": float(jb_stat), "p_valor": float(jb_p),
                 "rechaza_H0": jb_p < alpha,
                 "lectura": (f"no normal (asimetría {skew:.2f}, curtosis {kurt:.1f})"
                             if jb_p < alpha else "compatible con normal")})
    arch_stat, arch_p, _, _ = het_arch(r, nlags=arch_lags)
    rows.append({"prueba": f"ARCH LM ({arch_lags} rezagos)", "estadístico": float(arch_stat),
                 "p_valor": float(arch_p), "rechaza_H0": arch_p < alpha,
                 "lectura": "varianza cambiante" if arch_p < alpha else "varianza constante"})
    return pd.DataFrame(rows)


def sarimax_forecast(train, horizon, order, seasonal_order, exog_train=None, exog_future=None):
    """SARIMAX; ``exog_future`` debe ser el pronóstico ENTSO-E (disponible ex-ante), no el observado.

    * ``train``: Serie horaria de la demanda.
    * ``exog_train`` / ``exog_future``: Serie o DataFrame de la exógena en el train y en las
      ``horizon`` horas a pronosticar. La exógena se centra con su media del train, igual que la
      demanda. Devuelve ``y_hat, lower_80, upper_80, lower_95, upper_95`` indexado por fecha.
    """
    if (exog_train is None) != (exog_future is None):
        raise ValueError("exog_train y exog_future van juntos: los dos o ninguno.")
    x_tr = x_fu = None
    if exog_train is not None:
        x_tr, x_fu = pd.DataFrame(exog_train), pd.DataFrame(exog_future)
        if len(x_fu) != horizon:
            raise ValueError("exog_future debe tener exactamente `horizon` filas.")
        mx = x_tr.mean()
        x_tr, x_fu = x_tr - mx, x_fu - mx
    res, mu = _fit_sarimax(train, order, seasonal_order, x_tr)
    fc = res.get_forecast(horizon, exog=None if x_fu is None else x_fu.to_numpy())
    ci80, ci95 = fc.conf_int(alpha=0.20) + mu, fc.conf_int(alpha=0.05) + mu
    return pd.DataFrame({"y_hat": fc.predicted_mean + mu,
                         "lower_80": ci80.iloc[:, 0], "upper_80": ci80.iloc[:, 1],
                         "lower_95": ci95.iloc[:, 0], "upper_95": ci95.iloc[:, 1]})
