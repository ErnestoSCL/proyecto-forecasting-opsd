"""Pronóstico probabilístico y evaluación de intervalos. Responsable: Diego (C) (etapa 3).

Protocolo del LightGBM cuantílico (``lgbm_quantile`` / ``lgbm_quantile_fold``):
1. Los datos se obtienen exclusivamente mediante ``make_fold_dataset(panel, fold)`` con los
   19 folds congelados de ``load_folds()`` (sin armar features a mano).
2. Se reutiliza la receta de hiperparámetros (``LGBM_PARAMS``), la partición de validación
   interna de 28 días (``inner_validation_split``) y el des-escalado por zona
   (``FeaturePipeline.inverse_transform_target``) de ``src/models_ml.py``.
3. Por cada cuantil ``tau in [0.025, 0.10, 0.50, 0.90, 0.975]`` se entrena un
   ``LGBMRegressor(objective="quantile", alpha=tau)`` con *early stopping* en la validación
   interna y reajuste con todo el train del fold usando ``best_iter``.
4. Se registra el porcentaje de filas con cruces de cuantiles antes de corregirlos y se
   reordenan monótonamente por fila (``np.sort``) conservando las etiquetas del contrato:
   ``lower_95 = P2.5``, ``lower_80 = P10``, ``y_hat = P50``, ``upper_80 = P90``, ``upper_95 = P97.5``.
"""

import inspect
import time

import numpy as np
import pandas as pd

from .features import make_fold_dataset
from .metrics import (
    coverage,
    crps_approx,
    interval_width,
    kupiec_test,
    mae,
    pinball_loss,
    violations,
)
from .models_ml import EARLY_STOPPING_ROUNDS, LGBM_PARAMS
from .models_stats import make_predictions
from .schema import PREDICTION_COLUMNS, SEED, validate_predictions
from .validation import DRIFT_PERIOD, MAIN_PERIOD, inner_validation_split

QUANTILES = [0.025, 0.10, 0.50, 0.90, 0.975]
SMALL_SAMPLE_THRESHOLD = 500


def fix_quantile_crossing(q_matrix):
    """Corrige cruces de cuantiles ordenando por fila de menor a mayor.

    Devuelve ``(q_sorted, info)`` donde ``info`` contiene:
    * ``n_rows``: total de filas evaluadas;
    * ``n_crossed_rows``: filas donde algún cuantil inferior superaba a uno superior;
    * ``crossing_pct``: porcentaje de filas con al menos un cruce antes de corregir;
    * ``n_crossed_pairs``: total de pares adyacentes invertidos antes de corregir.
    """
    arr = np.asarray(q_matrix, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"q_matrix debe ser 2D (n_obs, n_quantiles), recibido: {arr.shape}")
    diffs = np.diff(arr, axis=1) < -1e-9
    crossed_rows = diffs.any(axis=1)
    n_rows = int(arr.shape[0])
    n_crossed_rows = int(crossed_rows.sum())
    n_crossed_pairs = int(diffs.sum())
    crossing_pct = float(100.0 * n_crossed_rows / n_rows) if n_rows > 0 else 0.0
    sorted_arr = np.sort(arr, axis=1)
    info = {
        "n_rows": n_rows,
        "n_crossed_rows": n_crossed_rows,
        "crossing_pct": crossing_pct,
        "n_crossed_pairs": n_crossed_pairs,
    }
    if isinstance(q_matrix, pd.DataFrame):
        return pd.DataFrame(sorted_arr, index=q_matrix.index, columns=q_matrix.columns), info
    return sorted_arr, info


def fit_lgbm_quantile_one(X_fit, y_fit, X_val, y_val, alpha, params=None):
    """Ajusta un LGBMRegressor con ``objective='quantile'`` y ``alpha=tau`` usando early stopping."""
    import lightgbm as lgb

    q_params = {
        **LGBM_PARAMS,
        **(params or {}),
        "objective": "quantile",
        "alpha": float(alpha),
        "random_state": SEED,
    }
    model = lgb.LGBMRegressor(**q_params)
    if "eval_X" in inspect.signature(model.fit).parameters:
        evals = dict(eval_X=(X_val,), eval_y=(y_val,))
    else:
        evals = dict(eval_set=[(X_val, y_val)])
    model.fit(
        X_fit,
        y_fit,
        eval_metric="quantile",
        **evals,
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    best_iter = int(model.best_iteration_ or model.n_estimators)
    return model, best_iter


def _refit_quantile_one(X, y, best_iter, alpha, params=None):
    import lightgbm as lgb

    q_params = {
        **LGBM_PARAMS,
        **(params or {}),
        "objective": "quantile",
        "alpha": float(alpha),
        "n_estimators": int(best_iter),
        "random_state": SEED,
    }
    return lgb.LGBMRegressor(**q_params).fit(X, y)


def lgbm_quantile_fold(
    panel,
    fold,
    quantiles=QUANTILES,
    mode="global",
    min_lag=24,
    use_tso=True,
    model_name="LGBM_quantile",
    params=None,
    return_details=False,
):
    """LightGBM cuantílico day-ahead sobre el test de un fold usando ``make_fold_dataset``.

    * ``mode="global"``: un modelo global por cuantil sobre las 5 series con ``zone`` categórica.
    * ``mode="local"``: un modelo por zona y cuantil.
    * Corrige cruces de cuantiles por fila y registra el porcentaje de cruces previo.
    * Devuelve ``(predicciones, tiempos)`` o ``(predicciones, tiempos, details)`` si ``return_details=True``.
    """
    if mode not in ("global", "local"):
        raise ValueError(f"mode debe ser 'global' o 'local', no {mode!r}.")
    quantiles = [float(q) for q in quantiles]
    if sorted(quantiles) != quantiles:
        raise ValueError(f"quantiles debe estar ordenado de menor a mayor: {quantiles}")
    if len(quantiles) != 5:
        raise ValueError("El contrato requiere exactamente 5 cuantiles: [0.025, 0.10, 0.50, 0.90, 0.975].")

    X_tr, y_tr, X_te, _, pipe = make_fold_dataset(panel, fold, min_lag=min_lag, use_tso=use_tso)
    ds_tr = X_tr.index.get_level_values("ds")
    _, val_index = inner_validation_split(ds_tr.unique())
    is_val = ds_tr.isin(val_index)
    zones_tr = X_tr.index.get_level_values("zone")
    zones_te = X_te.index.get_level_values("zone")

    groups = [("global", None)] if mode == "global" else [(z, z) for z in pipe.zone_scale_]
    q_preds_te = pd.DataFrame(np.nan, index=X_te.index, columns=quantiles)
    times, models, best_iters = [], {}, {}

    for name, zone in groups:
        tr = np.ones(len(X_tr), bool) if zone is None else (zones_tr == zone)
        te = np.ones(len(X_te), bool) if zone is None else (zones_te == zone)
        Xg_tr, Xg_te = X_tr[tr], X_te[te]
        yg_tr = y_tr[tr]
        val_mask = is_val[tr]
        if zone is not None:
            Xg_tr, Xg_te = Xg_tr.drop(columns="zone"), Xg_te.drop(columns="zone")

        t0 = time.perf_counter()
        models[name], best_iters[name] = {}, {}
        for tau in quantiles:
            _, best_iter = fit_lgbm_quantile_one(
                Xg_tr[~val_mask],
                yg_tr[~val_mask],
                Xg_tr[val_mask],
                yg_tr[val_mask],
                alpha=tau,
                params=params,
            )
            final_model = _refit_quantile_one(Xg_tr, yg_tr, best_iter, alpha=tau, params=params)
            pred_scaled = final_model.predict(Xg_te)
            q_preds_te.loc[te, tau] = pipe.inverse_transform_target(pred_scaled, zones_te[te])
            models[name][tau] = final_model
            best_iters[name][tau] = best_iter
        seconds = time.perf_counter() - t0

        zones_of_group = list(pipe.zone_scale_) if zone is None else [zone]
        share = seconds / len(zones_of_group)
        times += [
            {"model": model_name, "zone": z, "fold": fold["fold"], "seconds": share}
            for z in zones_of_group
        ]

    raw_crossing_by_zone = {}
    preds = []
    for z in pipe.zone_scale_:
        qz_raw = q_preds_te.xs(z, level="zone")
        test = (
            panel[(panel["zone"] == z) & panel["ds"].isin(qz_raw.index)]
            .sort_values("ds")[["ds", "y"]]
        )
        qz_raw = qz_raw.reindex(test["ds"])
        qz_fixed, cross_info = fix_quantile_crossing(qz_raw)
        raw_crossing_by_zone[z] = cross_info

        y_hat = qz_fixed[quantiles[2]].to_numpy()
        band = pd.DataFrame(
            {
                "lower_95": qz_fixed[quantiles[0]].to_numpy(),
                "lower_80": qz_fixed[quantiles[1]].to_numpy(),
                "upper_80": qz_fixed[quantiles[3]].to_numpy(),
                "upper_95": qz_fixed[quantiles[4]].to_numpy(),
            },
            index=test.index,
        )
        preds.append(make_predictions(test, y_hat, band, z, fold["fold"], model_name))

    out = pd.concat(preds, ignore_index=True)[PREDICTION_COLUMNS]
    validate_predictions(out)

    total_rows = sum(v["n_rows"] for v in raw_crossing_by_zone.values())
    total_crossed = sum(v["n_crossed_rows"] for v in raw_crossing_by_zone.values())
    details = {
        "fold": fold["fold"],
        "crossing_by_zone": raw_crossing_by_zone,
        "n_rows": total_rows,
        "n_crossed_rows": total_crossed,
        "crossing_pct": float(100.0 * total_crossed / total_rows) if total_rows else 0.0,
        "best_iters": best_iters,
        "models": models,
        "pipeline": pipe,
    }
    return (out, times, details) if return_details else (out, times)


def lgbm_quantile(
    train,
    test=None,
    quantiles=QUANTILES,
    params=None,
    mode="global",
    min_lag=24,
    use_tso=True,
    model_name="LGBM_quantile",
    return_details=False,
):
    """Un LightGBM por cuantil (``objective="quantile"``); corrige cruces de cuantiles.

    Soporta dos modos de invocación:
    1. **Protocolo del proyecto (panel + fold o lista de folds):**
       ``lgbm_quantile(panel, fold, ...)`` delega en ``lgbm_quantile_fold`` usando
       exclusivamente ``make_fold_dataset(panel, fold)``. Si ``test`` es una lista de folds,
       ejecuta todos los folds y concatena resultados.
    2. **Modo matricial directo ``(train, test)`` para pruebas unitarias sintéticas:**
       cuando ``train`` es un ``(X_train, y_train)`` o DataFrame con columna ``y`` y ``test``
       es ``X_test`` (DataFrame/array), entrena un modelo por cuantil y devuelve un DataFrame
       de cuantiles ordenados por fila sin cruces.
    """
    if isinstance(test, dict) and "fold" in test and "train_end" in test:
        return lgbm_quantile_fold(
            train,
            test,
            quantiles=quantiles,
            mode=mode,
            min_lag=min_lag,
            use_tso=use_tso,
            model_name=model_name,
            params=params,
            return_details=return_details,
        )
    if isinstance(test, (list, tuple)) and test and isinstance(test[0], dict) and "fold" in test[0]:
        preds_all, times_all, details_all = [], [], []
        for f in test:
            p, t, d = lgbm_quantile_fold(
                train,
                f,
                quantiles=quantiles,
                mode=mode,
                min_lag=min_lag,
                use_tso=use_tso,
                model_name=model_name,
                params=params,
                return_details=True,
            )
            preds_all.append(p)
            times_all.extend(t)
            details_all.append(d)
        out = pd.concat(preds_all, ignore_index=True)
        return (out, times_all, details_all) if return_details else (out, times_all)

    # Modo matricial directo para pruebas sintéticas de monotonicidad / cuantiles
    import lightgbm as lgb

    quantiles = [float(q) for q in quantiles]
    if isinstance(train, tuple) and len(train) == 2:
        X_tr, y_tr = train
    elif isinstance(train, pd.DataFrame) and "y" in train.columns:
        X_tr = train.drop(columns=["y"])
        y_tr = train["y"]
    else:
        raise ValueError(
            "train debe ser el panel long (con test=fold) o una tupla (X_train, y_train) / DataFrame con 'y'."
        )
    X_te = test.drop(columns=["y"]) if (isinstance(test, pd.DataFrame) and "y" in test.columns) else test
    if X_te is None:
        raise ValueError("Se requiere test (fold o matriz X_test).")

    X_tr_arr = X_tr.copy() if isinstance(X_tr, pd.DataFrame) else np.asarray(X_tr, dtype=float)
    y_tr_arr = np.asarray(y_tr, dtype=float)
    X_te_arr = X_te.copy() if isinstance(X_te, pd.DataFrame) else np.asarray(X_te, dtype=float)

    n_tr = len(y_tr_arr)
    n_val = max(24, int(0.15 * n_tr)) if n_tr >= 100 else 0
    raw_preds = {}
    for tau in quantiles:
        q_params = {
            **LGBM_PARAMS,
            **(params or {}),
            "objective": "quantile",
            "alpha": float(tau),
            "random_state": SEED,
        }
        if n_val > 0:
            _, best_iter = fit_lgbm_quantile_one(
                X_tr_arr[:-n_val],
                y_tr_arr[:-n_val],
                X_tr_arr[-n_val:],
                y_tr_arr[-n_val:],
                alpha=tau,
                params=params,
            )
            model = _refit_quantile_one(X_tr_arr, y_tr_arr, best_iter, alpha=tau, params=params)
        else:
            q_params["n_estimators"] = int((params or {}).get("n_estimators", 200))
            model = lgb.LGBMRegressor(**q_params).fit(X_tr_arr, y_tr_arr)
        raw_preds[tau] = model.predict(X_te_arr)

    idx = X_te.index if isinstance(X_te, pd.DataFrame) else None
    raw_df = pd.DataFrame(raw_preds, index=idx)
    fixed_df, info = fix_quantile_crossing(raw_df)
    if len(quantiles) == 5:
        fixed_df = fixed_df.copy()
        fixed_df["lower_95"] = fixed_df[quantiles[0]]
        fixed_df["lower_80"] = fixed_df[quantiles[1]]
        fixed_df["y_hat"] = fixed_df[quantiles[2]]
        fixed_df["upper_80"] = fixed_df[quantiles[3]]
        fixed_df["upper_95"] = fixed_df[quantiles[4]]
    return (fixed_df, info) if return_details else fixed_df


def _evaluate_group(g, small_sample_threshold=SMALL_SAMPLE_THRESHOLD):
    """Calcula todas las métricas de intervalo, pinball, CRPS y Kupiec sobre un subconjunto ``g``."""
    y = g["y"].to_numpy(dtype=float)
    y_hat = g["y_hat"].to_numpy(dtype=float)
    lo80, up80 = g["lower_80"].to_numpy(dtype=float), g["upper_80"].to_numpy(dtype=float)
    lo95, up95 = g["lower_95"].to_numpy(dtype=float), g["upper_95"].to_numpy(dtype=float)

    n = len(g)
    v80 = violations(y, lo80, up80)
    v95 = violations(y, lo95, up95)

    n_viol_up_80 = int(np.sum(y > up80))
    n_viol_lo_80 = int(np.sum(y < lo80))
    n_viol_tot_80 = n_viol_up_80 + n_viol_lo_80

    n_viol_up_95 = int(np.sum(y > up95))
    n_viol_lo_95 = int(np.sum(y < lo95))
    n_viol_tot_95 = n_viol_up_95 + n_viol_lo_95

    k80 = kupiec_test(n_viol_tot_80, n, alpha=0.20)
    k95 = kupiec_test(n_viol_tot_95, n, alpha=0.05)

    p025 = pinball_loss(y, lo95, 0.025)
    p10 = pinball_loss(y, lo80, 0.10)
    p50 = pinball_loss(y, y_hat, 0.50)
    p90 = pinball_loss(y, up80, 0.90)
    p975 = pinball_loss(y, up95, 0.975)

    q_dict = {0.025: lo95, 0.10: lo80, 0.50: y_hat, 0.90: up80, 0.975: up95}
    crps_val = crps_approx(y, q_dict, scaled=False)
    crps_scaled_val = crps_approx(y, q_dict, scaled=True)

    models_in_g = set(g["model"].unique()) if "model" in g.columns else set()
    is_direct_quantile = models_in_g == {"LGBM_quantile"}

    return {
        "n": int(n),
        "small_sample": bool(n < small_sample_threshold),
        "mae": mae(y, y_hat),
        "coverage_80": coverage(y, lo80, up80),
        "viol_total_80": v80["total"],
        "viol_upper_80": v80["upper"],
        "viol_lower_80": v80["lower"],
        "n_viol_total_80": n_viol_tot_80,
        "n_viol_upper_80": n_viol_up_80,
        "n_viol_lower_80": n_viol_lo_80,
        "width_80": interval_width(lo80, up80),
        "kupiec_lr_80": k80["lr_stat"],
        "kupiec_pvalue_80": k80["p_value"],
        "coverage_95": coverage(y, lo95, up95),
        "viol_total_95": v95["total"],
        "viol_upper_95": v95["upper"],
        "viol_lower_95": v95["lower"],
        "n_viol_total_95": n_viol_tot_95,
        "n_viol_upper_95": n_viol_up_95,
        "n_viol_lower_95": n_viol_lo_95,
        "width_95": interval_width(lo95, up95),
        "kupiec_lr_95": k95["lr_stat"],
        "kupiec_pvalue_95": k95["p_value"],
        "pinball_025": p025,
        "pinball_10": p10,
        "pinball_50": p50,
        "pinball_90": p90,
        "pinball_975": p975,
        "pinball_mean_80": 0.5 * (p10 + p90),
        "pinball_mean_95": 0.5 * (p025 + p975),
        "crps_approx": crps_val,
        "crps_approx_scaled": crps_scaled_val,
        "quantile_source": "direct_quantiles" if is_direct_quantile else "band_endpoints_approx",
    }


def evaluate_intervals(predictions, by=("model", "zone"), small_sample_threshold=SMALL_SAMPLE_THRESHOLD):
    """Tabla por modelo y zona (o ``by``): cobertura 80/95 %, violaciones (tasa y conteo),
    ancho medio, pinball por nivel, CRPS aproximado, estadístico y p-valor de Kupiec y
    bandera ``small_sample``.

    Nota metodológica:
    * Solo ``LGBM_quantile`` estima explícitamente los 5 cuantiles ``[P2.5, P10, P50, P90, P97.5]``
      (``quantile_source == 'direct_quantiles'``). En los demás modelos, ``crps_approx`` se evalúa
      sobre ``[lower_95, lower_80, y_hat, upper_80, upper_95]`` como aproximación de 5 puntos
      (``quantile_source == 'band_endpoints_approx'``).
    * Los p-valores de Kupiec son descriptivos de calibración incondicional: el pronóstico
      day-ahead emite bloques de 24 h con autocorrelación horaria, violando la independencia i.i.d.
    """
    validate_predictions(predictions)
    by = list(by)
    rows = []
    for key, g in predictions.groupby(by, sort=True):
        key_tuple = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key_tuple)), **_evaluate_group(g, small_sample_threshold)})
    return pd.DataFrame(rows)


def drift_report(predictions, split_date="2020-03-01", by=("model", "zone")):
    """Compara error (MAE), cobertura 80/95 %, violaciones, ancho y CRPS entre 2019
    (régimen normal, 12 folds ``2019-01`` a ``2019-12``) y marzo–septiembre de 2020
    (régimen COVID-19, 7 folds ``2020-03`` a ``2020-09``).

    Nunca mezcla enero–febrero de 2020 (que no forman parte del backtesting congelado en
    ``outputs/folds.csv``). El cambio observado en marzo–septiembre de 2020 describe un
    cambio de régimen (concept drift) coincidente con el confinamiento por COVID-19, sin
    afirmar causalidad estructural aislada.
    """
    validate_predictions(predictions)
    df = predictions.copy()
    ds = pd.to_datetime(df["ds"], utc=True)
    split_ts = pd.Timestamp(split_date)
    split_ts = split_ts.tz_localize("UTC") if split_ts.tzinfo is None else split_ts.tz_convert("UTC")

    main_start = pd.Timestamp(MAIN_PERIOD[0], tz="UTC")
    main_end = pd.Timestamp(MAIN_PERIOD[1], tz="UTC") + pd.Timedelta(hours=23)
    drift_end = pd.Timestamp(DRIFT_PERIOD[1], tz="UTC") + pd.Timedelta(hours=23)

    is_2019 = (ds >= main_start) & (ds <= main_end) & (ds < split_ts)
    is_2020 = (ds >= split_ts) & (ds <= drift_end)

    df_2019 = df[is_2019]
    df_2020 = df[is_2020]
    if df_2019.empty or df_2020.empty:
        raise ValueError("predictions debe contener observaciones tanto de 2019 como de mar-sep 2020.")

    by = list(by)
    eval_2019 = evaluate_intervals(df_2019, by=by)
    eval_2020 = evaluate_intervals(df_2020, by=by)

    keep_cols = [
        "n",
        "mae",
        "coverage_80",
        "coverage_95",
        "viol_upper_95",
        "viol_lower_95",
        "width_80",
        "width_95",
        "crps_approx",
        "kupiec_pvalue_80",
        "kupiec_pvalue_95",
    ]
    m19 = eval_2019[by + keep_cols].rename(columns={c: f"{c}_2019" for c in keep_cols})
    m20 = eval_2020[by + keep_cols].rename(columns={c: f"{c}_2020" for c in keep_cols})

    merged = pd.merge(m19, m20, on=by, how="inner")
    merged["mae_diff_mw"] = merged["mae_2020"] - merged["mae_2019"]
    merged["mae_pct_change"] = 100.0 * (merged["mae_2020"] - merged["mae_2019"]) / merged["mae_2019"]
    merged["coverage_80_diff"] = merged["coverage_80_2020"] - merged["coverage_80_2019"]
    merged["coverage_95_diff"] = merged["coverage_95_2020"] - merged["coverage_95_2019"]
    merged["viol_upper_95_diff"] = merged["viol_upper_95_2020"] - merged["viol_upper_95_2019"]
    merged["viol_lower_95_diff"] = merged["viol_lower_95_2020"] - merged["viol_lower_95_2019"]
    merged["width_95_pct_change"] = (
        100.0 * (merged["width_95_2020"] - merged["width_95_2019"]) / merged["width_95_2019"]
    )
    merged["crps_pct_change"] = (
        100.0 * (merged["crps_approx_2020"] - merged["crps_approx_2019"]) / merged["crps_approx_2019"]
    )
    merged["cal_gap_95_2019"] = (merged["coverage_95_2019"] - 0.95).abs()
    merged["cal_gap_95_2020"] = (merged["coverage_95_2020"] - 0.95).abs()
    return merged
