"""LightGBM local y global con intervalo conformal. Responsable: Ernesto (B) (etapa 2).

Protocolo por fold (decisión D2 de la etapa A):

1. ``make_fold_dataset`` arma features sin fugas y escala cada zona con su media de train.
2. El train se parte con ``inner_validation_split`` (últimos 28 días = validación interna).
3. Se ajusta en el bloque de ajuste con *early stopping* en la validación interna; los residuos
   de esa validación (en MW, por zona) son la calibración del intervalo conformal.
4. Se reajusta con todo el train usando el número de árboles elegido y se pronostica el test.
"""

import time

import numpy as np
import pandas as pd

from .features import make_fold_dataset
from .intervals import empirical_interval
from .models_stats import make_predictions
from .schema import SEED
from .validation import inner_validation_split

LGBM_PARAMS = dict(objective="l1", learning_rate=0.05, num_leaves=63, min_child_samples=50,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_estimators=2000,
                   random_state=SEED, verbose=-1)
EARLY_STOPPING_ROUNDS = 100


def fit_lgbm(X_fit, y_fit, X_val, y_val, params=None):
    """Ajusta un LGBMRegressor con *early stopping* en ``(X_val, y_val)``.

    Devuelve ``(modelo, mejor_iteracion)``.
    """
    import lightgbm as lgb

    import inspect

    model = lgb.LGBMRegressor(**{**LGBM_PARAMS, **(params or {})})
    # LightGBM >= 4.6 usa eval_X / eval_y; las versiones 4.x anteriores, eval_set
    if "eval_X" in inspect.signature(model.fit).parameters:
        evals = dict(eval_X=(X_val,), eval_y=(y_val,))
    else:
        evals = dict(eval_set=[(X_val, y_val)])
    model.fit(X_fit, y_fit, eval_metric="l1", **evals,
              callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
    return model, int(model.best_iteration_ or model.n_estimators)


def _refit(X, y, best_iter, params=None):
    import lightgbm as lgb

    return lgb.LGBMRegressor(**{**LGBM_PARAMS, **(params or {}), "n_estimators": best_iter}).fit(X, y)


def lgbm_fold(panel, fold, mode="global", min_lag=24, use_tso=True, model_name="LGBM_global",
              params=None, return_models=False):
    """LightGBM day-ahead sobre el test de un fold.

    * ``mode="global"``: un modelo con todas las zonas y ``zone`` como variable categórica.
    * ``mode="local"``: un modelo por zona, sin la columna ``zone``.
    * ``min_lag``: 24 (escenario principal) o 48 (escenario justo).
    * ``use_tso``: ``False`` para la ablación sin el pronóstico del operador.

    Devuelve ``(predicciones, tiempos)`` con el formato del contrato y una lista de dicts
    ``model, zone, fold, seconds``; con ``return_models=True`` agrega un dict ``{grupo: modelo}``
    y el ``FeaturePipeline`` del fold.
    """
    if mode not in ("global", "local"):
        raise ValueError(f"mode debe ser 'global' o 'local', no {mode!r}.")
    X_tr, y_tr, X_te, _, pipe = make_fold_dataset(panel, fold, min_lag, use_tso)
    ds_tr = X_tr.index.get_level_values("ds")
    _, val_index = inner_validation_split(ds_tr.unique())
    is_val = ds_tr.isin(val_index)
    zones_tr = X_tr.index.get_level_values("zone")
    zones_te = X_te.index.get_level_values("zone")

    groups = [("global", None)] if mode == "global" else [(z, z) for z in pipe.zone_scale_]
    y_hat_te = pd.Series(np.nan, index=X_te.index)
    residuals, times, models = {}, [], {}
    for name, zone in groups:
        tr = np.ones(len(X_tr), bool) if zone is None else (zones_tr == zone)
        te = np.ones(len(X_te), bool) if zone is None else (zones_te == zone)
        Xg_tr, Xg_te = X_tr[tr], X_te[te]
        if zone is not None:
            Xg_tr, Xg_te = Xg_tr.drop(columns="zone"), Xg_te.drop(columns="zone")
        t0 = time.perf_counter()
        model, best_iter = fit_lgbm(Xg_tr[~is_val[tr]], y_tr[tr][~is_val[tr]],
                                    Xg_tr[is_val[tr]], y_tr[tr][is_val[tr]], params)
        val_zones = zones_tr[tr][is_val[tr]]
        val_resid = pipe.inverse_transform_target(
            y_tr[tr][is_val[tr]].to_numpy() - model.predict(Xg_tr[is_val[tr]]), val_zones)
        for z in pd.unique(val_zones):
            residuals[z] = val_resid[val_zones == z]
        final = _refit(Xg_tr, y_tr[tr], best_iter, params)
        seconds = time.perf_counter() - t0
        y_hat_te[te] = pipe.inverse_transform_target(final.predict(Xg_te), zones_te[te])
        models[name] = final
        zones_of_group = list(pipe.zone_scale_) if zone is None else [zone]
        # el modelo global se entrena una vez para todas las zonas: su tiempo se reparte entre ellas
        share = seconds / len(zones_of_group)
        times += [{"model": model_name, "zone": z, "fold": fold["fold"], "seconds": share}
                  for z in zones_of_group]

    preds = []
    for z in pipe.zone_scale_:
        y_hat = y_hat_te.xs(z, level="zone")
        test = (panel[(panel["zone"] == z) & panel["ds"].isin(y_hat.index)]
                .sort_values("ds")[["ds", "y"]])
        y_hat = y_hat.reindex(test["ds"]).to_numpy()
        band = empirical_interval(y_hat, residuals[z])
        preds.append(make_predictions(test, y_hat, band, z, fold["fold"], model_name))
    out = pd.concat(preds, ignore_index=True)
    return (out, times, models, pipe) if return_models else (out, times)
