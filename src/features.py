"""Pipeline de feature engineering temporal sin fugas. Responsable: Ernesto (B) (etapa 2).

Flujo único para todos los modelos de ML y DL:

    X_train, y_train, X_test, y_test, pipeline = make_fold_dataset(panel, fold)

Dos tipos de paso:
- Sin estado (no aprenden de los datos): lags, ventanas causales, calendario, feriados.
  Se calculan sobre toda la serie porque solo miran hacia atrás.
- Con estado (aprenden de los datos): escalado por zona, imputación de features.
  Se ajustan en ``FeaturePipeline.fit`` SOLO con el train del fold.

Checklist anti-leakage:
1. Lags con ``shift()``; ninguno menor que el horizonte (24 h).
2. Ventanas móviles con ``shift(24)`` antes de ``rolling``, nunca centradas.
3. Escaladores e imputaciones ajustados solo con el train del fold.
4. Solo covariables disponibles ex-ante (calendario, feriados, pronóstico ENTSO-E).
5. Las filas del embargo no entran ni en train ni en test.
"""

import numpy as np
import pandas as pd

LAGS = [24, 48, 168]   # escenario principal (lag mínimo 24 h)
WINDOWS = [24, 168]
LOCAL_TZ = "Europe/Berlin"
ROLL_STATS = ("mean", "std", "min", "max")


def lags_for(min_lag):
    """Rezagos para un lag mínimo: principal (24) -> [24, 48, 168]; justo (48) -> [48, 72, 168]."""
    return [min_lag, min_lag + 24, 168]


# --- Pasos sin estado -------------------------------------------------------
# Todos reciben un DataFrame ordenado por ``zone, ds`` y calculan por zona.

def add_lags(df, lags=LAGS):
    """``lag_k = y(t - k)`` por zona."""
    g = df.groupby("zone", sort=False)["y"]
    for k in lags:
        df[f"lag_{k}"] = g.shift(k)
    return df


def add_rolling(df, windows=WINDOWS, shift=24):
    """Media, desviación, mínimo y máximo de ``y`` en ventanas que terminan en ``t - shift``.

    El ``shift`` va antes del ``rolling``: la ventana nunca incluye horas posteriores a ``t - shift``.
    """
    shifted = df.groupby("zone", sort=False)["y"].shift(shift)
    g = shifted.groupby(df["zone"], sort=False)
    for w in windows:
        roll = g.rolling(w, min_periods=w)
        for stat in ROLL_STATS:
            df[f"roll{w}_{stat}"] = getattr(roll, stat)().reset_index(level=0, drop=True)
    return df


def add_calendar(df):
    """Codificación cíclica (hora, día de semana, mes) y feriados alemanes, en hora de Berlín.

    ``is_holiday``: feriado nacional en la fecha local. ``is_holiday_lag7``: la fecha local de
    7 días antes fue feriado (copiar la semana anterior falla también ese día).
    """
    import holidays

    local = df["ds"].dt.tz_convert(LOCAL_TZ)
    for name, value, period in (("hour", local.dt.hour, 24), ("dow", local.dt.dayofweek, 7),
                                ("month", local.dt.month - 1, 12)):
        angle = 2 * np.pi * value / period
        df[f"{name}_sin"] = np.sin(angle)
        df[f"{name}_cos"] = np.cos(angle)
    df["is_weekend"] = (local.dt.dayofweek >= 5).astype(int)
    dates = local.dt.date
    years = range(local.dt.year.min() - 1, local.dt.year.max() + 1)
    de_holidays = holidays.Germany(years=years)
    df["is_holiday"] = dates.map(lambda d: d in de_holidays).astype(int)
    week_before = (local - pd.Timedelta(days=7)).dt.date
    df["is_holiday_lag7"] = week_before.map(lambda d: d in de_holidays).astype(int)
    return df


def add_tso(df, min_lag=24):
    """Pronóstico del operador de la hora objetivo y su error pasado ``(y - tso)(t - min_lag)``."""
    error = df["y"] - df["tso_forecast"]
    df[f"tso_error_lag{min_lag}"] = error.groupby(df["zone"], sort=False).shift(min_lag)
    return df


def build_features(panel, min_lag=24, use_tso=True):
    """Aplica los pasos sin estado y devuelve la tabla de features por zona y hora.

    * ``panel``: formato long ``zone, ds, y, tso_forecast`` con ``ds`` en UTC y rejilla horaria.
    * ``min_lag``: 24 en el escenario principal, 48 en el escenario justo.
    * ``use_tso``: incluir el pronóstico del operador (``False`` para la ablación).

    Devuelve ``zone, ds, y`` más las features, con las mismas filas que ``panel`` ordenadas por
    ``zone, ds``. Las primeras horas de cada zona quedan con NaN (falta historia).
    """
    cols = ["zone", "ds", "y"] + (["tso_forecast"] if use_tso else [])
    df = panel[cols].sort_values(["zone", "ds"]).reset_index(drop=True)
    add_lags(df, lags_for(min_lag))
    add_rolling(df, WINDOWS, shift=min_lag)
    add_calendar(df)
    if use_tso:
        add_tso(df, min_lag)
    return df


# --- Pipeline con estado ----------------------------------------------------

def _is_mw_column(col):
    """Columnas en MW que se escalan por zona (las de calendario no)."""
    return col == "y" or col.startswith(("lag_", "roll", "tso_"))


class FeaturePipeline:
    """Ajusta los pasos con estado solo con train y los aplica a cualquier bloque.

    Estado aprendido en ``fit``:

    * ``zone_scale_``: media de ``y`` por zona en el train. Todas las columnas en MW se dividen
      por la escala de su zona, así las 5 series quedan en la misma escala (modelo global).
    * ``feature_columns_``: columnas de features (sin ``zone, ds, y``).
    """

    def __init__(self, min_lag=24, use_tso=True):
        self.min_lag = min_lag
        self.use_tso = use_tso

    def fit(self, train_df):
        """Aprende escalas por zona usando solo ``train_df`` (panel long ``zone, ds, y, ...``)."""
        self.zone_scale_ = {z: float(g.mean()) for z, g in train_df.groupby("zone")["y"]}
        sample = build_features(train_df.head(1), self.min_lag, self.use_tso)  # solo para los nombres
        self.feature_columns_ = [c for c in sample.columns if c not in ("zone", "ds", "y")]
        return self

    def transform(self, df):
        """Devuelve ``X`` (features) e ``y`` aplicando lo aprendido en ``fit``.

        ``X``: índice ``(zone, ds)``, columnas ``feature_columns_ + ["zone"]`` con ``zone``
        categórica. Se descartan las filas sin historia suficiente (NaN en alguna feature).
        """
        from .schema import ZONES

        feats = build_features(df, self.min_lag, self.use_tso)
        scale = feats["zone"].map(self.zone_scale_).to_numpy()
        for col in ["y"] + self.feature_columns_:
            if _is_mw_column(col):
                feats[col] = feats[col] / scale
        feats = feats.dropna(subset=self.feature_columns_)
        feats = feats.set_index(["zone", "ds"], drop=False)
        feats.index.names = ["zone", "ds"]
        X = feats[self.feature_columns_].copy()
        X["zone"] = pd.Categorical(feats["zone"].to_numpy(), categories=ZONES)
        return X, feats["y"].rename("y").reset_index(drop=True).set_axis(X.index)

    def inverse_transform_target(self, y_scaled, zones):
        """Devuelve el pronóstico a MW deshaciendo el escalado por zona."""
        scale = np.array([self.zone_scale_[z] for z in zones], dtype=float)
        return np.asarray(y_scaled, dtype=float) * scale


def make_fold_dataset(panel, fold, min_lag=24, use_tso=True):
    """Punto de entrada único para ML y DL.

    Usa los límites del fold de ``src.validation`` (train_end, test_start, test_end),
    descarta el embargo, ajusta ``FeaturePipeline`` con el train y devuelve
    ``X_train, y_train, X_test, y_test, pipeline``.

    Antes imputa de forma causal con la mediana del train del fold (decisión D1 de la etapa A).
    """
    from .data import impute_panel

    imputed = impute_panel(panel, fold["train_end"], seasonal_lag=168)
    imputed = imputed[imputed["ds"] <= fold["test_end"]]
    pipe = FeaturePipeline(min_lag, use_tso).fit(imputed[imputed["ds"] <= fold["train_end"]])
    X, y = pipe.transform(imputed)
    ds = X.index.get_level_values("ds")
    train = ds <= fold["train_end"]
    test = (ds >= fold["test_start"]) & (ds <= fold["test_end"])
    return X[train], y[train], X[test], y[test], pipe
