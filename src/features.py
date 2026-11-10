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

LAGS = [24, 48, 168]
WINDOWS = [24, 168]


# --- Pasos sin estado -------------------------------------------------------

def add_lags(df, lags=LAGS):
    raise NotImplementedError("Etapa 2 — Ernesto (B)")


def add_rolling(df, windows=WINDOWS):
    raise NotImplementedError("Etapa 2 — Ernesto (B)")


def add_calendar(df):
    """Codificación cíclica (hora, día de semana, mes) y feriados alemanes."""
    raise NotImplementedError("Etapa 2 — Ernesto (B)")


def build_features(df):
    """Aplica los pasos sin estado y devuelve la tabla de features por zona y hora."""
    raise NotImplementedError("Etapa 2 — Ernesto (B)")


# --- Pipeline con estado ----------------------------------------------------

class FeaturePipeline:
    """Ajusta los pasos con estado solo con train y los aplica a cualquier bloque."""

    def fit(self, train_df):
        """Aprende escalas por zona y valores de imputación usando solo ``train_df``."""
        raise NotImplementedError("Etapa 2 — Ernesto (B)")

    def transform(self, df):
        """Devuelve ``X`` (features) e ``y`` aplicando lo aprendido en ``fit``."""
        raise NotImplementedError("Etapa 2 — Ernesto (B)")

    def inverse_transform_target(self, y_scaled, zones):
        """Devuelve el pronóstico a MW deshaciendo el escalado por zona."""
        raise NotImplementedError("Etapa 2 — Ernesto (B)")


def make_fold_dataset(panel, fold):
    """Punto de entrada único para ML y DL.

    Usa los límites del fold de ``src.validation`` (train_end, test_start, test_end),
    descarta el embargo, ajusta ``FeaturePipeline`` con el train y devuelve
    ``X_train, y_train, X_test, y_test, pipeline``.
    """
    raise NotImplementedError("Etapa 2 — Ernesto (B)")
