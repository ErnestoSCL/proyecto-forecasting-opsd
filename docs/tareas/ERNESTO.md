# Tareas de Ernesto · Rol B · Machine Learning y Deep Learning

Corresponde a las semanas 4 a 7 del curso. Partes de lo que dejó Adrián e intentas superarlo con modelos de ML y DL, sin fugas de información. Contexto completo en [`../PROYECTO.md`](../PROYECTO.md).

**Rama de trabajo:** `etapa-b-ernesto`
**Material de apoyo:** monografía, capítulos 5 (feature engineering y ML), 6 (modelos globales), 7 (LSTM con OPSD) y 8 (N-BEATS); notebooks 04 a 07 del curso.

---

## 0. Recibir la entrega de Adrián

- [x] Actualizar `main`, ejecutar los notebooks 01 y 02 y confirmar que corren en tu máquina.
- [x] Revisar la tabla de resultados estadísticos y el MAE de ENTSO-E: son las referencias a superar.
- [x] Usar exactamente los folds de `src/validation.py`. No crear folds propios.

## 1. Pipeline de features sin fugas (`src/features.py`)

Este es el entregable 2 del enunciado. Todos los modelos de ML y DL (los tuyos y el cuantílico de Diego) obtienen sus datos solo a través de `make_fold_dataset()`.

**Pasos sin estado** (se calculan sobre toda la serie porque solo miran hacia atrás):

- [x] `add_lags()`: lags de 24, 48 y 168 h con `shift()`. Ningún lag menor a 24 h, porque el pronóstico se emite un día antes.
- [x] `add_rolling()`: media, desviación, mínimo y máximo sobre 24 y 168 h, calculados con `shift(24)` antes de `rolling`. Nunca ventanas centradas.
- [x] `add_calendar()`: codificación cíclica con seno y coseno de hora (24), día de semana (7) y mes (12); feriados alemanes con la librería `holidays`.
- [x] Incluir el pronóstico ENTSO-E de la hora objetivo como feature (está disponible de antemano).
- [x] `build_features()`: aplica los pasos sin estado y arma la tabla por zona y hora.
- [x] Feriados: Alemania tiene feriados nacionales y regionales. Usar al menos los nacionales; si se agregan regionales, documentar qué estados se asignaron a cada zona. *(Se usaron solo los nacionales; ver decisión E1.)*

**Pasos con estado** (se ajustan solo con el train del fold):

- [x] `FeaturePipeline.fit()`: aprende la escala por zona y los valores de imputación solo con el train.
- [x] `FeaturePipeline.transform()`: devuelve `X` e `y` aplicando lo aprendido.
- [x] `FeaturePipeline.inverse_transform_target()`: devuelve el pronóstico a MW.
- [x] `make_fold_dataset(panel, fold)`: toma los límites del fold de Adrián, descarta el embargo, ajusta el pipeline con train y devuelve `X_train, y_train, X_test, y_test, pipeline`.

## 2. Tests anti-leakage (`tests/test_features.py`)

El archivo ya existe con cuatro pruebas que hoy se saltan porque el pipeline no está implementado. Al implementarlo deben pasar sin modificarlas:

- [x] `test_lags_are_at_least_horizon`: ningún lag menor a 24 h.
- [x] `test_future_change_does_not_alter_past_features`: cambiar `y` en `t0` no altera features hasta `t0 + 23 h`.
- [x] `test_no_contemporaneous_target_in_features`: ninguna columna `*actual*` entre las features.
- [x] `test_pipeline_fit_ignores_test_block`: cambiar datos posteriores al train no cambia lo aprendido por `fit`.
- [x] Agregar las pruebas que necesites para tus pasos propios.

## 3. Modelos de ML (`src/models_ml.py`)

- [x] LightGBM local: un modelo por zona.
- [x] LightGBM global: un solo modelo sobre las 4 zonas, con la zona como variable categórica y escalado por serie (por ejemplo, dividir por la media de train de cada zona).
- [x] Elegir hiperparámetros con `inner_validation_split()` de `src/validation.py`, nunca con el test.
- [x] Registrar el tiempo de entrenamiento de cada modelo en `outputs/train_times.csv` (mismo formato que Adrián). Se usa en el caso "por recursos" del informe.

## 4. Modelos de Deep Learning (`src/models_dl.py`)

- [x] LSTM con ventanas de entrada de 168 h y salida de 24 h. Escalado ajustado en train.
- [x] N-BEATS con la misma ventana de entrada y salida.
- [x] Fijar `SEED = 42` en `torch`, `numpy` y `random`.
- [x] Si el entrenamiento en CPU es muy lento, reducir épocas o ventana y documentarlo como limitación.

## 5. Intervalos para tus modelos

Todos tus modelos deben entregar `lower_80`, `upper_80`, `lower_95`, `upper_95`.

- [x] Método conformal: separar un bloque de calibración al final del train, calcular los residuos del modelo en ese bloque y pasarlos a `empirical_interval()` de `src/intervals.py` (hecho por Adrián) para construir el intervalo alrededor de `y_hat`.
- [x] Verificar que los intervalos están anidados (80 % dentro de 95 %) con `validate_predictions()`.

## 6. Experimentos (`notebooks/03_modelos_ml_dl.ipynb`)

- [x] Resultados de LightGBM local, LightGBM global, LSTM y N-BEATS con los mismos folds.
- [x] Ablación: el mejor modelo con y sin el pronóstico ENTSO-E como feature. Mide cuánto aporta el operador y cuánto aportan los datos propios.
- [x] Importancia de features de LightGBM (gain y permutación), aclarando que no implica causalidad.
- [x] Gráfico con banda e intervalos para cada modelo en la misma zona y fold que usó Adrián.
- [x] Tabla comparativa completa: modelos de Adrián más los tuyos, con MAE, MASE, cobertura, violaciones y tiempo de entrenamiento.

## 6b. Escenario de comparación justa frente al operador

Surgió en la revisión de la etapa A: con origen a las 00:00 UTC los modelos usan unas 14 horas de datos que ENTSO-E no tenía al publicar su pronóstico. Detalle en la sección 5 de `PROYECTO.md`.

- [x] En `src/validation.py`, una función para los orígenes del escenario justo: emisión el día D-1 a las 08:00 UTC, último dato observado D-1 07:00 UTC, pronóstico de las 24 horas del día D (anticipación de 17 a 40 h).
- [x] SARIMAX en el escenario justo: reutilizar `sarimax_fold` de Adrián con la predicción dinámica iniciada en D-1 08:00 y quedarse con las horas del día D.
- [x] Tu mejor modelo de ML en el escenario justo, con lag mínimo de 48 h (en este escenario un lag de 24 h filtra datos aún no observados). Agregar un test que lo verifique.
- [x] Guardar las predicciones con nombre propio (por ejemplo `SARIMAX_justo.csv`, `LGBM_global_justo.csv`) en el mismo formato común.
- [x] Tabla del escenario justo: ENTSO-E, SNaive168, SARIMAX y tu mejor modelo, con MAE, cobertura y violaciones por zona.

## 7. Informe

- [x] Redactar en un borrador markdown que Diego integre: la parte de ML/DL de la sección 3 (Método), incluido el pipeline sin fugas, y notas para los casos de la sección 6 donde tus modelos ganen o pierdan.

## Entrega a Diego

- [x] `make_fold_dataset()` funcionando y `tests/test_features.py` pasando sin saltos.
- [x] Predicciones guardadas con `save_predictions()`: LGBM_local, LGBM_global, LSTM, NBEATS.
- [x] Notebook 03 ejecutado de principio a fin.
- [x] Tabla comparativa completa.
- [x] Predicciones y tabla del escenario de comparación justa.
- [x] Notas breves de qué funcionó, qué no y por qué.
- [ ] Rama `etapa-b-ernesto` integrada a `main` y tests pasando.
