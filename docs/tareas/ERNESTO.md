# Tareas de Ernesto · Rol B · Machine Learning y Deep Learning

Corresponde a las semanas 4 a 7 del curso. Partes de lo que dejó Adrián e intentas superarlo con modelos de ML y DL, sin fugas de información. Contexto completo en [`../PROYECTO.md`](../PROYECTO.md).

**Rama de trabajo:** `etapa-b-ernesto`
**Material de apoyo:** monografía, capítulos 5 (feature engineering y ML), 6 (modelos globales), 7 (LSTM con OPSD) y 8 (N-BEATS); notebooks 04 a 07 del curso.

---

## 0. Recibir la entrega de Adrián

- [ ] Actualizar `main`, ejecutar los notebooks 01 y 02 y confirmar que corren en tu máquina.
- [ ] Revisar la tabla de resultados estadísticos y el MAE de ENTSO-E: son las referencias a superar.
- [ ] Usar exactamente los folds de `src/validation.py`. No crear folds propios.

## 1. Features sin fugas (`src/features.py`)

- [ ] `add_lags()`: lags de 24, 48 y 168 h con `shift()`. Ningún lag menor a 24 h, porque el pronóstico se emite un día antes.
- [ ] `add_rolling()`: media, desviación, mínimo y máximo sobre 24 y 168 h, calculados con `shift(24)` antes de `rolling`. Nunca ventanas centradas.
- [ ] `add_calendar()`: codificación cíclica con seno y coseno de hora (24), día de semana (7) y mes (12); feriados alemanes con la librería `holidays`.
- [ ] Incluir el pronóstico ENTSO-E de la hora objetivo como feature (está disponible de antemano).
- [ ] `build_features()`: arma la tabla completa por zona.

## 2. Tests anti-leakage (`tests/test_features.py`)

- [ ] Ninguna feature de la fila `t` usa valores de `y` posteriores a `t - 24 h`.
- [ ] Al modificar un valor futuro de `y`, las features de las filas anteriores no cambian.
- [ ] El escalador se ajusta solo con train.
- [ ] Ninguna columna de demanda real contemporánea ni de generación observada entra como feature.

## 3. Modelos de ML (`src/models_ml.py`)

- [ ] LightGBM local: un modelo por zona.
- [ ] LightGBM global: un solo modelo sobre las 4 zonas, con la zona como variable categórica y escalado por serie (por ejemplo, dividir por la media de train de cada zona).
- [ ] Elegir hiperparámetros con un bloque de validación dentro del train, nunca con el test.
- [ ] Registrar el tiempo de entrenamiento de cada modelo.

## 4. Modelos de Deep Learning (`src/models_dl.py`)

- [ ] LSTM con ventanas de entrada de 168 h y salida de 24 h. Escalado ajustado en train.
- [ ] N-BEATS con la misma ventana de entrada y salida.
- [ ] Fijar `SEED = 42` en `torch`, `numpy` y `random`.
- [ ] Si el entrenamiento en CPU es muy lento, reducir épocas o ventana y documentarlo como limitación.

## 5. Intervalos para tus modelos

Todos tus modelos deben entregar `lower_80`, `upper_80`, `lower_95`, `upper_95`.

- [ ] Método conformal: separar un bloque de calibración al final del train, calcular los residuos del modelo en ese bloque y usar sus cuantiles empíricos (P2.5, P10, P90, P97.5) para construir el intervalo alrededor de `y_hat`.
- [ ] Verificar que los intervalos están anidados (80 % dentro de 95 %) con `validate_predictions()`.

## 6. Experimentos (`notebooks/03_modelos_ml_dl.ipynb`)

- [ ] Resultados de LightGBM local, LightGBM global, LSTM y N-BEATS con los mismos folds.
- [ ] Ablación: el mejor modelo con y sin el pronóstico ENTSO-E como feature. Mide cuánto aporta el operador y cuánto aportan los datos propios.
- [ ] Importancia de features de LightGBM (gain y permutación), aclarando que no implica causalidad.
- [ ] Gráfico con banda e intervalos para cada modelo en la misma zona y fold que usó Adrián.
- [ ] Tabla comparativa completa: modelos de Adrián más los tuyos, con MAE, MASE, cobertura, violaciones y tiempo de entrenamiento.

## 7. Informe

- [ ] Redactar la sección 6 (diseño metodológico y checklist anti-leakage) y la parte de ML/DL de las secciones 7 y 8.

## Entrega a Diego

- [ ] Predicciones en `outputs/predictions/`: LGBM_local, LGBM_global, LSTM, NBEATS. Cada archivo pasa `validate_predictions()`.
- [ ] Notebook 03 ejecutado de principio a fin.
- [ ] Tabla comparativa completa.
- [ ] Notas breves de qué funcionó, qué no y por qué.
- [ ] Rama `etapa-b-ernesto` integrada a `main` y tests pasando.
