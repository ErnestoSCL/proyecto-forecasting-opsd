# Tareas de Adrián · Rol A · Datos y base estadística

Corresponde a las semanas 1 a 3 del curso. Construyes la base que usan Ernesto y Diego y fijas el piso de referencia que los demás deben superar. Contexto completo en [`../PROYECTO.md`](../PROYECTO.md).

**Rama de trabajo:** `etapa-a-adrian`
**Material de apoyo:** monografía, capítulos 2 (EDA y baselines), 3 (ARIMA) y 4 (SARIMAX); notebooks 01 a 03 del curso.

---

## 1. Entorno y repositorio

- [x] Clonar el repositorio, crear `.venv` e instalar `requirements.txt`.
- [x] Verificar que `python -m pytest -q` pasa.
- [x] Completar en el README cualquier paso de instalación que falte (por ejemplo, PyTorch en CPU).
- [ ] Opcional: workflow de GitHub Actions que instale dependencias y corra `pytest` en cada push.

## 2. Carga y contrato de datos (`src/data.py`)

- [x] `load_raw()`: leer el CSV con `ds_utc` como índice horario UTC.
- [x] `build_panel()`: formato long `zone, ds, y, tso_forecast` para las 5 zonas de `schema.ZONES`.
- [x] `data_contract()`: filas, rango temporal, nulos por columna, duplicados y huecos de la rejilla horaria.
- [x] `impute_causal()`: forward-fill con límite de 24 h y respaldo con la mediana del train del fold. Nunca interpolación bilateral.
- [x] Construir la matriz de disponibilidad de covariables (sección 4 de `PROYECTO.md`) como tabla en el notebook 01.

## 3. Validación (`src/validation.py`)

- [x] `walk_forward_folds()`: 12 folds mensuales en 2019 con train expansivo y embargo de 24 h.
- [x] Folds adicionales de drift: marzo a septiembre de 2020, marcados aparte.
- [x] Dentro de cada fold, pronósticos day-ahead: cada día a las 00:00 UTC se predicen las 24 horas siguientes.
- [x] `inner_validation_split()`: últimos 28 días del train de cada fold para elegir hiperparámetros, sin tocar el test.
- [x] `save_folds()` y `load_folds()`: guardar la definición en `outputs/folds.csv` para que Ernesto y Diego usen exactamente los mismos.

## 4. Métricas y gráficos (`src/metrics.py`, `src/plots.py`)

- [x] `mae()`, `mase()` (escala: Seasonal Naive 168 calculado en el train del fold).
- [x] `coverage()`: proporción de observaciones con `lower <= y <= upper`.
- [x] `violations()`: tasa total, superior (`y > upper`) e inferior (`y < lower`).
- [x] `interval_width()`.
- [x] `summarize()`: tabla por modelo y zona con MAE, MASE, cobertura, violaciones y ancho. Todos la usan para que las tablas sean comparables.
- [x] `best_by_case()`: mejor modelo por zona, tipo de hora (punta/valle), tipo de día (laborable/fin de semana/feriado) y periodo (2019/COVID 2020). Alimenta la sección 6 del informe final.
- [x] `plot_forecast_with_interval()`: serie real, pronóstico, banda sombreada y violaciones marcadas en rojo. Este es el gráfico estándar del proyecto.

## 4b. Intervalos y guardado de predicciones (`src/intervals.py`, `src/schema.py`)

- [x] `residual_quantiles()` y `empirical_interval()`: intervalo al 80 % y 95 % a partir de cuantiles empíricos de residuos. Lo usas para Seasonal Naive y ENTSO-E, y Ernesto lo reutiliza como intervalo conformal.
- [x] `save_predictions()`: valida con `validate_predictions()` y guarda en `outputs/predictions/<modelo>.csv`.
- [x] `load_predictions()`: lee y concatena las predicciones guardadas.

## 5. Análisis exploratorio (`notebooks/01_eda.ipynb`)

- [x] Contrato de datos y matriz de disponibilidad.
- [x] Perfiles por hora, día de semana y mes; mapa de calor hora × día.
- [x] Descomposición STL con periodo 24 y 168.
- [x] ADF y KPSS sobre el nivel y sobre la diferencia diaria y semanal, con la lectura conjunta de ambos tests.
- [x] ACF y PACF para justificar órdenes y lags.
- [x] Efecto de feriados alemanes.
- [ ] Caída por COVID-19 en 2020 comparada con 2019.
- [ ] Cerrar con una lista de hallazgos que orienten el modelado.

## 6. Modelos estadísticos (`src/models_stats.py`, `notebooks/02_modelos_estadisticos.ipynb`)

Todos los modelos deben producir intervalos al 80 % y 95 % y guardarse con el formato de `src/schema.py`.

- [ ] Benchmark ENTSO-E: guardar el pronóstico del operador como un modelo más (`model = "ENTSOE"`). Para su intervalo, usar cuantiles empíricos de su error en el train.
- [ ] Seasonal Naive 24 y 168, con intervalo por cuantiles empíricos de los residuos de train.
- [ ] ETS con estacionalidad 24.
- [ ] ARIMA: orden elegido con ACF/PACF y AIC en train, confirmado con MAE en validación.
- [ ] SARIMA con estacionalidad diaria, de forma parsimoniosa (el curso usó `(1,0,1)(1,0,0,24)`).
- [ ] SARIMAX con el pronóstico ENTSO-E como exógena (disponible de antemano, no es oracle).
- [ ] Diagnóstico de residuos del mejor modelo estadístico: Ljung-Box, Jarque-Bera y ARCH LM.
- [ ] Gráfico con banda e intervalos para cada modelo en al menos una zona y un fold representativo.
- [ ] Tabla de resultados por modelo y zona: MAE, MASE, cobertura 80 % y 95 %, violaciones.
- [ ] Guardar el tiempo de entrenamiento de cada modelo en `outputs/train_times.csv` (columnas `model, zone, fold, seconds`). Se usa en el caso "por recursos" del informe.

**Cuidado con el tiempo de cómputo:** SARIMAX sobre 5 zonas y 12 folds es lento. Ajusta una vez por fold y actualiza el estado día a día (`results.append` o `results.apply` en statsmodels) en lugar de reajustar cada día. Si aun así es lento, limita la ventana de entrenamiento y documéntalo.

## 7. Informe

- [ ] Redactar en un borrador markdown que Diego integre: la parte de datos de la sección 2 (Problema y datos) y la parte estadística de la sección 3 (Método) del informe final.

## Entrega a Ernesto

- [ ] Módulos `data.py`, `validation.py`, `intervals.py`, `metrics.py`, `plots.py`, `models_stats.py` y las funciones de guardado de `schema.py` funcionando.
- [ ] Folds congelados y guardados.
- [ ] Predicciones en `outputs/predictions/`: ENTSOE, SNaive24, SNaive168, ETS, ARIMA, SARIMA, SARIMAX. Cada archivo pasa `validate_predictions()`.
- [ ] Notebooks 01 y 02 ejecutados de principio a fin.
- [ ] Tabla de resultados: es la vara que Ernesto debe superar.
- [ ] Rama `etapa-a-adrian` integrada a `main` y tests pasando.
