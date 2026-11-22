# Entrega de la etapa A (Adrián) a la etapa B (Ernesto)

Ernesto: aquí está todo lo que necesitas para empezar. Lo primero, por la regla 2 del relevo, es correrlo en tu máquina. Abajo te dejo qué recibes, cuál es la vara que tienes que superar y lo que aprendimos en el camino para que no tropieces con lo mismo.

---

## 1. Cómo verificar que todo corre

Desde la raíz del repositorio, con el entorno activo:

```bash
python -m pytest -q          # esperado: 96 passed, 3 skipped (los 3 son tus tests anti-leakage)
jupyter lab                  # notebooks/01_eda.ipynb y notebooks/02_modelos_estadisticos.ipynb
```

- **Notebook 01 (EDA):** corre completo en un par de minutos.
- **Notebook 02 (modelos):** con `RECALCULAR = False` (por defecto) lee las predicciones guardadas y termina en alrededor de un minuto. Con `RECALCULAR = True` reentrena los siete modelos en los 19 folds y 5 zonas (unos 30 minutos).
- Si ves un aviso de pandas o numpy sobre `'generic' unit for NumPy timedelta`, es interno de las librerías (pandas 2.3 con numpy 2.5) y está filtrado en `pytest.ini` y en los notebooks.

---

## 2. Qué recibes

### Módulos de `src/`

| Módulo | Funciones principales | Para qué te sirven |
|---|---|---|
| `data.py` | `load_raw`, `build_panel`, `data_contract`, `covariate_availability`, `impute_causal`, `impute_panel` | Panel long `zone, ds, y, tso_forecast` y la imputación causal dentro de cada fold |
| `validation.py` | `load_folds`, `split_panel`, `forecast_origins`, `inner_validation_split` | **Lee los folds con `load_folds()`, no los recalcules.** `split_panel` ya descarta el embargo |
| `intervals.py` | `residual_quantiles`, `empirical_interval` | Tu intervalo conformal: cuantiles empíricos de residuos en un bloque de calibración del train |
| `metrics.py` | `mae`, `mase`, `coverage`, `violations`, `interval_width`, `train_scale_table`, `summarize`, `best_by_case` | Usa `summarize()` para que tu tabla sea comparable con la mía |
| `plots.py` | `plot_forecast_with_interval` | El gráfico estándar con banda y violaciones |
| `models_stats.py` | Los 7 modelos, `make_predictions`, `save_train_times`, `run_or_load` | `make_predictions` arma el formato del contrato; `run_or_load` te da el mismo interruptor `RECALCULAR` |
| `schema.py` | `save_predictions`, `load_predictions` (y `validate_predictions` sin cambios) | `save_predictions` valida antes de guardar: nombre del modelo, UTC, duplicados y NaN |

### Archivos en `outputs/`

| Archivo | Contenido |
|---|---|
| `folds.csv` | Los 19 folds congelados: 12 de 2019 (`main`) y 7 de marzo a septiembre de 2020 (`drift`) |
| `predictions/*.csv` | ENTSOE, SNaive24, SNaive168, ETS, ARIMA, SARIMA y SARIMAX: 69,480 filas cada uno |
| `train_times.csv` | Segundos de ajuste por modelo, zona y fold (agrega los tuyos con `save_train_times`) |
| `results_stats_main.csv` / `results_stats_drift.csv` | Tabla de resultados de 2019 y de 2020 |
| `best_by_case_stats.csv` | Mejor modelo por zona, tipo de hora, tipo de día, periodo y recursos |
| `*_selection.csv` | Evidencia de cada decisión de modelado (ventanas y órdenes) |
| `figures/` | 9 figuras del EDA y de los modelos, listas para el informe |

### Documentos

- `docs/decisiones_adrian.md`: las 8 decisiones de la etapa (D1 a D8), con su evidencia.
- `reports/borrador_informe_adrian.md`: mi parte del informe (secciones 2 y 3), para que Diego la integre.

---

## 3. La vara que tienes que superar

Mejor resultado de la etapa A por zona, en los folds de 2019 (MAE en MW):

| Zona | Mejor modelo | MAE | Cobertura 95 % | Ancho banda 95 % |
|---|---|---|---|---|
| DE | SARIMAX | **1,117** | 0.956 | 5,862 |
| Amprion | SARIMAX | **425** | 0.962 | 2,372 |
| 50Hertz | SARIMAX | **595** | 0.953 | 3,040 |
| TransnetBW | SARIMAX | **230** | 0.952 | 1,244 |
| TenneT | SNaive168 | **833** | 0.946 | 5,225 |

Referencia del operador (ENTSO-E): DE 1,989 · Amprion 513 · 50Hertz 1,067 · TransnetBW 316 · TenneT 1,164.

**En una frase:** ningún modelo que solo mira la propia serie le gana a copiar la semana pasada; el que combina la serie con el pronóstico del operador le gana a todos. Superar al SARIMAX es exigente.

---

## 4. Reglas que ya están fijadas (afectan tu etapa)

- **D1 · Imputación del pronóstico del operador.** El 2018-09-24 falta completo en TransnetBW y DE. Se imputa con la misma hora de la semana anterior: `impute_causal(serie, seasonal_lag=168, fill_value=mediana_del_train)` o `impute_panel(panel, train_end, seasonal_lag=168)`. **Calcula la mediana solo con el train del fold.**
- **D2 · Protocolo day-ahead.** Parámetros, escaladores e hiperparámetros se estiman una vez por fold con el train; cada día a las 00:00 UTC se pronostican las 24 h siguientes usando solo datos anteriores a ese origen. Tus rezagos de 24 h o más cumplen esto automáticamente.
- **D3 · Casos de `best_by_case`.** Punta de 08:00 a 19:59 hora de Berlín; feriados nacionales (`holidays.Germany`); periodo por año.
- **D4 · Intervalo empírico.** Con los residuos de toda la historia del train se obtuvo la mejor cobertura en validación; las ventanas cortas dan bandas angostas pero cubren menos. Tenlo en cuenta al elegir tu bloque de calibración conformal.
- **Selección sin mirar el test.** Todas mis decisiones salieron de `inner_validation_split()` (últimos 28 días del train). El test se usó solo para medir.

---

## 5. Pistas para tus features (del EDA y de los residuos)

1. **El rezago de 168 h es el más valioso.** La autocorrelación a 168 h (0.84–0.92) supera a la de 24 h (0.69–0.77), y los residuos del SARIMAX todavía muestran estructura en 24 y 168.
2. **Feriados y "una semana después de un feriado".** Un feriado laborable baja la demanda 24 % (32 % en TransnetBW), y copiar la semana anterior multiplica el error por 6.6 tanto en el feriado como siete días después.
3. **El pronóstico del operador es la mejor exógena**, pero viene sesgado en TenneT (subestima) y en 50Hertz (sobreestima). Tu ablación con y sin ella va a ser muy informativa.
4. **50Hertz cambió de nivel** (+20.6 % entre 2015 y 2018). Un escalado por zona ajustado solo con el train del fold es imprescindible para el modelo global.
5. **Piso de error ≈ 3.5 % de la demanda.** Un MAE muy por debajo en el backtest sería señal de fuga.

---

## 6. Deudas abiertas y avisos

- **Estacionalidad semanal en SARIMA:** no se incluyó por costo (un ajuste con rezago 168 superó los 8 minutos). Documentado en D7.
- **TenneT:** ningún modelo con la exógena supera al Seasonal Naive 168. Queda abierto si una corrección del sesgo del operador lo resolvería.
- **50Hertz con ventana corta:** el EDA sugirió que una ventana de entrenamiento reciente podría convenirle; no se probó por separado (todos los modelos usan 365 días o toda la historia).
- **Intervalos gaussianos:** los residuos del SARIMAX tienen colas pesadas (curtosis 6.1) y varianza cambiante; la cobertura agregada cumple, pero puede fallar en momentos difíciles. Es material para Diego (Kupiec por segmento, cuantílico).
- **Correcciones a `PROYECTO.md`:** (1) los nulos están en el pronóstico del operador, no en la demanda; (2) la caída de 2020 es de 4.9 % comparando enero a septiembre de ambos años; (3) pico/valle y laborable/domingo son 1.47 y 1.28 con hora local de Berlín. Conviene actualizar el documento.
- **`save_predictions` guarda con 2 decimales.** No cambia el contrato; solo reduce el tamaño de los archivos.

Cualquier duda, me escribes. ¡Éxitos con el ML!

— Adrián
