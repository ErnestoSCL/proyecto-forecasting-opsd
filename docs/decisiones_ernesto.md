# Registro de decisiones · Etapa B (Ernesto)

Decisiones de features y modelado de la etapa 2, con su evidencia. Sirve para el informe final (sección 3, Método) y para la entrega a Diego. Las decisiones D1 a D8 de la etapa A siguen vigentes (`docs/decisiones_adrian.md`).

---

## E1 · Features del pipeline

**Se aplica en:** `src/features.py` (todos los modelos de ML y el cuantílico de Diego).

**Decisión.** Por cada zona y hora objetivo `t`:

| Grupo | Features | Por qué |
|---|---|---|
| Rezagos | `lag_24`, `lag_48`, `lag_168` | El ACF del EDA marca 24 y 168 h; 168 h es el rezago más valioso (pista 1 de Adrián) |
| Ventanas | media, desviación, mínimo y máximo de 24 y 168 h, terminadas en `t - 24 h` | Nivel y variabilidad recientes sin mirar el futuro |
| Calendario | seno y coseno de hora, día de semana y mes en hora de Berlín; fin de semana; feriado nacional; feriado 7 días antes | La demanda sigue el horario local; copiar la semana anterior falla también la semana después de un feriado (pista 2) |
| Operador | `tso_forecast` de la hora objetivo y su error de hace 24 h | Es la mejor exógena (se publica antes del día) y su error pasado permite corregir el sesgo |

**Evidencia.** Importancia por ganancia en el fold 2019-12: `tso_forecast` 44 %, `lag_168` 15 %, `lag_24` 6 %, error del operador 4 %. Por permutación: `tso_forecast`, `lag_24`, `dow_sin` y luego `lag_168` (`outputs/feature_importance.csv`).

**Límite.** Solo se marcaron como feriado los nacionales (`is_holiday = 1`). Todos los días se usan; los feriados regionales (por estado) quedan con `is_holiday = 0`, como días normales, porque los límites de las zonas de transmisión no coinciden con los de los estados.

---

## E2 · Lag mínimo según el escenario

**Decisión.** Escenario principal (emisión D 00:00 UTC): lag mínimo 24 h. Escenario justo (emisión D-1 08:00 UTC): lag mínimo 48 h (`lags_for(48) = [48, 72, 168]`), porque para las 10:00 del día D un rezago de 24 h apunta a las 10:00 de D-1, que todavía no se observó.

**Evidencia.** `test_future_change_does_not_alter_past_features` (24 h) y `test_fair_scenario_has_no_leakage` (48 h).

---

## E3 · Escala por zona aprendida en el train

**Decisión.** `FeaturePipeline.fit` guarda la media de la demanda de cada zona en el train del fold; todas las columnas en MW se dividen por ella. Las features de calendario no se escalan.

**Por qué.** Permite un modelo global con series de 7,000 a 56,000 MW, y absorbe el cambio de nivel de 50Hertz (+20.6 % entre 2015 y 2018, pista 4). Se reaprende en cada fold, nunca con el test (`test_pipeline_fit_ignores_test_block`).

---

## E4 · Hiperparámetros de LightGBM y early stopping

**Decisión.** Pérdida L1 (la misma métrica que el MAE), `learning_rate=0.05`, `num_leaves=63`, `min_child_samples=50`, submuestreo de filas y columnas de 0.8. El número de árboles se elige por fold con *early stopping* (100 rondas) en la validación interna de 28 días; luego se reajusta con todo el train.

**Por qué.** Es la receta estándar de la monografía (cap. 5) con un único hiperparámetro elegido por datos: elegirlo en la validación interna respeta el protocolo D2. No se hizo búsqueda en grilla: el costo no se justifica frente a la diferencia entre familias.

---

## E5 · Modelo global sobre 5 series

**Decisión.** El LightGBM global y los modelos de DL entrenan con las 4 zonas y el total nacional.

**Por qué.** Así el total nacional se pronostica directamente y es comparable con la etapa A. **Evidencia:** el global supera al local (MASE medio 0.537 frente a 0.562), sobre todo en DE (1,037 frente a 1,141 MW).

---

## E6 · Intervalo conformal con la validación interna

**Decisión.** El intervalo de LightGBM, LSTM y N-BEATS usa los cuantiles empíricos de los residuos del modelo en los 28 días de validación interna (`empirical_interval` de Adrián).

**Evidencia y costo.** La cobertura al 95 % nominal queda entre 0.90 y 0.93 (algo angosta). No se ajustó el largo del bloque mirando el test, porque eso sería elegir con el test. La calibración fina queda para el modelo cuantílico de Diego.

---

## E7 · Arquitectura de deep learning

**Decisión.** Un modelo global por fold con 168 h de entrada y 24 h de salida, más las variables conocidas de las horas objetivo (calendario y pronóstico del operador):

* **LSTM:** una capa de 64 unidades; su último estado se concatena con las variables futuras y pasa por una capa densa.
* **N-BEATS:** tres bloques genéricos de cuatro capas de 256 unidades, con las variables futuras concatenadas (estilo N-BEATSx).

Pérdida L1, Adam, hasta 30 épocas con *early stopping* (paciencia 5) en la validación interna. Sin reajuste final con todo el train. Semilla 42. Usa la GPU si está disponible (2 a 3 s por fold en una RTX 5070 Ti).

**Evidencia.** Ninguno supera al LightGBM global salvo la LSTM en TenneT (440 frente a 444). Con GPU entrenan en 40 s (LSTM) y 62 s (N-BEATS) para los 19 folds. Coincide con el capítulo 7 de la monografía.

---

## E8 · Escenario de comparación justa

**Decisión.** Emisión el día D-1 a las 08:00 UTC con datos hasta las 07:00 (`FAIR_GAP = 16`): `SARIMAX_justo` (mismo modelo de Adrián con la predicción dinámica iniciada 16 h antes) y `LGBM_global_justo` (lag mínimo 48 h). `SNaive168` y `ENTSOE` no cambian.

**Evidencia.** `outputs/results_justo.csv`: el LightGBM global le gana al operador en 4 de 5 zonas y empata en Amprion; el SARIMAX pierde su ventaja (en TenneT queda peor que el operador). Detalle en `outputs/figures/error_por_anticipacion.png`.
