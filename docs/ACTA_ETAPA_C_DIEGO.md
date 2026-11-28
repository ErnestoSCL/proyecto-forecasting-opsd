# Acta de Entrega y Certificación · Etapa C (Diego)

- **Proyecto:** Pronóstico probabilístico de la demanda eléctrica horaria en Alemania (OPSD 2015–2020)
- **Responsable de Etapa C:** Diego (Rol C · Probabilístico, MLOps, Informe Final y Presentación Ejecutiva)
- **Rama de trabajo:** `etapa-c-diego` (creada desde `main` en commit base `156d800`)
- **Fecha de verificación:** 22 de noviembre de 2026 (entrega oficial: 30 de noviembre de 2026)

---

## 1. Certificación de Gates (G0 a G5) con Evidencia

| Gate | Alcance | Estado | Evidencia verificada |
|---|---|---|---|
| **G0** | Sincronización, rama `etapa-c-diego`, tests base y auditoría de CSV previos | **PASS** | Base `156d800`, 121 tests previos pasando, 14 archivos CSV de etapas A y B validados con `validate_predictions()` (69,480 filas c/u). |
| **G1** | Métricas probabilísticas (`pinball_loss`, `crps_approx`, `kupiec_test`), motor `lgbm_quantile` y tests unitarios | **PASS** | `src/metrics.py`, `src/probabilistic.py` y 14 tests nuevos en `tests/test_probabilistic.py` (incluye extremos `x=0`, `x=n`, cruces de cuantiles, DST marzo/octubre, causalidad anti-leakage y reproducibilidad `SEED=42`). |
| **G2** | Backtesting de 19 folds × 5 cuantiles de `LGBM_quantile` y registro de cruces y tiempos | **PASS** | `outputs/predictions/LGBM_quantile.csv` (69,480 filas, 0 NaN, 0 cruces post-corrección), `outputs/quantile_crossings.csv` (4,611 / 69,480 filas con cruce previo = 6.636 %) y `outputs/train_times.csv` (95 filas nuevas para `LGBM_quantile`). |
| **G3** | Evaluación de intervalos (`evaluate_intervals`), Kupiec, `drift_report` COVID-19, `plot_coverage_by_model` y selección por caso | **PASS** | `src/plots.py`, `outputs/intervals_main.csv`, `outputs/intervals_drift.csv`, `outputs/intervals_by_fold.csv`, `outputs/drift_report.csv`, `outputs/results_all_main.csv`, `outputs/results_all_drift.csv`, `outputs/best_by_case_final.csv` y 7 figuras en `outputs/figures/`. |
| **G4** | Ejecución y validación de `04_probabilistico_mlops.ipynb` y `05_informe_final.ipynb`, `reports/model_card.md` y presentación ejecutiva (12 diapositivas) | **PASS** | Notebooks `04` (13 celdas de código, 28.56 s) y `05` (16 celdas de código, 23.52 s) ejecutados celda por celda sin errores con `RECALCULAR=False`; `reports/model_card.md` completo; `reports/presentacion/presentacion_ejecutiva_opsd.md` y `.html` validados con enlaces e imágenes existentes. |
| **G5** | Suite completa `pytest`, auditoría de los 15 CSV (1,042,200 filas), `requirements.lock.txt`, `README.md` y acta de entrega en `etapa-c-diego` | **PASS** | `135 passed` en `pytest -q`, 15 archivos en `outputs/predictions/*.csv` (`ARCHIVOS_CON_ERRORES=0`), `requirements.lock.txt` congelado y preservación íntegra verificada por hash SHA-256. |

---

## 2. Registro de Ejecución Secuencial de Notebooks (Sin Reentrenar Modelos)

Ambos notebooks de la Etapa C se ejecutaron secuencialmente con `RECALCULAR = False` y límite estricto de 90 segundos por celda, preservando intactos los 63 archivos existentes en `outputs/` y `reports/`:

### 2.1 `notebooks/04_probabilistico_mlops.ipynb` (22 celdas totales · 13 celdas de código · 28.56 s)

| Celda | ID | Tipo | Tiempo | Salidas generadas | Resumen de ejecución |
|---:|---|---|---:|---|---|
| 2/22 | `92c38f50` | código (#1) | 2.43 s | stdout | Carga panel (252,000 filas), 19 folds congelados y escalas MASE de train. |
| 4/22 | `9f97383a` | código (#2) | 0.34 s | stdout + 1 tabla | `run_or_load("LGBM_quantile", recalculate=False)`: 69,480 filas validadas; cruces previos: 4,611 / 69,480 (6.636 %). |
| 6/22 | `2e705d5c` | código (#3) | 13.51 s | stdout + 2 tablas | `evaluate_intervals` y `summarize` de los 12 modelos principales en 2019 (`DE` y media 4 zonas TSO). |
| 7/22 | `98a72737` | código (#4) | 0.85 s | 1 figura | `plot_coverage_by_model(ev_2019)` (cobertura empírica 80 % y 95 % vs nominal). |
| 9/22 | `8ff980cf` | código (#5) | 4.59 s | 1 figura | `plot_forecast_with_interval` para `LGBM_quantile` en las 4 zonas TSO con bandas 80/95 % y violaciones en rojo. |
| 11/22 | `1c00c34a` | código (#6) | 0.04 s | stdout + 3 tablas | Tablas de p-valores descriptivos de Kupiec 95 % y tasas de violación superior e inferior por zona. |
| 12/22 | `95cacb22` | código (#7) | 2.22 s | stdout + 2 tablas | Concentración de violaciones superiores por tipo de hora (Punta 08–19h Berlín vs Valle) y tipo de día. |
| 13/22 | `ff6e03c7` | código (#8) | 0.62 s | 1 figura | Perfil horario en `DE` (2019) de MAE y tasa de violaciones superiores al 95 %. |
| 15/22 | `9fe2e950` | código (#9) | 0.02 s | stdout + 2 tablas | Pinball loss en los 5 cuantiles y `crps_approx` (distinguiendo `direct_quantiles` de `band_endpoints_approx`). |
| 17/22 | `f2c2513b` | código (#10) | 1.47 s | stdout + 1 tabla + 1 figura | Robustez mensual en los 19 folds: ganadores por fold y evolución de MAE y cobertura 80 % en `DE`. |
| 19/22 | `73fada3a` | código (#11) | 0.82 s | stdout + 2 tablas | `drift_report(preds_all)`: comparación limpia 2019 (12 folds) vs COVID-19 mar–sep 2020 (7 folds). |
| 20/22 | `bff37018` | código (#12) | 1.56 s | 1 figura | Pronósticos con bandas 80/95 % y violaciones durante el confinamiento (abril 2020) para `ENTSOE`, `SARIMAX` y `LGBM_quantile`. |
| 22/22 | `8cfc6e6b` | código (#13) | 0.04 s | stdout + 1 tabla | Simulación del plan de monitoreo MLOps (alertas de cobertura 80 %, drift de MAE > 25 % y déficit > 4 %). |

### 2.2 `notebooks/05_informe_final.ipynb` (33 celdas totales · 16 celdas de código · 23.52 s)

| Celda | ID | Tipo | Tiempo | Salidas generadas | Sección del Informe Final cubierta |
|---:|---|---|---:|---|---|
| 2/33 | `6547aed3` | código (#1) | 3.80 s | — | Configuración, carga del panel, folds, escalas MASE, 12 modelos y tiempos de entrenamiento. |
| 5/33 | `8aaf45fa` | código (#2) | 0.41 s | stdout + 1 tabla | **Sección 2 (Problema y datos):** Matriz de disponibilidad ex-ante de covariables (`covariate_availability()`). |
| 8/33 | `f5d57578` | código (#3) | 1.50 s | stdout + 5 tablas | **Sección 4 (Métricas generales):** Tablas completas de los 12 modelos en 2019 (`main`) y 2020 (`drift`). |
| 10/33 | `793ae38b` | código (#4) | 1.46 s | 2 figuras | **Sección 5 (Gráficos 5.1 y 5.2):** Series con bandas y violaciones en rojo; cobertura empírica vs nominal. |
| 11/33 | `72c1c5f2` | código (#5) | 1.73 s | 1 figura | **Sección 5 (Gráficos 5.3 y 5.4):** Perfil horario de MAE en Berlín y comparación 2019 vs COVID 2020. |
| 13/33 | `eea25202` | código (#6) | 7.40 s | stdout + 1 tabla | **Sección 6 (`best_by_case`):** Tabla resumen general de ganadores por MAE y por cobertura 95 %. |
| 15/33 | `e3b500f2` | código (#7) | 0.30 s | stdout + 2 tablas + 1 figura | **Caso 6.1 (Por zona):** Comparación en las 5 series (2019 y 19 folds) y gráfico de MASE por zona. |
| 17/33 | `266973eb` | código (#8) | 1.13 s | 1 tabla + 1 figura | **Caso 6.2 (Por tipo de hora):** Desempeño puntual y violaciones superiores en Punta (08–19h) vs Valle. |
| 19/33 | `a97e7fdf` | código (#9) | 0.25 s | 1 tabla + 1 figura | **Caso 6.3 (Por tipo de día):** Laborables (`LGBM_global`) frente a Feriados y Fines de semana (empate práctico `LGBM_quantile` / `LGBM_global`). |
| 21/33 | `9430fc36` | código (#10) | 0.52 s | stdout + 2 tablas + 1 figura | **Caso 6.4 (2019 vs COVID 2020):** Empate de `LGBM_quantile` y `LGBM_global` en zonas TSO y liderazgo de `SARIMAX` en `DE`. |
| 23/33 | `4a5688c3` | código (#11) | 0.36 s | 1 tabla + 1 figura | **Caso 6.5 (Por tipo de decisión):** Despacho base ($P_{50}$ / CRPS) frente a dimensionamiento de reserva al 95 %. |
| 25/33 | `5daadf72` | código (#12) | 1.20 s | 1 tabla + 1 figura | **Caso 6.6 (Por recursos):** Frontera MAE vs tiempo de entrenamiento declarando hardware CPU vs GPU. |
| 27/33 | `3e8667aa` | código (#13) | 0.03 s | stdout + 2 tablas | **Caso 6.7 (Frente a ENTSO-E):** Evaluación exclusiva sobre `outputs/results_justo.csv` (D-1 08:00 UTC, 17–40 h). |
| 28/33 | `0256be24` | código (#14) | 1.43 s | 1 figura | **Caso 6.7 (Anticipación):** Curva de MAE por hora de anticipación (1–24 h principal vs 17–40 h justo). |
| 30/33 | `126abc79` | código (#15) | 0.56 s | stdout + 1 tabla | **Sección 7 (Impacto económico bajo escenario):** Costo asimétrico supuesto (65 €/MWh déficit, 35 €/MWh exceso) separando `DE` de las 4 zonas TSO. |
| 33/33 | `b508c39e` | código (#16) | 1.42 s | stdout + 1 tabla | **Sección 9 (Reproducibilidad):** Verificación final del contrato `validate_predictions()` sobre los 15 CSV (1,042,200 filas). |

---

## 3. Tiempos de Entrenamiento y Contexto de Hardware (`outputs/train_times.csv`)

Para evitar falsa comparabilidad entre arquitecturas entrenadas en GPU y CPU, se documenta el tiempo acumulado en `outputs/train_times.csv` (19 folds × 5 series = 95 registros por modelo) junto con su modo de ejecución:

| Modelo | Etapa | Segundos acumulados (`train_times.csv`) | Tiempo de reloj aprox. | Hardware y configuración |
|---|---|---:|---:|---|
| `ENTSOE` | A | 0.65 s | 0.7 s | CPU (lectura + cuantiles empíricos de train) |
| `SNaive24` | A | 0.70 s | 0.7 s | CPU (rezago 24 h + cuantiles empíricos de train) |
| `SNaive168` | A | 0.75 s | 0.8 s | CPU (rezago 168 h + cuantiles empíricos de train) |
| `LSTM` | B | 40.28 s | ~40 s | **GPU NVIDIA RTX 5070 Ti** (19 ajustes globales, sin reajuste final) |
| `NBEATS` | B | 61.69 s | ~62 s | **GPU NVIDIA RTX 5070 Ti** (19 ajustes globales, sin reajuste final) |
| `ETS` | A | 95.17 s | ~95 s | CPU (1 hilo, 95 ajustes con ventana de 365 días) |
| `LGBM_local` | B | 150.25 s | ~45 s | CPU (4 procesos en paralelo, 95 ajustes con reajuste final) |
| `LGBM_global_sin_tso` | B | 155.41 s | ~45 s | CPU (4 procesos en paralelo, 19 ajustes globales) |
| `LGBM_global_justo` | B | 188.41 s | ~52 s | CPU (4 procesos en paralelo, 19 ajustes globales, `min_lag=48`) |
| `LGBM_global` | B | 199.72 s | ~55 s | CPU (4 procesos en paralelo, 19 ajustes globales) |
| `ARIMA` | A | 205.21 s | ~3.4 min | CPU (1 hilo, 95 ajustes AR[1,2,3,23..26]) |
| `SARIMA` | A | 369.98 s | ~6.2 min | CPU (1 hilo, 95 ajustes SARIMA(1,0,1)(1,0,0,24)) |
| `SARIMAX` | A | 880.78 s | ~14.7 min | CPU (1 hilo, 95 ajustes con `tso_forecast`) |
| `SARIMAX_justo` | B | 892.34 s | ~14.9 min | CPU (1 hilo, filtrado con `FAIR_GAP=16`) |
| `LGBM_quantile` | C | 9,135.64 s* | **~2,328 s (~38.8 min)** | CPU (`N_JOBS=4` folds en paralelo × `LGBM_THREADS=4`, 19 folds × 5 cuantiles = 95 modelos globales con early stopping + refit) |

*(\*En `LGBM_quantile`, cada fold entrena 5 modelos globales —uno por cuantil— y al correr 4 folds en paralelo con `joblib`, la suma de `perf_counter()` de los 19 folds es 9,135.64 s mientras que el tiempo real de reloj fue ~38.8 minutos).*

---

## 4. Inventario de Entregables de la Etapa C

1. **Código fuente y pruebas:**
   - `src/metrics.py`: `pinball_loss`, `crps_approx` (con bandera `scaled`) y `kupiec_test` (LR POF estable en bordes).
   - `src/probabilistic.py`: `fix_quantile_crossing`, `fit_lgbm_quantile_one`, `lgbm_quantile_fold`, `lgbm_quantile`, `evaluate_intervals` y `drift_report`.
   - `src/plots.py`: `plot_coverage_by_model`.
   - `tests/test_probabilistic.py`: 14 pruebas unitarias y de integración sobre funciones probabilísticas, bordes DST, causalidad y contrato.
2. **Predicciones, tablas y figuras (`outputs/`):**
   - `outputs/predictions/LGBM_quantile.csv` (69,480 filas validadas).
   - `outputs/quantile_crossings.csv`, `outputs/intervals_main.csv`, `outputs/intervals_drift.csv`, `outputs/intervals_by_fold.csv`, `outputs/drift_report.csv`, `outputs/results_all_main.csv`, `outputs/results_all_drift.csv`, `outputs/best_by_case_final.csv`, `outputs/train_times.csv`.
   - 7 figuras nuevas en `outputs/figures/`: `cobertura_por_modelo_2019.png`, `lgbm_quantile_bandas_4_zonas_2019-11.png`, `mejor_modelo_bandas_5_zonas_2019-11.png`, `perfil_hora_error_violaciones_DE_2019.png`, `robustez_por_fold_DE.png`, `drift_covid_2019_vs_2020_DE.png`, `drift_covid_bandas_DE_2020-04.png`.
3. **Notebooks ejecutados y validados (`notebooks/`):**
   - `notebooks/04_probabilistico_mlops.ipynb`
   - `notebooks/05_informe_final.ipynb`
4. **Informes, Model Card, Presentación y Reproducibilidad:**
   - `reports/model_card.md`
   - `reports/presentacion/presentacion_ejecutiva_opsd.md` (12 diapositivas en Markdown)
   - `reports/presentacion/presentacion_ejecutiva_opsd.html` (12 diapositivas en HTML listo para exportar a PDF/impresión)
   - `requirements.lock.txt`
   - `README.md`
   - `docs/ACTA_ETAPA_C_DIEGO.md`
