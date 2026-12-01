# Pronóstico de la demanda eléctrica horaria en Alemania

Proyecto final integrador del curso **Forecasting de Series Temporales: de modelos paramétricos a Deep Learning en producción**.

**Autores:** Adrián Alfredo Huaranga Jonda · Ernesto Saniel Castro Lozano · Diego Ricardo Di Natale Rios

> **Pregunta central:** bajo una validación temporal correcta, ¿qué familia de modelos produce el mejor pronóstico *day-ahead* de la demanda eléctrica por zona de transmisión en Alemania, y sus intervalos de predicción cumplen la cobertura que prometen?

## Resumen

Los operadores de red deben programar generación y reserva con un día de anticipación. Subestimar la demanda implica riesgo de déficit; sobreestimarla, costo de generación ociosa. Por eso no basta un valor puntual: se necesita un **rango con probabilidad declarada** y verificar cuántas veces el valor real cae dentro (**coberturas**) o fuera (**violaciones**).

### Extensión respecto al análisis de clase

El dataset OPSD Germany se usó en la semana 6 del curso (capítulo 7 de la monografía) solo para la carga **nacional**, con pronóstico **puntual** (LSTM vs. LightGBM). Este proyecto lo extiende con:

1. **Panel de 4 zonas de transmisión** (50Hertz, Amprion, TenneT, TransnetBW) con modelo global.
2. **Salida probabilística** evaluada con cobertura empírica y violaciones superior/inferior.
3. **SARIMAX con exógena disponible ex-ante** (el pronóstico day-ahead del operador), no un escenario oracle.
4. **Benchmark contra el pronóstico oficial de ENTSO-E**.
5. **Concept drift real**: caída de demanda por COVID-19 en 2020.

## Alcance

| Aspecto | Decisión |
|---|---|
| Dataset | OPSD Germany (`data/germany_energy.csv`, ver `data/README_dataset.md`) |
| Series | Carga de 4 zonas TSO + total nacional |
| Frecuencia / horizonte | Horaria / 24 h day-ahead |
| Periodo | 2015 – sep 2020; backtesting principal en 2019, prueba de drift en 2020 |
| Validación | Walk-forward con origen mensual y embargo de 24 h |
| Modelos | Seasonal Naive 24/168, ETS, ARIMA, SARIMA, SARIMAX, LightGBM local, LightGBM global, LSTM, N-BEATS, LightGBM cuantílico |
| Métricas puntuales | MAE (MW), MASE, comparación vs. pronóstico ENTSO-E |
| Métricas probabilísticas | Cobertura empírica, violaciones (superior/inferior), ancho medio, pinball loss, CRPS aprox., test de Kupiec |

**Fuera de alcance:** precio day-ahead y columnas `DE_LU_*` (cobertura < 35 % del periodo), generación solar/eólica *observada* como predictor (sería oracle), DeepAR, TFT completo, GPU, reconciliación jerárquica (extensión opcional).

## Estructura del repositorio

```
proyecto-forecasting-opsd/
├── data/                  # CSV curado + receipt + ficha del dataset
├── src/                   # código modular reutilizable
│   ├── schema.py          # formato común de predicciones (contrato entre etapas)
│   ├── data.py            # carga, índice UTC, contrato de datos, imputación causal
│   ├── validation.py      # folds walk-forward con embargo
│   ├── metrics.py         # MAE, MASE, cobertura, violaciones, pinball, CRPS, Kupiec
│   ├── plots.py           # serie + banda de intervalo + violaciones
│   ├── models_stats.py    # SNaive, ETS, ARIMA, SARIMA(X)
│   ├── features.py        # lags, ventanas causales, codificación cíclica, feriados
│   ├── models_ml.py       # LightGBM local y global
│   ├── models_dl.py       # LSTM, N-BEATS
│   └── probabilistic.py   # LightGBM cuantílico y evaluación probabilística
├── notebooks/             # análisis por etapa + informe final
├── outputs/
│   ├── predictions/       # predicciones en formato común (handoff entre etapas)
│   └── figures/
├── reports/               # model card y presentación ejecutiva
├── docs/                  # PROYECTO.md (detalle), PLAN.md (relevo), tareas/ (una lista por integrante)
└── tests/                 # pruebas de contrato y anti-leakage
```

## Instalación

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
jupyter lab
```

Resultado esperado de `pytest`: **135 passed, 0 skipped** (incluye contrato de datos SHA-256, validación walk-forward, 6 pruebas anti-leakage de features, escenario justo, modelos estadísticos/ML/DL, métricas probabilísticas `pinball_loss` / `crps_approx` / `kupiec_test` y motor cuantílico `lgbm_quantile`).

Con `RECALCULAR = False` (por defecto en los notebooks `02`, `03` y `04`), todos los notebooks leen las 15 tablas de predicciones validadas de `outputs/predictions/*.csv` (69,480 filas por archivo; 1,042,200 filas en total) y se ejecutan de principio a fin en pocos minutos en CPU sin requerir GPU.

### PyTorch en CPU

La GPU es opcional: `src/models_dl.py` usa CUDA si está disponible y, si no, la CPU (los notebooks con `RECALCULAR = False` no la necesitan). Para entrenar LSTM y N-BEATS en una GPU NVIDIA reciente (serie RTX 50, CUDA 12.8 o superior):

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Sin GPU: en Windows y macOS, `pip install -r requirements.txt` ya instala la versión de CPU. En Linux, `pip` descarga por defecto la versión con CUDA (varios GB); para evitarlo, instalar PyTorch primero desde el índice de CPU y después el resto:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

PyTorch solo lo usan `src/models_dl.py` (LSTM y N-BEATS). Las etapas de datos y modelos estadísticos funcionan sin él.

### Verificar la integridad del dataset

Linux / macOS:

```bash
sha256sum data/germany_energy.csv
```

Windows PowerShell:

```powershell
Get-FileHash data\germany_energy.csv -Algorithm SHA256
```

Esperado: `b0aa46353d19a7c0d398f737b22ea4bf7a3041666ebfe208de3c7dc9782665ec`. `tests/test_contract.py` hace esta misma verificación.

**Importante en Windows:** el repositorio fija los finales de línea en `.gitattributes`. No abrir ni guardar el CSV con Excel: cambia el archivo y el hash deja de coincidir.

## Orden de ejecución

1. `notebooks/01_eda.ipynb` — Contrato de datos UTC, descomposición MSTL, estacionariedad, feriados y efecto COVID-19 (Etapa A).
2. `notebooks/02_modelos_estadisticos.ipynb` — Baselines (`SNaive24`, `SNaive168`, `ENTSOE`), `ETS`, `ARIMA`, `SARIMA` y `SARIMAX` (Etapa A).
3. `notebooks/03_modelos_ml_dl.ipynb` — Pipeline sin fugas (`make_fold_dataset`), `LGBM_local`, `LGBM_global`, `LSTM`, `NBEATS`, ablación sin TSO y escenario justo D-1 08:00 UTC (Etapa B).
4. `notebooks/04_probabilistico_mlops.ipynb` — `LGBM_quantile`, corrección de cruces, evaluación de intervalos (80 % y 95 %), Kupiec POF, Pinball, CRPS, drift COVID-19 y monitoreo MLOps (Etapa C).
5. `notebooks/05_informe_final.ipynb` ← **documento evaluado** (integra las etapas A, B y C con las secciones 1 a 9 y selección del mejor modelo según cada caso).

## Resultados principales (Backtesting Walk-Forward: 19 folds mensuales)

### 1. Comparación en los 12 folds principales de 2019 (`main`, $n = 8,760\text{ h}$ por zona)

| Modelo | Familia (Etapa) | MAE `DE` (MW) | MASE `DE` | MAE Medio 4 Zonas TSO (MW) | MASE Medio 4 TSOs | Cobertura 95 % (`DE` / 4 TSOs) | Ancho 95 % `DE` (MW) | CRPS aprox. `DE` (MW) | Tiempo Total 19 Folds (Hardware) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`LGBM_global`** | ML Global (B) | **1,036.9** | **0.437** | **395.7** | 0.563 | 0.905 / 0.920 | **4,949.6** | 247.7 | 199.7 s (CPU, 4x) |
| **`LGBM_quantile`** | Probabilístico (C) | 1,040.7 | 0.439 | 395.6 | **0.562** | 0.910 / 0.883 | 5,477.6 | **247.2** | 2,328 s reloj / 9,135.6 s CPU-zonas |
| **`LGBM_local`** | ML Local (B) | 1,141.1 | 0.481 | 406.2 | 0.582 | 0.908 / 0.916 | 5,132.6 | 266.4 | 150.2 s (CPU, 4x) |
| **`SARIMAX`** | Estadístico Exóg. (A) | 1,117.1 | 0.471 | 544.8 | 0.794 | **0.956 / 0.940** | 5,862.0 | 255.3 | 880.8 s (CPU, 1 hilo) |
| **`LSTM`** | Deep Learning (B) | 1,223.1 | 0.516 | 442.7 | 0.632 | 0.906 / 0.919 | 6,044.4 | 310.7 | 40.3 s (GPU RTX 5070 Ti) |
| **`NBEATS`** | Deep Learning (B) | 1,440.8 | 0.607 | 477.5 | 0.679 | 0.896 / 0.905 | 6,000.0 | 349.7 | 61.7 s (GPU RTX 5070 Ti) |
| **`ENTSOE`** | Referencia Oficial (A) | 1,989.2 | 0.839 | 765.1 | 1.129 | 0.941 / 0.940 | 8,283.1 | 409.1 | 0.65 s (CPU) |
| **`SNaive168`** | Baseline Semanal (A) | 2,558.1 | 1.080 | 780.9 | 1.116 | 0.945 / 0.949 | 18,027.8 | 732.1 | 0.75 s (CPU) |
| **`ARIMA`** | Espacio de Estados (A) | 3,677.7 | 1.549 | 995.3 | 1.427 | 0.902 / 0.907 | 19,313.2 | 957.2 | 205.2 s (CPU) |
| **`SARIMA`** | Espacio de Estados (A) | 3,898.9 | 1.642 | 1,078.3 | 1.538 | 0.897 / 0.904 | 20,228.3 | 1,072.2 | 370.0 s (CPU) |
| **`ETS`** | Espacio de Estados (A) | 3,954.1 | 1.666 | 1,051.1 | 1.508 | 0.860 / 0.873 | 16,296.1 | 954.9 | 95.2 s (CPU) |
| **`SNaive24`** | Baseline Diario (A) | 4,557.7 | 1.919 | 1,212.5 | 1.738 | 0.949 / 0.950 | 31,710.2 | 1,183.7 | 0.70 s (CPU) |

### 2. Mejor modelo según cada caso (`best_by_case`, Sección 6 del Informe Final)

- **Por zona (Caso 6.1):** `LGBM_global` gana en `DE` (1,036.9 MW en 2019; 1,059.7 en 19 folds) y `transnetbw` (186.8 MW); en `50hertz` empatan `LGBM_quantile` y `LGBM_global` (457.0 / 459.3 MW en 2019; 431.4 / 432.9 en 19 folds); `SARIMAX` gana en `amprion` (424.9 MW en 2019; 459.4 en 19 folds); y en `tennet` gana `LSTM` con TSO en 2019 (440.1 vs 443.9 MW de `LGBM_global`), pero sin la exógena sesgada del operador `LGBM_global_sin_tso` reduce el MAE a **414.2 MW**.
- **Por tipo de hora (Caso 6.2) y tipo de día (Caso 6.3):** `LGBM_global` lidera en horas punta (582.6 MW), horas valle (473.7 MW) y días laborables (547.7 MW), mientras que en **feriados nacionales** (644.2 / 650.0 MW) y **fines de semana** (470.1 / 470.6 MW) `LGBM_quantile` y `LGBM_global` empatan en la práctica (menos del 1 % de diferencia).
- **Normal (2019) vs. COVID-19 (mar–sep 2020, Caso 6.4):** En las 4 zonas TSO, `LGBM_quantile` y `LGBM_global` mantienen el menor MAE en 2020 y mejoran su cobertura 95 %; en el agregado nacional `DE`, `SARIMAX` pasa al 1.er lugar en 2020 (**1,011.8 MW**, −9.4 %) gracias a la actualización horaria del filtro de estado.
- **Por decisión operativa (Caso 6.5) y recursos (Caso 6.6):** Para generación base puntual ($P_{50}$ / CRPS), usar `LGBM_global` o `LGBM_quantile`; para dimensionar banda de reserva al 95 % calibrada (cobertura 0.952–0.962 en 4 series con ancho moderado), usar `SARIMAX`.
- **Frente al operador ENTSO-E en igualdad de información (Caso 6.7, `outputs/results_justo.csv`, emisión D-1 08:00 UTC, anticipación 17–40 h):** `LGBM_global_justo` supera al pronóstico oficial de ENTSO-E en **4 de las 5 zonas** (`DE`: −38.1 %, `50hertz`: −51.8 %, `tennet`: −55.6 %, `transnetbw`: −27.0 %) y empata en `amprion` (+1.7 %, donde gana `SARIMAX_justo` con 498.5 MW).

## Entregables

| # | Entregable | Ubicación |
|---|---|---|
| 1 | Repositorio modular, entorno y documentación | este repositorio |
| 2 | Feature engineering sin fugas | `src/features.py`, `tests/` |
| 3 | Backtesting walk-forward | `src/validation.py` |
| 4 | ≥ 3 familias de modelos | `src/models_*.py` |
| 5 | Salida probabilística | `src/probabilistic.py` |
| 6 | Model card | `reports/model_card.md` |
| 7 | Presentación ejecutiva | `reports/presentacion/` |

## Organización del equipo

Trabajo en relevo progresivo: **Adrián** (A) → **Ernesto** (B) → **Diego** (C), siguiendo el orden del curso. Detalle completo del proyecto en [`docs/PROYECTO.md`](docs/PROYECTO.md); resumen del relevo en [`docs/PLAN.md`](docs/PLAN.md).

| Integrante | Rol | Tareas |
|---|---|---|
| Adrián Alfredo Huaranga Jonda | A · Datos y base estadística | [`docs/tareas/ADRIAN.md`](docs/tareas/ADRIAN.md) |
| Ernesto Saniel Castro Lozano | B · Machine Learning y Deep Learning | [`docs/tareas/ERNESTO.md`](docs/tareas/ERNESTO.md) |
| Diego Ricardo Di Natale Rios | C · Probabilístico, MLOps y comunicación | [`docs/tareas/DIEGO.md`](docs/tareas/DIEGO.md) |

## Datos y licencia

Datos: Open Power System Data, *Time series* (versión 2020-10-06), derivados de ENTSO-E Transparency Platform. Atribución requerida según los términos de OPSD. Ver `data/README_dataset.md` y `data/germany_energy.csv.receipt.json`.

Referencia: Wiese, F., et al. (2019). Open Power System Data – Frictionless data for electricity system modelling. *Applied Energy, 236*, 401–409. https://doi.org/10.1016/j.apenergy.2018.11.097
