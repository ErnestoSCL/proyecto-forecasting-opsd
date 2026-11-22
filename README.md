# Pronóstico probabilístico de la demanda eléctrica horaria en Alemania

Proyecto final integrador del curso **Forecasting de Series Temporales: de modelos paramétricos a Deep Learning en producción**.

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

Resultado esperado de `pytest` mientras `src/features.py` no esté implementado: los tests de contrato pasan y los anti-leakage de `tests/test_features.py` aparecen como *skipped*.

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

1. `notebooks/01_eda.ipynb`
2. `notebooks/02_modelos_estadisticos.ipynb`
3. `notebooks/03_modelos_ml_dl.ipynb`
4. `notebooks/04_probabilistico_mlops.ipynb`
5. `notebooks/05_informe_final.ipynb` ← documento evaluado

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
| Adrián | A · Datos y base estadística | [`docs/tareas/ADRIAN.md`](docs/tareas/ADRIAN.md) |
| Ernesto | B · Machine Learning y Deep Learning | [`docs/tareas/ERNESTO.md`](docs/tareas/ERNESTO.md) |
| Diego | C · Probabilístico, MLOps y comunicación | [`docs/tareas/DIEGO.md`](docs/tareas/DIEGO.md) |

## Datos y licencia

Datos: Open Power System Data, *Time series* (versión 2020-10-06), derivados de ENTSO-E Transparency Platform. Atribución requerida según los términos de OPSD. Ver `data/README_dataset.md` y `data/germany_energy.csv.receipt.json`.

Referencia: Wiese, F., et al. (2019). Open Power System Data – Frictionless data for electricity system modelling. *Applied Energy, 236*, 401–409. https://doi.org/10.1016/j.apenergy.2018.11.097
