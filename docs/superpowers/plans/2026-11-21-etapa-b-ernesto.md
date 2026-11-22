# Etapa B (Ernesto) · Plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Superar (o explicar por qué no se supera) la vara estadística de la etapa A con LightGBM local y global, LSTM y N-BEATS, todos con intervalos conformales, más la ablación del pronóstico ENTSO-E y el escenario de comparación justa frente al operador.

**Architecture:** Un único pipeline de features sin fugas (`src/features.py`) alimenta a todos los modelos de ML; los modelos de DL usan ventanas día a día escaladas con la misma escala por zona. Cada modelo se corre fold a fold con los folds congelados de Adrián, devuelve el formato común de `src/schema.py` y registra tiempos con `save_train_times`. El notebook 03 solo orquesta, con el interruptor `RECALCULAR` de `run_or_load`.

**Tech Stack:** Python 3.11+, pandas, numpy, LightGBM 4, PyTorch 2 (CPU), statsmodels (solo para el SARIMAX del escenario justo), holidays, pytest.

**Spec:** `docs/tareas/ERNESTO.md` y `docs/PROYECTO.md` (secciones 4, 5 y 9). Contexto de la entrega anterior: `docs/ENTREGA_ETAPA_A.md`.

## Global Constraints

- Rama: `etapa-b-ernesto`. El merge a `main` se hace por PR al final.
- Folds: solo `load_folds()` de `src/validation.py` (19 folds: 12 `main` de 2019, 7 `drift` de 2020). Nunca recalcularlos.
- Protocolo D2: parámetros, escalas e hiperparámetros se estiman una vez por fold con datos `<= train_end`; el test solo se usa para medir.
- Escenario principal: emisión el día D a las 00:00 UTC, lag mínimo 24 h. Escenario justo: emisión D-1 08:00 UTC, último dato D-1 07:00 UTC, lag mínimo 48 h.
- Imputación de la exógena: `impute_panel(panel, train_end, seasonal_lag=168)` (decisión D1 de Adrián).
- Hiperparámetros: elegidos con `inner_validation_split()` (últimos 28 días del train), nunca con el test.
- Intervalos 80 % y 95 % para todos los modelos, con `empirical_interval()` de `src/intervals.py` sobre residuos del bloque de validación interna (método conformal).
- Formato de salida: `schema.PREDICTION_COLUMNS`, guardado con `save_predictions()`; tiempos con `save_train_times()`.
- Semilla `SEED = 42` en `random`, `numpy` y `torch`.
- Nombres de modelo: `LGBM_local`, `LGBM_global`, `LGBM_global_sin_tso`, `LSTM`, `NBEATS`, `SARIMAX_justo`, `LGBM_global_justo`.
- Ninguna columna de features puede contener la palabra `actual` (test existente).
- Los 4 tests de `tests/test_features.py` deben pasar **sin modificarlos**.
- Cada commit termina con la línea `Co-Authored-By` de la sesión.

## Review Focus

1. **Hora local en el calendario:** el 2019-12-24 23:00 UTC ya es 25 de diciembre en Berlín; `is_holiday` debe valer 1 en esa fila. → test en Task 1.
2. **Exógena faltante en el test** (2018-09-24 en TransnetBW y DE, y huecos sueltos): `X_test` no puede tener NaN tras `make_fold_dataset`. → test en Task 2.
3. **Zonas cruzadas al desescalar** el modelo global: cada predicción debe multiplicarse por la escala de su propia zona. → test en Task 2.
4. **Fuga en el escenario justo:** con `min_lag=48`, cambiar `y` en `t0` no puede alterar features hasta `t0 + 47 h`. → test en Task 1.
5. **Primeros días del histórico:** las filas de train sin 168 h de historia se descartan; las de test nunca quedan fuera (el conteo de filas de test por fold debe ser exactamente horas del fold × zonas). → test en Task 3.

---

## Archivos

| Archivo | Responsabilidad | Acción |
|---|---|---|
| `src/features.py` | Features sin estado, `FeaturePipeline`, `make_fold_dataset` | Implementar los stubs |
| `src/models_ml.py` | LightGBM con early stopping, intervalo conformal y ciclo por fold | Reemplazar stubs por `fit_lgbm` y `lgbm_fold` |
| `src/models_dl.py` | Ventanas día a día, LSTM, N-BEATS, entrenamiento y ciclo por fold | Reemplazar stubs |
| `src/validation.py` | Constante del escenario justo | Agregar `FAIR_GAP` y `fair_emissions` |
| `src/models_stats.py` | SARIMAX con emisión adelantada | Agregar parámetro `gap` (default 0, compatible) |
| `tests/test_features.py` | Anti-leakage existentes + nuevos | Agregar tests |
| `tests/test_models_ml.py`, `tests/test_models_dl.py`, `tests/test_fair.py` | Tests nuevos | Crear |
| `notebooks/03_modelos_ml_dl.ipynb` | Experimentos y tablas | Llenar el esqueleto |
| `docs/decisiones_ernesto.md`, `reports/borrador_informe_ernesto.md`, `docs/ENTREGA_ETAPA_B.md` | Documentación y entrega a Diego | Crear |

---

### Task 0: Entorno de la etapa

**Files:**
- Modify: `README.md` (sección Instalación)

- [ ] **Step 1:** Instalar dependencias en `.venv`: `python -m pip install -r requirements.txt`; si `torch` falla en Windows, `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.
- [ ] **Step 2:** Verificar: `python -c "import lightgbm, torch, holidays; print('ok')"` → `ok`.
- [ ] **Step 3:** `python -m pytest -q` → `96 passed, 3 skipped`.
- [ ] **Step 4:** Agregar al README la línea de instalación de PyTorch CPU.
- [ ] **Step 5:** Commit `chore: entorno de la etapa B (PyTorch CPU)`.

---

### Task 1: Features sin estado

**Files:**
- Modify: `src/features.py` (pasos sin estado)
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: panel long `zone, ds, y, tso_forecast` (de `data.build_panel`), `ds` en UTC.
- Produces:
  - `LAGS = [24, 48, 168]` (configuración principal; el test existente la lee).
  - `lags_for(min_lag: int) -> list[int]`: `[min_lag, min_lag + 24, 168]` → principal `[24, 48, 168]`, justo `[48, 72, 168]`.
  - `WINDOWS = [24, 168]`.
  - `build_features(panel, min_lag=24, use_tso=True) -> DataFrame` con `zone, ds, y` y las features, mismo número de filas y orden (`zone, ds`) que el panel.
  - Columnas de features: `lag_{k}`; `roll{w}_{mean,std,min,max}` sobre `y.shift(min_lag)`; `hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos` en hora de Berlín; `is_weekend`; `is_holiday` (feriado nacional, fecha local); `is_holiday_lag7` (feriado 7 días antes, pista 2 de Adrián); si `use_tso`: `tso_forecast` y `tso_error_lag{min_lag}` = `(y - tso_forecast).shift(min_lag)`.
  - Todo cálculo por zona (`groupby("zone")`), nunca mezclando series.

- [ ] **Step 1: Tests nuevos**

```python
def test_lags_for_scenarios():
    assert features.lags_for(24) == [24, 48, 168]
    assert features.lags_for(48) == [48, 72, 168]

def test_holiday_uses_berlin_local_date():
    ds = pd.date_range("2019-12-20", "2019-12-28", freq="h", tz="UTC")
    panel = pd.DataFrame({"zone": "DE", "ds": ds, "y": 1.0, "tso_forecast": 1.0})
    out = features.build_features(panel)
    row = out[out["ds"] == pd.Timestamp("2019-12-24 23:00", tz="UTC")]
    assert row["is_holiday"].item() == 1

def test_fair_scenario_has_no_leakage():
    panel = _toy_panel()
    t0 = panel["ds"].iloc[24 * 20]
    altered = panel.copy(); altered.loc[altered["ds"] == t0, "y"] += 1e6
    a = features.build_features(panel, min_lag=48)
    b = features.build_features(altered, min_lag=48)
    cols = [c for c in a.columns if c not in ("y", "zone", "ds")]
    mask = a["ds"] <= t0 + pd.Timedelta(hours=47)
    pd.testing.assert_frame_equal(a.loc[mask, cols].reset_index(drop=True),
                                  b.loc[mask, cols].reset_index(drop=True))

def test_without_tso_has_no_operator_columns():
    out = features.build_features(_toy_panel(), use_tso=False)
    assert not [c for c in out.columns if c.startswith("tso")]
```

- [ ] **Step 2:** `python -m pytest tests/test_features.py -q` → los nuevos fallan, los 4 existentes siguen saltando o fallan.
- [ ] **Step 3:** Implementar `lags_for`, `add_lags(df, lags)`, `add_rolling(df, windows, shift)`, `add_calendar(df)` y `build_features(panel, min_lag=24, use_tso=True)` en `src/features.py`. Feriados con `holidays.Germany(years=...)` sobre la fecha local de `ds.dt.tz_convert("Europe/Berlin")` (misma convención que `metrics.add_case_columns`).
- [ ] **Step 4:** `python -m pytest tests/test_features.py -q` → pasan los tests nuevos y `test_lags_are_at_least_horizon`, `test_future_change_does_not_alter_past_features`, `test_no_contemporaneous_target_in_features`.
- [ ] **Step 5:** Commit `feat(features): pasos sin estado con lag mínimo configurable`.

---

### Task 2: `FeaturePipeline` y `make_fold_dataset`

**Files:**
- Modify: `src/features.py`
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: `build_features` (Task 1); `data.impute_panel`; `validation.split_panel` / límites del fold.
- Produces:
  - `FeaturePipeline(min_lag=24, use_tso=True)`.
    - `fit(train_panel) -> self`: aprende `zone_scale_: dict[str, float]` (media de `y` por zona en `train_panel`) y `feature_columns_: list[str]`.
    - `transform(panel) -> (X, y)`: llama a `build_features`, divide por `zone_scale_` las columnas en MW (`y`, `lag_*`, `roll*`, `tso_forecast`, `tso_error_lag*`), agrega `zone` como `category` con categorías `schema.ZONES`, descarta filas con NaN en features y devuelve `X` (DataFrame, índice `MultiIndex(zone, ds)`, columnas `feature_columns_ + ["zone"]`) e `y` (Serie escalada, mismo índice).
    - `inverse_transform_target(y_scaled, zones) -> np.ndarray`: multiplica cada valor por la escala de su zona.
  - `make_fold_dataset(panel, fold, min_lag=24, use_tso=True) -> (X_train, y_train, X_test, y_test, pipeline)`: imputa con `impute_panel(panel, fold["train_end"], seasonal_lag=168)`, ajusta el pipeline con `ds <= train_end`, transforma hasta `test_end` y corta train (`<= train_end`) y test (`[test_start, test_end]`). El embargo no queda en ningún bloque.

- [ ] **Step 1: Tests nuevos**

```python
def test_inverse_transform_uses_each_zone_scale():
    pipe = features.FeaturePipeline().fit(_toy_panel())
    out = pipe.inverse_transform_target(np.array([1.0, 1.0]), ["50hertz", "amprion"])
    assert out[0] == pytest.approx(pipe.zone_scale_["50hertz"])
    assert out[1] == pytest.approx(pipe.zone_scale_["amprion"])

def test_make_fold_dataset_on_real_fold_has_no_nan_and_full_test():
    from src.data import build_panel
    from src.validation import load_folds
    panel = build_panel()
    fold = next(f for f in load_folds() if f["fold"] == "2019-01")
    Xtr, ytr, Xte, yte, pipe = features.make_fold_dataset(panel, fold)
    assert not Xte.isna().any().any()
    assert len(Xte) == 31 * 24 * 5
    assert Xtr.index.get_level_values("ds").max() <= fold["train_end"]
```

- [ ] **Step 2:** Correr → fallan.
- [ ] **Step 3:** Implementar `FeaturePipeline` y `make_fold_dataset` con las firmas de arriba.
- [ ] **Step 4:** `python -m pytest tests/test_features.py -q` → **todos pasan, 0 saltados** (incluido `test_pipeline_fit_ignores_test_block`).
- [ ] **Step 5:** Commit `feat(features): FeaturePipeline y make_fold_dataset sin fugas`.

---

### Task 3: LightGBM local y global con intervalo conformal

**Files:**
- Modify: `src/models_ml.py` (reemplazar `lgbm_local` y `lgbm_global`)
- Test: `tests/test_models_ml.py`

**Interfaces:**
- Consumes: `make_fold_dataset` (Task 2); `validation.inner_validation_split`; `intervals.empirical_interval`; `models_stats.make_predictions`.
- Produces:
  - `LGBM_PARAMS = dict(objective="l1", learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_estimators=2000, random_state=SEED, verbose=-1)`; early stopping de 100 rondas.
  - `fit_lgbm(X_fit, y_fit, X_val, y_val, params=None) -> (model, best_iter)`.
  - `lgbm_fold(panel, fold, mode="global", min_lag=24, use_tso=True, model_name="LGBM_global") -> (preds, times)`:
    1. `make_fold_dataset`; partir el train con `inner_validation_split` sobre las fechas.
    2. `mode="global"`: un modelo con todas las zonas y `zone` categórica. `mode="local"`: un modelo por zona, sin la columna `zone`.
    3. Ajustar en el bloque de ajuste con early stopping en el bloque de validación; residuos de validación en MW por zona.
    4. Reajustar con todo el train usando `best_iter`; predecir el test; desescalar.
    5. Intervalo: `empirical_interval(y_hat_zona, residuos_val_zona)`; ensamblar con `make_predictions`.
    6. `times`: lista de dicts `model, zone, fold, seconds` (en global, el mismo tiempo para cada zona).

- [ ] **Step 1: Test** (con un fold real reducido para que sea rápido: `panel` filtrado desde 2018-01-01)

```python
def test_lgbm_fold_follows_contract_and_covers_full_test():
    panel = build_panel()
    panel = panel[panel["ds"] >= pd.Timestamp("2018-01-01", tz="UTC")]
    fold = next(f for f in load_folds() if f["fold"] == "2019-01")
    preds, times = lgbm_fold(panel, fold, mode="global", model_name="LGBM_global")
    validate_predictions(preds)
    assert len(preds) == 31 * 24 * 5
    assert not preds[["y_hat", "lower_95", "upper_95"]].isna().any().any()
    assert {t["zone"] for t in times} == set(ZONES)
```

- [ ] **Step 2:** Correr → falla.
- [ ] **Step 3:** Implementar `fit_lgbm` y `lgbm_fold`.
- [ ] **Step 4:** `python -m pytest tests/test_models_ml.py -q` → pasa.
- [ ] **Step 5:** Commit `feat(models_ml): LightGBM local y global con intervalo conformal`.

---

### Task 4: LSTM y N-BEATS

**Files:**
- Modify: `src/models_dl.py` (reemplazar stubs)
- Test: `tests/test_models_dl.py`

**Interfaces:**
- Consumes: `FeaturePipeline.zone_scale_` y `add_calendar` (Tasks 1–2); `impute_panel`; `forecast_origins`; `inner_validation_split`; `empirical_interval`; `make_predictions`.
- Produces:
  - `set_seed(seed=SEED)`: fija `random`, `numpy`, `torch`; `torch.set_num_threads(8)`.
  - `build_windows(panel_scaled, origins, input_len=168, horizon=24, gap=0, use_tso=True) -> (past, future, target, meta)`:
    `past` `[N, input_len, 1]` con `y` escalada en `[o - gap - input_len, o - gap - 1]`; `future` `[N, horizon, F]` con variables conocidas de las horas objetivo (`tso_forecast` escalado si `use_tso`, `hour_sin, hour_cos, dow_sin, dow_cos, is_holiday`); `target` `[N, horizon]`; `meta` DataFrame `zone, origin`. Una ventana por zona y origen.
  - `LSTMForecaster(n_future, hidden=64)`: LSTM sobre `past`; el último estado se concatena con `future` aplanado y una capa densa produce 24 valores.
  - `NBeatsForecaster(n_future, width=256, n_blocks=3)`: bloques genéricos de N-BEATS (MLP con residuo hacia atrás y pronóstico hacia adelante) sobre `past` aplanado concatenado con `future` aplanado.
  - `train_dl(model, train, val, epochs=30, batch_size=256, lr=1e-3, patience=5) -> (model, history)`: pérdida L1, Adam, early stopping por pérdida de validación.
  - `dl_fold(panel, fold, arch="lstm", model_name="LSTM", gap=0) -> (preds, times)`: un modelo global por fold (5 zonas); orígenes de entrenamiento: cada día 00:00 UTC con 168 h de historia hasta `train_end`; los últimos 28 días del train son validación (early stopping y residuos conformales); sin reajuste final; predice `forecast_origins(fold)`.

- [ ] **Step 1: Tests**

```python
def test_build_windows_shapes_and_causality():
    # panel de juguete de 30 días y dos zonas
    past, future, target, meta = build_windows(panel_scaled, origins, gap=0)
    assert past.shape[1:] == (168, 1) and target.shape[1] == 24
    o = origins[0]
    # el último valor de past es y(o - 1h)
    assert past[0, -1, 0] == pytest.approx(y_at(o - pd.Timedelta(hours=1)))

def test_models_output_24_values():
    for m in (LSTMForecaster(6), NBeatsForecaster(6)):
        out = m(torch.zeros(4, 168, 1), torch.zeros(4, 24, 6))
        assert out.shape == (4, 24)

def test_dl_fold_contract_small():
    # 2 épocas sobre datos desde 2018 para que sea rápido
    preds, times = dl_fold(panel_2018, fold_2019_01, arch="nbeats", model_name="NBEATS", epochs=2)
    validate_predictions(preds)
    assert len(preds) == 31 * 24 * 5
```

(`dl_fold` acepta `epochs` y lo pasa a `train_dl`.)

- [ ] **Step 2:** Correr → fallan.
- [ ] **Step 3:** Implementar en `src/models_dl.py`.
- [ ] **Step 4:** `python -m pytest tests/test_models_dl.py -q` → pasan.
- [ ] **Step 5:** Commit `feat(models_dl): LSTM y N-BEATS day-ahead con intervalo conformal`.

---

### Task 5: Escenario de comparación justa

**Files:**
- Modify: `src/validation.py`, `src/models_stats.py` (`state_space_day_ahead`, `sarimax_fold`)
- Test: `tests/test_fair.py`

**Interfaces:**
- Produces:
  - `validation.FAIR_GAP = 16` (horas entre la emisión D-1 08:00 y el inicio del día D).
  - `validation.fair_emissions(fold) -> DatetimeIndex` = `forecast_origins(fold) - FAIR_GAP h`.
  - `state_space_day_ahead(..., gap=0)`: predicción dinámica desde `o - gap` hasta `o + 23 h`; devuelve solo las 24 horas del día `o`.
  - `sarimax_fold(..., gap=0)`: pasa `gap` a `state_space_day_ahead`. Con `gap=0` el resultado no cambia (los tests de Adrián lo cubren).
  - El LightGBM justo usa `lgbm_fold(..., min_lag=48, model_name="LGBM_global_justo")` (Task 3, sin código nuevo).

- [ ] **Step 1: Tests**

```python
def test_fair_emissions_are_16h_before_each_day():
    fold = load_folds()[0]
    e = fair_emissions(fold)
    assert (forecast_origins(fold) - e == pd.Timedelta(hours=16)).all()
    assert e[0].hour == 8

def test_state_space_gap_matches_forecast_from_last_observed_hour():
    # serie AR(1) sintética; para un origen o, gap=16 debe igualar a
    # res.apply(y hasta o - 17h).get_forecast(40) quedándose con las últimas 24 horas
    ...
```

- [ ] **Step 2:** Correr → fallan.
- [ ] **Step 3:** Implementar.
- [ ] **Step 4:** `python -m pytest -q` → todo pasa, incluidos los 96 de la etapa A.
- [ ] **Step 5:** Commit `feat(validation): escenario de comparación justa (emisión D-1 08:00 UTC)`.

---

### Task 6: Notebook 03 y resultados

**Files:**
- Modify: `notebooks/03_modelos_ml_dl.ipynb`
- Create: `outputs/predictions/{LGBM_local,LGBM_global,LGBM_global_sin_tso,LSTM,NBEATS,SARIMAX_justo,LGBM_global_justo}.csv`, `outputs/results_mldl_main.csv`, `outputs/results_mldl_drift.csv`, `outputs/results_justo.csv`, `outputs/feature_importance.csv`, `outputs/figures/modelos_ml_dl_bandas_DE_2019-11.png`, `outputs/figures/error_por_anticipacion.png`

**Interfaces:**
- Consumes: todo lo anterior; `run_or_load`, `save_train_times`, `summarize`, `train_scale_table`, `best_by_case`, `plot_forecast_with_interval`.

- [ ] **Step 1:** Celda de configuración con `RECALCULAR = False` y `SEED`.
- [ ] **Step 2:** Sección pipeline: tabla de features y checklist anti-leakage; mostrar que los tests pasan.
- [ ] **Step 3:** Correr `LGBM_local`, `LGBM_global`, `LSTM`, `NBEATS` en los 19 folds con `run_or_load`.
- [ ] **Step 4:** Ablación: el mejor modelo de ML de la tabla con `use_tso=False` → `LGBM_global_sin_tso` (si el mejor es el local, se hace sobre el local y se nombra `LGBM_local_sin_tso`).
- [ ] **Step 5:** Importancia por gain y por permutación (`sklearn.inspection.permutation_importance`) sobre el bloque de validación interna del fold 2019-12; guardar `feature_importance.csv` y aclarar que no implica causalidad.
- [ ] **Step 6:** Escenario justo: `SARIMAX_justo` (mismo orden y ventana que el SARIMAX de Adrián, `gap=16`) y `LGBM_global_justo`; tabla `results_justo.csv` con ENTSOE, SNaive168, SARIMAX_justo y LGBM_global_justo; gráfico de MAE por hora de anticipación de ambos escenarios.
- [ ] **Step 7:** Tabla comparativa completa (etapa A + B) con `summarize` en `main` y `drift`, más tiempos de `train_times.csv`; `best_by_case` actualizado.
- [ ] **Step 8:** Gráfico con bandas para cada modelo en DE, fold 2019-11.
- [ ] **Step 9:** Ejecutar el notebook completo con `RECALCULAR = True` una vez y luego con `False`; verificar que termina sin errores.
- [ ] **Step 10:** Commit `feat(notebook03): resultados de ML y DL, ablación y escenario justo`.

---

### Task 7: Documentación y entrega a Diego

**Files:**
- Create: `docs/decisiones_ernesto.md`, `reports/borrador_informe_ernesto.md`, `docs/ENTREGA_ETAPA_B.md`
- Modify: `docs/tareas/ERNESTO.md` (marcar casillas)

- [ ] **Step 1:** `decisiones_ernesto.md`: features elegidas, hiperparámetros y early stopping, bloque conformal, modelo global sobre 5 series, arquitectura DL y límites de CPU, cada una con su evidencia.
- [ ] **Step 2:** Borrador para Diego: parte ML/DL de la sección 3 (método y pipeline) y notas para los casos 6.1–6.7.
- [ ] **Step 3:** Nota de entrega con la tabla comparativa, el escenario justo y lo que funcionó y no.
- [ ] **Step 4:** `python -m pytest -q` → todo pasa sin saltos.
- [ ] **Step 5:** Commit `docs: entrega de la etapa B` y abrir el PR `etapa-b-ernesto → main`.
