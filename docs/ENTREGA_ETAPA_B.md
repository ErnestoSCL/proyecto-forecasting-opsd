# Entrega de la etapa B (Ernesto) a la etapa C (Diego)

Diego: aquí está lo que necesitas para la evaluación probabilística, el informe final y la presentación. Lo primero, por la regla 2 del relevo, es correrlo en tu máquina.

---

## 1. Cómo verificar que todo corre

```bash
python -m pytest -q          # esperado: 119 passed, 0 skipped
jupyter lab                  # notebooks 01, 02 y 03
```

* **Notebook 03:** con `RECALCULAR = False` (por defecto) lee las predicciones guardadas y termina en menos de un minuto. Con `True` reentrena todo en unos 8 minutos con GPU; sin GPU, LSTM y N-BEATS tardan bastante más.
* La GPU es opcional (ver README). Sin ella, `src/models_dl.py` usa la CPU.

---

## 2. Qué recibes

| Archivo | Para qué te sirve |
|---|---|
| `src/features.py` | `make_fold_dataset(panel, fold)`: **úsalo para tu LightGBM cuantílico**, no armes features a mano. `min_lag=48` para el escenario justo |
| `src/models_ml.py` | `fit_lgbm` y `lgbm_fold` (local o global) con intervalo conformal |
| `src/models_dl.py` | `dl_fold` para LSTM y N-BEATS |
| `src/validation.py` | `FAIR_GAP` y `fair_emissions` del escenario justo |
| `outputs/predictions/` | 7 modelos nuevos: `LGBM_local`, `LGBM_global`, `LGBM_global_sin_tso`, `LSTM`, `NBEATS`, `SARIMAX_justo`, `LGBM_global_justo` (más los 7 de Adrián) |
| `outputs/results_mldl_main.csv` / `_drift.csv` | Tabla de todos los modelos (etapas A y B), 2019 y 2020 |
| `outputs/results_justo.csv` | Escenario justo frente a ENTSO-E |
| `outputs/best_by_case_all.csv` | Mejor modelo por caso con todos los modelos: base de la sección 6 |
| `outputs/feature_importance.csv` | Ganancia y permutación |
| `outputs/figures/` | `error_por_anticipacion.png` (caso 6.7) y `modelos_ml_dl_bandas_DE_2019-11.png` |
| `docs/decisiones_ernesto.md` | Decisiones E1 a E8 con su evidencia |
| `reports/borrador_informe_ernesto.md` | Sección 3 (parte ML/DL) y notas para los casos 6.1–6.7 |

---

## 3. Resultados en una tabla (MAE en MW, folds de 2019)

| Zona | SARIMAX (A) | LGBM global | LSTM | N-BEATS | ENTSO-E | LGBM global, escenario justo |
|---|---|---|---|---|---|---|
| DE | 1,117 | **1,037** | 1,223 | 1,441 | 1,989 | 1,231 |
| Amprion | **425** | 493 | 598 | 652 | 513 | 522 |
| 50Hertz | 595 | **459** | 485 | 491 | 1,067 | 514 |
| TransnetBW | 230 | **187** | 248 | 261 | 316 | 231 |
| TenneT | 930 | 444 | **440** | 506 | 1,164 | 516 |

**En una frase:** LightGBM global es el nuevo mejor modelo en DE, 50Hertz y TransnetBW, queda apenas detrás de la LSTM en TenneT (444 frente a 440) y, en igualdad de información, le gana al operador en 4 de 5 zonas (empata en Amprion). El deep learning no mejora al LightGBM global salvo, por poco, en TenneT.

---

## 4. Lo que te toca resolver

1. **Intervalos angostos en ML y DL.** La cobertura al 95 % nominal es 0.90–0.93; al 80 %, 0.72–0.77. El SARIMAX cubre 0.95–0.96, salvo TenneT (0.89). Tu LightGBM cuantílico debería mejorar esto. Compáralo contra estas bandas conformales.
2. **Kupiec por segmento.** Las violaciones de ML y DL se reparten parejo entre arriba y abajo (≈ 3–6 % de cada lado al 95 %). Las del operador en TenneT son casi todas superiores (10.9 %).
3. **Caso 6.7:** argumentarlo con `results_justo.csv` y la figura de error por anticipación, no con la tabla principal.

---

## 5. Lo que funcionó y lo que no

* **Funcionó:** el modelo global (más datos, misma escala), el pronóstico del operador como feature (salvo en TenneT) y el rezago de 168 h.
* **No funcionó:** LSTM y N-BEATS no superan al LightGBM global (salvo la LSTM en TenneT, por 4 MW), aunque con GPU son los más baratos de entrenar.
* **Sorpresa:** sin el pronóstico del operador, LightGBM mejora en TenneT (444 → 414).
* **Pendiente:** marcar los feriados regionales (hoy se tratan como días normales) y búsqueda de hiperparámetros (se usó una receta fija con *early stopping*).

— Ernesto
