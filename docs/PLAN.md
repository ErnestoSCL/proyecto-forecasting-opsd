# Plan de trabajo: división progresiva

El proyecto avanza en relevo, en el mismo orden progresivo del curso (de lo simple a lo complejo). Cada integrante empieza cuando el anterior entrega.

| Rol | Integrante | Etapa |
|---|---|---|
| A | **Adrián** | Datos y base estadística (9–15 nov) |
| B | **Ernesto** | Machine Learning y Deep Learning (16–22 nov) |
| C | **Diego** | Probabilístico, MLOps y comunicación (23–29 nov) |

```
Adrián (A)    ──entrega──►  Ernesto (B)   ──entrega──►  Diego (C)     ──►  Entrega final
(semanas 1–3)               (semanas 4–7)               (semana 8)
Datos + base estadística    ML + Deep Learning          Probabilístico + MLOps + comunicación
9 – 15 nov                  16 – 22 nov                 23 – 29 nov                30 nov
```

## Etapa 1 — Adrián (A) (contenido de semanas 1–3) · 9–15 nov

| Tarea | Archivo |
|---|---|
| Entorno, `requirements.txt`, README | raíz |
| Carga, índice UTC, contrato de datos, matriz de disponibilidad ex-ante, imputación causal | `src/data.py` |
| Folds walk-forward con embargo de 24 h | `src/validation.py` |
| Métricas: MAE, MASE, cobertura, violaciones | `src/metrics.py` |
| Gráfico estándar: serie + banda + violaciones | `src/plots.py` |
| EDA: STL, estacionalidad 24/168/anual, ADF/KPSS, ACF/PACF, feriados, COVID | `notebooks/01_eda.ipynb` |
| Seasonal Naive 24/168, ETS, ARIMA, SARIMA, SARIMAX (exógena: pronóstico ENTSO-E), todos con intervalos | `src/models_stats.py`, `notebooks/02_modelos_estadisticos.ipynb` |

**Entrega a Ernesto (15 nov):** módulos funcionando, folds congelados, predicciones en `outputs/predictions/` con el formato de `src/schema.py`, tabla de resultados (la vara que Ernesto debe superar).

## Etapa 2 — Ernesto (B) (contenido de semanas 4–7) · 16–22 nov

| Tarea | Archivo |
|---|---|
| Features sin fugas: lags (`shift`), ventanas causales, codificación cíclica, feriados | `src/features.py` |
| Tests anti-leakage | `tests/test_features.py` |
| LightGBM local por zona | `src/models_ml.py` |
| LightGBM global (4 zonas, cross-learning) | `src/models_ml.py` |
| LSTM y N-BEATS | `src/models_dl.py` |
| Ablación con/sin pronóstico ENTSO-E | `notebooks/03_modelos_ml_dl.ipynb` |

**Entrega a Diego (22 nov):** predicciones de todos los modelos (A + B) en formato común, tabla comparativa completa, notas de qué funcionó y qué no.

## Etapa 3 — Diego (C) (contenido de semana 8) · 23–29 nov

| Tarea | Archivo |
|---|---|
| LightGBM cuantílico (P2.5, P10, P50, P90, P97.5) | `src/probabilistic.py` |
| Evaluación probabilística: cobertura, violaciones sup./inf., Kupiec, pinball, CRPS | `src/metrics.py`, `notebooks/04_probabilistico_mlops.ipynb` |
| Robustez: por zona, por fold, 2019 vs. 2020 (drift COVID) | `notebooks/04_probabilistico_mlops.ipynb` |
| Plan de monitoreo y model card | `reports/model_card.md` |
| Notebook final integrado | `notebooks/05_informe_final.ipynb` |
| Presentación ejecutiva | `reports/presentacion/` |

**30 nov:** entrega.

## Reglas del relevo

1. **El formato de predicciones (`src/schema.py`) no cambia** después de la etapa 1: es lo que conecta las tres etapas.
2. **Una entrega se acepta solo si corre:** el siguiente integrante ejecuta el código del anterior en su máquina antes de empezar.
3. **La fecha de entrega es fija:** lo que no esté listo se registra como deuda abierta en el informe y la cadena sigue.
4. **Folds y métricas los define Adrián y no se modifican** sin avisar a todo el grupo.

## Correspondencia del informe final con la rúbrica

| Sección de `05_informe_final.ipynb` | Dimensión (peso) |
|---|---|
| 1. Problema y audiencia | D1 (12) |
| 2. Posicionamiento y nivel de análisis | D2 (8) |
| 3. Marco teórico y extensión respecto a la clase | D4 (8) |
| 4. Datos y reproducibilidad | D6 (10) |
| 5. EDA | D5 |
| 6. Diseño metodológico | D5 (12) |
| 7. Modelos y resultados (gráficos con bandas) | D7 (12), D8 (8) |
| 8. Robustez | D7, D3 |
| 9. Madurez de la evidencia y deudas abiertas | D3 (12) |
| 10. Ética, integridad y riesgos | D9 (6) |
| 11. Conclusión y contribución | D10 (6), D11 (6) |
