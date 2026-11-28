# Presentación ejecutiva · Guion detallado

Respaldo de `presentacion_ejecutiva_opsd.html`: mismas 12 diapositivas y en el mismo orden. Para cada una: la conclusión del título, los datos exactos de su gráfico, el archivo de origen y notas para presentar o responder preguntas. Todas las cifras salen de `outputs/` y `outputs/predictions/`.

**Equipo:** Adrián (etapa A · datos y modelos estadísticos) · Ernesto (etapa B · ML, DL y escenario justo) · Diego (etapa C · probabilístico, MLOps e informe)

---

## 1 · Portada: ¿Cuánta electricidad necesitará Alemania mañana?

| Cifra clave | Valor | Origen |
|---|---:|---:|
| Error frente al operador con la misma información (DE, 2019) | -38.1 % | `outputs/results_justo.csv` |
| Modelos evaluados | 12 (4 familias) | `outputs/results_all_main.csv` |
| Meses de backtesting | 19 (12 de 2019 y 7 de 2020) | `outputs/folds.csv` |
| Pruebas automáticas | 135 | `python -m pytest -q` |

---

## 2 · Equivocarse hacia arriba no cuesta lo mismo que hacia abajo

**Gráfico:** demanda real, pronóstico de LightGBM global y bandas del 80 % y 95 % en Alemania, 11–17 de noviembre de 2019 (hora de Berlín). En esa semana la banda del 95 % cubre el 98.8 % de las horas (2 violaciones). Origen: `outputs/predictions/LGBM_global.csv`.

**Notas para presentar:** subestimar la demanda obliga a activar reserva cara o arriesga un déficit; sobreestimarla hace pagar generación que no se usa. Por eso se entrega un rango con probabilidad declarada y se mide cuántas veces la realidad cae fuera (coberturas y violaciones).

---

## 3 · Cinco series de un mismo sistema, extendiendo lo visto en clase

| Serie | Demanda media 2015–2019 (MW) |
|---|---:|
| Alemania (DE) | 55,859 |
| Amprion | 21,116 |
| TenneT | 17,352 |
| 50Hertz | 10,371 |
| TransnetBW | 7,021 |

Las 4 zonas suman el total nacional (mediana del cociente 1.000). Dataset: `data/germany_energy.csv`, 50,401 horas, SHA-256 verificado por `tests/test_contract.py`.

| En clase (semana 6) | En este proyecto |
|---|---:|
| Solo la carga nacional | 4 zonas y el total nacional, con modelos locales y globales |
| Pronóstico puntual | Intervalos al 80 % y 95 %, coberturas, violaciones, pinball, CRPS y Kupiec |
| Sin referencia externa | Comparación con ENTSO-E en igualdad de información |
| Sin análisis de drift | COVID-19 (marzo–septiembre de 2020) evaluado aparte |

---

## 4 · 19 meses de prueba, siempre pronosticando un futuro que el modelo no vio

**Gráfico:** los 19 folds de `outputs/folds.csv`. Cada fila es un mes de prueba; el entrenamiento usa toda la historia anterior (desde 2015) y entre ambos hay 24 horas de embargo. 12 folds de 2019 (comparación principal) y 7 de marzo a septiembre de 2020 (drift).

**Notas para presentar (lo que el sílabo pide poder defender):**
- **Sin fugas:** todas las features salen de `make_fold_dataset` (rezagos ≥ 24 h, ventanas que terminan 24 h antes, escalas aprendidas solo con el train); 6 pruebas en `tests/test_features.py` lo verifican.
- **Validación temporal correcta:** walk-forward con embargo; los hiperparámetros se eligen con los últimos 28 días del train.
- **Métricas sobre datos no vistos:** el mes de prueba se mide una sola vez.

---

## 5 · De copiar la semana pasada a redes neuronales: 12 modelos, 4 familias

| Familia | Modelo | MASE medio 2019 (5 series) | Tiempo total de entrenamiento (s) |
|---|---:|---:|---:|
| Referencia | Seasonal Naive 24 | 1.77 | 0.7 |
| Referencia | Seasonal Naive 168 | 1.11 | 0.7 |
| Referencia | ENTSO-E (operador) | 1.07 | 0.7 |
| Estadísticos | ETS | 1.54 | 95.2 |
| Estadísticos | ARIMA | 1.45 | 205.2 |
| Estadísticos | SARIMA | 1.56 | 370.0 |
| Estadísticos | SARIMAX | 0.73 | 880.8 |
| Machine Learning | LightGBM local | 0.56 | 150.2 |
| Machine Learning | LightGBM global | 0.54 | 199.7 |
| Machine Learning | LightGBM cuantílico | 0.54 | 9,135.6 |
| Deep Learning | LSTM | 0.61 | 40.3 |
| Deep Learning | N-BEATS | 0.66 | 61.7 |

MASE < 1 significa mejor que copiar la semana pasada. Origen: `outputs/results_all_main.csv` y `outputs/train_times.csv`. LSTM y N-BEATS se entrenaron en GPU y el resto en CPU: los tiempos son solo un orden de magnitud.

---

## 6 · LightGBM global gana en 3 de 5 zonas; SARIMAX sigue mejor en Amprion

| Zona | ENTSO-E (operador) | SARIMAX | LSTM | LightGBM global | Mejor |
|---|---:|---:|---:|---:|---:|
| Alemania (DE) | 1,989 (100) | 1,117 (56) | 1,223 (61) | 1,037 (52) | LightGBM global |
| Amprion | 513 (100) | 425 (83) | 598 (117) | 493 (96) | SARIMAX |
| TenneT | 1,164 (100) | 930 (80) | 440 (38) | 444 (38) | LSTM |
| 50Hertz | 1,067 (100) | 595 (56) | 485 (45) | 459 (43) | LightGBM global |
| TransnetBW | 316 (100) | 230 (73) | 248 (78) | 187 (59) | LightGBM global |

Cada celda: MAE en MW y, entre paréntesis, el índice que muestra el gráfico (error como % del operador = 100). Origen: `outputs/results_all_main.csv`. En TenneT, sin el pronóstico sesgado del operador, LightGBM baja a 414.2 MW (`LGBM_global_sin_tso`).

---

## 7 · Las bandas prometen 95 %, pero los modelos de ML cubren algo menos

| Modelo (DE, 2019) | Cobertura 95 % | Ancho medio banda 95 % (MW) |
|---|---:|---:|
| Seasonal Naive 168 | 0.945 | 18,028 |
| ENTSO-E (operador) | 0.941 | 8,283 |
| SARIMAX | 0.956 | 5,862 |
| LightGBM global | 0.905 | 4,950 |
| LightGBM cuantílico | 0.910 | 5,478 |
| LSTM | 0.906 | 6,044 |
| N-BEATS | 0.896 | 6,000 |

| Violaciones al 95 % (promedio 5 series, 2019) | Por encima (déficit) | Por debajo |
|---|---:|---:|
| ENTSO-E (operador) | 3.6 % | 2.4 % |
| SARIMAX | 3.6 % | 2.1 % |
| LightGBM global | 3.5 % | 4.8 % |
| LSTM | 3.8 % | 4.5 % |
| LightGBM cuantílico | 5.9 % | 5.2 % |
| ENTSO-E solo en TenneT | 10.9 % | 0.7 % |

Nominal: 2.5 % de cada lado. Origen: `outputs/results_all_main.csv`.

**Notas para presentar:**
- El LightGBM cuantílico (etapa C) estima directamente P2.5, P10, P50, P90 y P97.5 con pérdida pinball; su CRPS es similar al de LightGBM global, pero cubre 0.86–0.91 al 95 %. La mejora propuesta es CQR (regresión cuantílica conformalizada).
- **Kupiec:** con 8,760 horas, desviaciones de más de ~0.6 puntos respecto al 95 % ya rechazan la hipótesis nula. Como las 24 horas de cada día tienen errores correlacionados, sus p-valores se leen como descriptivos (`outputs/intervals_main.csv`).
- En horas punta (08:00–19:59 de Berlín), las violaciones superiores van de 4.4 % a 5.7 % en los modelos competitivos: conviene calibrar por franja horaria.

---

## 8 · En el confinamiento, SARIMAX se adaptó mejor en el total nacional

| Modelo (DE) | MAE 2019 (MW) | MAE mar–sep 2020 (MW) | Cambio |
|---|---:|---:|---:|
| ENTSO-E (operador) | 1,989 | 1,422 | -28.5 % |
| SARIMAX | 1,117 | 1,012 | -9.4 % |
| LightGBM global | 1,037 | 1,099 | +6.0 % |
| LightGBM cuantílico | 1,041 | 1,097 | +5.5 % |
| LSTM | 1,223 | 1,316 | +7.6 % |

Origen: `outputs/results_all_main.csv` y `outputs/results_all_drift.csv`. La demanda cayó 9.0 % en el confinamiento (23-mar al 10-may) y 4.9 % en enero–septiembre. En las 4 zonas, LightGBM global y cuantílico siguen primeros en 2020, prácticamente empatados (0.0 a 0.5 MW de diferencia).

---

## 9 · Con la misma información, LightGBM le gana a ENTSO-E en 4 de 5 zonas

| Zona (2019) | ENTSO-E | LightGBM justo | SARIMAX justo | LightGBM frente a ENTSO-E |
|---|---:|---:|---:|---:|
| Alemania (DE) | 1,989 | 1,231 | 1,469 | -38.1 % |
| Amprion | 513 | 522 | 499 | +1.7 % |
| TenneT | 1,164 | 516 | 1,951 | -55.6 % |
| 50Hertz | 1,067 | 514 | 822 | -51.8 % |
| TransnetBW | 316 | 231 | 295 | -27.0 % |

Escenario justo: emisión el día anterior a las 08:00 UTC con datos hasta las 07:00 (anticipación de 17 a 40 h), igual que el operador. Origen: `outputs/results_justo.csv`. El gráfico de líneas muestra el MAE en DE según las horas de anticipación: los modelos que conocen la demanda hasta las 23:00 tienen entre 14 y 16 horas de ventaja, por eso no se comparan contra el operador en el escenario principal.

---

## 10 · Menos error es menos energía desbalanceada y menos horas de riesgo

| Indicador (DE, 2019) | ENTSO-E | LightGBM justo | Diferencia |
|---|---:|---:|---:|
| Energía desbalanceada (millones de MWh/año) | 17.43 | 10.78 | -6.64 |
| Horas con la demanda sobre el P97.5 (nominal 219) | 363 | 310 | -53 |
| Costo de escenario (M€/año) | 1,047 | 537 | -510 |

Supuestos explícitos: 65 €/MWh cuando la demanda supera al pronóstico y 35 €/MWh cuando queda por debajo. Es un escenario ilustrativo, no un ahorro contable demostrado. Se compara solo en el escenario justo porque es la única comparación válida con el operador. Origen: `outputs/predictions/ENTSOE.csv` y `LGBM_global_justo.csv`.

---

## 11 · No hay un ganador único: el mejor modelo depende del caso

| Caso | Modelo recomendado | Evidencia |
|---|---:|---:|
| Despacho base en DE, 50Hertz y TransnetBW | LightGBM global | Menor MAE en DE (1,037 MW) y TransnetBW (187 MW); empate con el cuantílico en 50Hertz |
| Amprion | SARIMAX | 425 MW frente a 493 de LightGBM global; el pronóstico del operador ahí es preciso |
| TenneT | LightGBM sin el operador | 414 MW: el pronóstico oficial subestima (10.9 % de violaciones superiores) |
| Banda de reserva al 95 % | SARIMAX | Cobertura 0.952–0.962 en 4 de 5 series con 5.9 GW de ancho en DE |
| Cambio brusco de régimen (DE) | SARIMAX | 1,012 MW en 2020 frente a 1,099 de LightGBM global |
| Feriados y fines de semana | LightGBM global | Empata con el cuantílico (menos del 1 % de diferencia) y entrena unas 46 veces más rápido |

Detalle completo de los 7 casos en la sección 6 de `notebooks/05_informe_final.ipynb`.

---

## 12 · Siguiente paso: un piloto, con tres mejoras antes

1. **Calibrar las bandas** con CQR y por franja horaria: hoy los modelos de ML cubren 0.90–0.91 al 95 %.
2. **Feriados regionales** ponderados por población de cada zona: los feriados siguen siendo el caso con más error (~650 MW).
3. **Monitoreo:** recalibrar si la cobertura al 80 % sale de 0.75–0.85, investigar si el MAE sube más de 25 % y alertar si las violaciones superiores en punta pasan del 6 % (ver `reports/model_card.md`).

**Madurez de la evidencia:** backtest retrospectivo sobre un dataset público (19 meses, 5 series, 2 regímenes), con robustez comprobada por zona, fold, drift, ablación y escenario justo. No validado en operación real. Reproducible desde cero: `git clone`, `python -m pytest -q` y los notebooks con `RECALCULAR = False`.
