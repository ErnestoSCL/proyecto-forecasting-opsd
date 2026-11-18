# Registro de decisiones · Etapa A (Adrián)

Decisiones de datos y modelado tomadas en la etapa 1, con su evidencia. Sirve para el informe final (sección 3, Método) y para la entrega a Ernesto. Cambiar una decisión requiere avisar al grupo (regla 4 del relevo).

---

## D1 · Imputación del pronóstico del operador (`tso_forecast`)

**Fecha:** 2026-11-17 · **Estado:** decidida · **Se aplica en:** paso 6 (SARIMAX) y en los modelos de Ernesto que usen `tso_forecast`.

**Hallazgo.** `data_contract()` detectó 24 horas seguidas sin pronóstico del operador en TransnetBW y en el total nacional (DE), de 2018-09-23 22:00 a 2018-09-24 21:00 UTC, es decir, el 24 de septiembre de 2018 completo en hora alemana. La demanda real (`y`) no tiene ese hueco. Esto corrige `PROYECTO.md` §4, que ubica los nulos en las series objetivo.

**Opciones evaluadas** (MAE del día imputado contra la demanda real de ese día):

| Método | TransnetBW | DE |
|---|---|---|
| Forward-fill de 24 h (receta del curso, cap. 7) | 2,062 MW | 14,712 MW |
| Rezago de 168 h (misma hora de la semana anterior) | 159 MW | 2,542 MW |

**Decisión.** Imputar `tso_forecast` en este orden:

1. Valor de la misma hora 168 h antes (`seasonal_lag=168`).
2. Si también falta: forward-fill de hasta 24 h.
3. Si aún falta: mediana del train del fold.

En código: `impute_panel(panel, train_end, seasonal_lag=168)`.

**Justificación.** Las dos opciones son causales (solo miran al pasado) y tienen el mismo costo. El forward-fill convierte un día completo en una línea plana con un error 6 veces mayor, lo que distorsiona la relación que SARIMAX aprende entre el pronóstico del operador y la demanda. El curso no enfrentó este caso: su ventana de laboratorio empieza el 2018-10-02, después del hueco.

**Para la demanda real (`y`)** se mantiene la receta del curso (forward-fill de 24 h y mediana del train). Desde 2015-01-01 la serie no tiene nulos, así que la regla solo actúa como protección.

---

## D2 · Qué información usa un modelo durante el test (protocolo day-ahead)

**Fecha:** 2026-11-17 · **Estado:** decidida · **Se aplica en:** todos los modelos del proyecto (Adrián, Ernesto y Diego).

**Contexto.** Cada fold evalúa un mes completo, pero el pronóstico es day-ahead: cada día a las 00:00 UTC se emiten las 24 horas siguientes (`forecast_origins()` en `src/validation.py`). Hay que fijar qué sabe el modelo en cada emisión.

**Decisión.**

| Qué | Con qué datos | Cuándo |
|---|---|---|
| Estimar parámetros (coeficientes, hiperparámetros, escaladores) | Solo el train del fold (`ds <= train_end`) | Una vez por fold |
| Actualizar el estado del modelo o construir rezagos | Valores reales observados antes del origen (`ds < origen`) | En cada emisión diaria, sin reestimar parámetros |

Ejemplo (fold 2019-01): los parámetros se estiman con datos hasta el 2018-12-30 23:00; la emisión del 15 de enero a las 00:00 puede usar la demanda real hasta el 14 de enero a las 23:00.

**Justificación.** Reproduce la operación real de un TSO, que no recalibra su modelo cada noche pero sí conoce la demanda del día anterior. Coincide con la recomendación de `docs/tareas/ADRIAN.md` para SARIMAX (ajustar una vez por fold y actualizar con `append`/`apply`) y evita reajustar 31 veces por mes. El embargo de 24 h protege la estimación de parámetros; no restringe el estado durante el test.

**Implicación para Ernesto.** Los rezagos de 24 h o más hacia atrás desde la hora objetivo cumplen esta regla automáticamente. Los escaladores y otras transformaciones con estado se ajustan solo con el train del fold.

---

## D3 · Definición de los casos para "mejor modelo según cada caso"

**Fecha:** 2026-11-17 · **Estado:** decidida · **Se aplica en:** `metrics.best_by_case()` y sección 6 del informe final.

| Caso | Segmentos | Regla |
|---|---|---|
| Zona | 50Hertz, Amprion, TenneT, TransnetBW, DE | Columna `zone` |
| Tipo de hora | `punta` / `valle` | Punta: de 08:00 a 19:59 **hora de Berlín**; valle: el resto |
| Tipo de día | `laborable` / `fin_de_semana` / `feriado` | Feriados **nacionales** de Alemania (`holidays.Germany`); si un feriado cae en fin de semana, cuenta como feriado |
| Periodo | `2019` / `COVID 2020` | Año de la hora pronosticada (UTC) |
| Recursos (opcional) | `bajo costo` / `sin restricción` | Bajo costo: modelos con tiempo total de entrenamiento menor o igual a la mediana (`outputs/train_times.csv`) |

En cada segmento se reportan dos ganadores: el de **menor MAE** y el de cobertura al 95 % **más cercana a 0.95**.

**Justificación.** La hora local refleja la actividad real (jornada laboral y alumbrado), y el horario de verano desplaza la hora UTC. Se usan solo feriados nacionales porque las zonas TSO abarcan varios estados federados con calendarios regionales distintos. Elegir por cercanía a la cobertura nominal (y no por la mayor cobertura) evita premiar bandas innecesariamente anchas.

---

## D4 · Ventana de residuos para los intervalos empíricos

**Fecha:** 2026-11-18 · **Estado:** decidida · **Se aplica en:** ENTSOE y Seasonal Naive (`src/models_stats.py`, `residual_days=None`), y como referencia para el intervalo conformal de Ernesto.

**Pregunta.** Para armar la banda con cuantiles empíricos de los errores, ¿se usan todos los errores del train (desde 2015) o solo los más recientes?

**Método.** Solo con la validación interna, nunca con el test: en cada fold de 2019 y cada zona, la banda se arma con los errores anteriores a los últimos 28 días del train y se mide su cobertura dentro de esos 28 días (pronóstico del operador como modelo).

| Ventana | Cobertura 80 % | Cobertura 95 % | Ancho 95 % (MW) | Distancia a la nominal |
|---|---|---|---|---|
| **Toda la historia** | **0.758** | **0.946** | 4,355 | **0.046** |
| Últimos 180 días | 0.754 | 0.929 | 4,027 | 0.067 |
| Últimos 90 días | 0.755 | 0.925 | 3,880 | 0.070 |
| Últimos 365 días | 0.739 | 0.920 | 4,147 | 0.091 |
| Últimos 28 días | 0.730 | 0.906 | 3,539 | 0.114 |

**Decisión.** Usar toda la historia del train del fold.

**Justificación.** Es la que más se acerca a la cobertura prometida. Las ventanas cortas producen bandas más angostas pero con menos cobertura: subestiman la variedad de errores posibles (feriados, cambios de estación) que una ventana larga sí contiene. La sospecha del sub-paso 4.3, en que la banda quedó corta en enero de 2019, se debió a ese mes en particular y no se sostiene en los 12 folds.

---

## D5 · Ventana de entrenamiento del ETS

**Fecha:** 2026-11-18 · **Estado:** decidida · **Se aplica en:** `ets_fold(..., window_days=365)`, notebook 02.

**Método.** Validación interna de 28 días en los 12 folds de 2019 y las 5 zonas: el ETS(A,N,A) con *m* = 24 se ajusta con los últimos *W* días antes de la validación y pronostica day-ahead esos 28 días. Resultados completos en `outputs/ets_window_selection.csv`.

| Ventana | MAE medio (MW) | Cobertura 95 % | Segundos por ajuste |
|---|---|---|---|
| **365 días** | **1,621** | 0.873 | 0.94 |
| Todo el train | 1,624 | 0.873 | 3.50 |
| 56 días | 1,661 | 0.908 | 0.14 |
| 112 días | 1,691 | 0.884 | 0.26 |
| 28 días | 1,729 | 0.905 | 0.10 |

**Decisión.** 365 días.

**Justificación.** Menor MAE en validación, empatado en la práctica con todo el train pero casi cuatro veces más rápido. Un año completo contiene todas las estaciones del año para estimar el patrón diario y la varianza del error.

**Implementación.** Los parámetros y la varianza del error se estiman una vez por fold (D2). La serie se filtra con esos parámetros fijos y cada pronóstico diario sale del estado de la hora anterior al origen; `test_ets_day_ahead_matches_statsmodels` verifica que coincide con el pronóstico de statsmodels re-filtrando hasta cada origen.

---

## D6 · Orden del ARIMA

**Fecha:** 2026-11-18 · **Estado:** decidida · **Se aplica en:** `sarimax_fold(..., order=([1, 2, 3, 23, 24, 25, 26], 0, 0), window_days=365)`, notebook 02.

**Candidatos** (desde la PACF del nivel, notebook 01): AR(2), ARIMA(2,1,2), ARIMA(3,1,3), AR con rezagos 1, 2, 24 y 25, y AR con rezagos 1, 2, 3 y 23 a 26. El AR con el rezago 168 se descartó por costo: un solo ajuste superó los 8 minutos.

**Etapa 1, AIC** (fold 2019-01, 5 zonas, ventana de 365 días): AR[1,2,3,23–26] 127,347 · AR[1,2,24,25] 128,810 · ARIMA(3,1,3) 133,184 · ARIMA(2,1,2) 133,763 · AR(2) 133,957.

**Etapa 2, MAE en validación interna** (28 días; folds 2019-01, 04, 07 y 10; 5 zonas; los 3 mejores por AIC):

| Candidato | MAE validación (MW) | Cobertura 95 % | Segundos |
|---|---|---|---|
| **AR[1,2,3,23–26]** | **1,500** | 0.913 | 2.2 |
| AR[1,2,24,25] | 1,609 | 0.900 | 1.0 |
| ARIMA(3,1,3) | 2,455 | 0.965 | 2.8 |

**Decisión.** AR con rezagos 1, 2, 3, 23, 24, 25 y 26, igual para las cinco zonas (gana en todas). Resultados completos en `outputs/arima_order_selection.csv`.

**Detalles numéricos** (en `_fit_sarimax`): la serie se centra con la media del train y el filtro usa inicialización aproximadamente difusa. Sin el centrado el optimizador no convergía en los AR con rezagos diarios; con la inicialización estacionaria la varianza inicial podía salir negativa (intervalos `NaN`). Con ambos ajustes convergen el 100 % de los modelos.

---

## D7 · Orden del SARIMA

**Fecha:** 2026-11-18 · **Estado:** decidida · **Se aplica en:** `sarimax_fold(..., order=(1, 0, 1), seasonal_order=(1, 0, 0, 24), window_days=365)`, notebook 02.

**Método.** Validación interna de 28 días (folds 2019-01, 04, 07 y 10; 5 zonas; ventana de 365 días), comparando el orden del curso con tres variantes con estacionalidad diaria. Resultados completos en `outputs/sarima_order_selection.csv`.

| Candidato | AIC medio | MAE validación (MW) | Cobertura 95 % | Segundos |
|---|---|---|---|---|
| **(1,0,1)(1,0,0,24) — curso** | 128,891 | **1,578** | 0.911 | **3.8** |
| (2,0,1)(1,1,1,24) | **125,812** | 1,588 | 0.903 | 45.0 |
| (2,0,0)(1,0,1,24) | 126,616 | 1,734 | 0.937 | 7.1 |
| (2,0,0)(0,1,1,24) | 126,539 | 1,776 | 0.925 | 22.0 |

**Decisión.** El orden del curso: el menor MAE en validación y el menor costo.

**Justificación.** El AIC prefería la variante más compleja, que empata en error pero tarda 12 veces más; con 95 ajustes la diferencia es de unos 6 minutos frente a más de una hora. Confirma que el AIC por sí solo no basta para elegir un orden (monografía, cap. 3).

**Estacionalidad semanal.** No se incluye: un bloque estacional de periodo 168 no es viable por costo (el AR con rezago 168 ya superó los 8 minutos en un solo ajuste). Queda como límite documentado del SARIMA.

---

## D8 · Especificación del SARIMAX

**Fecha:** 2026-11-18 · **Estado:** decidida · **Se aplica en:** `sarimax_fold(..., order=(1, 0, 1), seasonal_order=(1, 0, 0, 24), window_days=365, exog_col="tso_forecast")`, notebook 02.

**Exógena.** Pronóstico day-ahead del operador (`tso_forecast`), disponible ex-ante (no es oracle). Se imputa con D1 (misma hora de la semana anterior) y se centra con su media del train, igual que la demanda; el modelo no lleva constante.

**Método.** Validación interna de 28 días (folds 2019-01, 04, 07 y 10; 5 zonas; ventana de 365 días). Resultados completos en `outputs/sarimax_order_selection.csv`.

| Candidato (todos con la exógena) | MAE validación (MW) | Cobertura 95 % | Segundos | Convergencia |
|---|---|---|---|---|
| **SARIMA (1,0,1)(1,0,0,24)** | **636** | 0.949 | 10.5 | 100 % |
| ARIMA con rezagos 1, 2, 3, 23–26 | 638 | 0.949 | 26.2 | 95 % |
| Regresión con errores AR(2) | 665 | 0.958 | 0.6 | 100 % |
| *Referencia: pronóstico del operador* | *1,046* | | | |

**Decisión.** SARIMA (1,0,1)(1,0,0,24) con la exógena.

**Justificación.** Menor error, cobertura prácticamente nominal y convergencia total, con un costo razonable. El ARIMA con rezagos diarios empata en error pero es 2.5 veces más lento y no convergió en uno de los 20 ajustes. La regresión con errores AR(2) es la alternativa si el cómputo fuera una restricción: casi tan buena y 17 veces más rápida.
