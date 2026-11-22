# Proyecto final: pronóstico probabilístico de la demanda eléctrica horaria en Alemania

Documento de referencia del grupo. Reúne el enunciado del curso, las decisiones de diseño, el método, los criterios de evaluación y la organización del trabajo. Las tareas de cada integrante están en [`tareas/`](tareas/).

| Rol | Integrante | Etapa | Lista de tareas |
|---|---|---|---|
| A | Adrián | Datos y base estadística | [`tareas/ADRIAN.md`](tareas/ADRIAN.md) |
| B | Ernesto | Machine Learning y Deep Learning | [`tareas/ERNESTO.md`](tareas/ERNESTO.md) |
| C | Diego | Probabilístico, MLOps y comunicación | [`tareas/DIEGO.md`](tareas/DIEGO.md) |

---

## 1. Enunciado del curso

**Ponderación:** 70 % de la nota final. Se entrega al cierre de la semana 8 (clase 8, 30 de noviembre).

**Modalidad elegida:** dataset usado en el curso (OPSD Germany), con la condición de realizar un análisis diferente o una extensión del análisis hecho en clase.

**Entregables requeridos:**

1. Repositorio de código con estructura modular, entorno virtual y documentación.
2. Pipeline de feature engineering temporal sin fugas de información.
3. Experimento de backtesting con walk-forward validation o cross-validation temporal.
4. Comparación de al menos tres familias de modelos: baseline, estadístico y Machine Learning o Deep Learning.
5. Salida probabilística con cuantiles o intervalos de predicción.
6. Model card con supuestos, limitaciones, métricas y plan de monitoreo.
7. Presentación ejecutiva que traduzca el error técnico a impacto de negocio.

**Criterio de aprobación:** no se aprueba por usar el modelo más complejo, sino por demostrar validación correcta, robustez, utilidad para la decisión, reproducibilidad y claridad en la comunicación.

**Indicaciones del profesor:**

- Usar la mayor cantidad posible de métodos vistos en el curso.
- Incluir intervalos en las predicciones y mostrarlos en los gráficos de las series.
- El notebook final debe tener resumen, métricas y gráficos, y argumentar cuál es el mejor modelo **según cada caso**, no un único ganador.
- Evaluar los intervalos con la proporción de coberturas: una **cobertura** ocurre cuando $Y_{t+h} \in [L_t, U_t]$ y una **violación** cuando $Y_{t+h} \notin [L_t, U_t]$. Un intervalo al 95 % debe cumplir $P(Y_{t+h} \in [L_t, U_t]) \approx 0.95$. El 0.95 es la cobertura nominal, no una meta de MSE ni de $R^2$.

---

## 2. Problema de negocio

Los operadores del sistema de transmisión (TSO) programan con un día de anticipación cuánta generación y cuánta reserva necesitan en cada hora. Dos errores tienen costos distintos:

- **Subestimar la demanda** (el valor real supera lo previsto): falta capacidad, hay que activar reserva cara o se arriesga un déficit.
- **Sobreestimar la demanda** (el valor real queda por debajo): se pagó generación que no se usó.

Por eso un único número no basta. El operador necesita un rango con probabilidad declarada: el P90 indica cuánta capacidad tener lista y el P10 cuánta generación base programar.

**Pregunta central:** bajo una validación temporal correcta, ¿qué familia de modelos produce el mejor pronóstico day-ahead de la demanda por zona de transmisión, y sus intervalos cumplen la cobertura que prometen?

**Audiencia:** planificación de operación de red y analistas de energía. Secundaria: equipos de data science que deciden qué familia de modelos adoptar.

---

## 3. Extensión respecto al análisis de clase

En la semana 6 del curso (capítulo 7 de la monografía) OPSD se usó para la carga nacional, con pronóstico puntual, en los últimos 730 días, comparando LSTM contra LightGBM. Este proyecto lo extiende en cinco puntos:

| En clase | En este proyecto |
|---|---|
| Solo la carga nacional | Panel de 4 zonas TSO más el total nacional, con un modelo global |
| Solo pronóstico puntual | Intervalos al 80 % y 95 %, cobertura empírica y violaciones superior e inferior |
| Sin exógena disponible de antemano | SARIMAX con el pronóstico day-ahead del operador, que se publica antes del día y por tanto no es oracle |
| Sin referencia externa | Comparación contra el pronóstico oficial de ENTSO-E |
| Sin análisis de drift | Caída de la demanda por COVID-19 en 2020 como concept drift real |

Esta tabla debe aparecer en la introducción del informe final.

---

## 4. Datos

**Archivo:** `data/germany_energy.csv` (50,401 filas × 43 columnas, horario, 2014-12-31 23:00 a 2020-09-30 23:00 UTC).
**Fuente:** Open Power System Data, *Time series*, versión 2020-10-06, derivada de ENTSO-E Transparency Platform.
**Integridad:** SHA-256 `b0aa46353d19a7c0d398f737b22ea4bf7a3041666ebfe208de3c7dc9782665ec`, verificado por `tests/test_contract.py` y coincidente con `data/germany_energy.csv.receipt.json`.

### Series del proyecto

| Zona | Columna objetivo | Pronóstico del operador | Demanda media |
|---|---|---|---|
| Amprion | `DE_amprion_load_actual_entsoe_transparency` | `DE_amprion_load_forecast_entsoe_transparency` | 20,943 MW |
| TenneT | `DE_tennet_load_actual_entsoe_transparency` | `DE_tennet_load_forecast_entsoe_transparency` | 17,185 MW |
| 50Hertz | `DE_50hertz_load_actual_entsoe_transparency` | `DE_50hertz_load_forecast_entsoe_transparency` | 10,404 MW |
| TransnetBW | `DE_transnetbw_load_actual_entsoe_transparency` | `DE_transnetbw_load_forecast_entsoe_transparency` | 6,960 MW |
| Alemania | `DE_load_actual_entsoe_transparency` | `DE_load_forecast_entsoe_transparency` | 55,492 MW |

Las cuatro zonas suman el total nacional (mediana del cociente 1.000). Los nombres de columna están en `src/schema.py`.

### Hechos verificados para el informe

- El pronóstico oficial de ENTSO-E para el total nacional tiene un MAE de 1,686 MW (MAPE 3.05 %) y subpronostica en promedio 699 MW: la demanda real queda por encima de su pronóstico.
- Un Seasonal Naive de 168 horas tiene un MAE de 2,367 MW sobre la serie completa.
- Con la hora local de Berlín, el pico diario es 1.47 veces el valle y un día laborable consume 1.28 veces lo que un domingo.
- Efecto del COVID-19 en 2020 frente a 2019: en el confinamiento (23 de marzo al 10 de mayo) la demanda fue 9.0 % menor; en el acumulado de enero a septiembre, 4.9 % menor. La primera cifra mide el impacto máximo y la segunda el efecto promedio.

### Matriz de disponibilidad de covariables

| Variable | ¿Se conoce al pronosticar? | Uso |
|---|---|---|
| Calendario (hora, día, mes) | Sí | Feature |
| Feriados alemanes | Sí | Feature (librería `holidays`) |
| Pronóstico ENTSO-E (`*_load_forecast_*`) | Sí, se publica el día anterior | Exógena y benchmark |
| Rezagos de la demanda (≥ 24 h) | Sí | Feature |
| Demanda real contemporánea | No | Prohibido como feature |
| Generación solar y eólica observada | No | Excluida (sería oracle) |
| Capacidad instalada | Solo hasta 2019 | Excluida |
| Precio day-ahead y columnas `DE_LU_*` | Solo desde oct-2018 | Excluidas |

### Cuidados conocidos

- Usar `ds_utc` como índice. La columna CET/CEST duplica y salta horas por el horario de verano; solo sirve para derivar features de calendario local.
- Los nulos (unos 25) están en el pronóstico del operador (`*_load_forecast_*`), no en la demanda real: la serie nacional tiene un solo nulo. Se imputan de forma causal dentro de cada fold (misma hora de la semana anterior, luego forward-fill de hasta 24 h y, si falta, la mediana del train), nunca con interpolación bilateral.

---

## 5. Diseño metodológico

### Horizonte

Pronóstico **day-ahead**: cada día a las 00:00 UTC se emiten las 24 horas siguientes usando solo información disponible hasta ese momento. Es el mismo horizonte que el pronóstico del operador, lo que permite compararlos directamente.

### Escenario de comparación justa frente al operador

El origen de las 00:00 UTC usa la demanda real hasta las 23:00 del día anterior. El pronóstico day-ahead de ENTSO-E, en cambio, se publica la mañana del día anterior, antes del cierre del mercado diario (12:00 CET). Comparar ambos en esas condiciones favorece a nuestros modelos: en la revisión de la etapa A, el SARIMAX tuvo un MAE de 333 MW a 1 hora del origen frente a 1,719 MW del operador, y la brecha se reduce a medida que el horizonte se aleja.

Para la comparación con ENTSO-E se agrega un segundo escenario:

| | Escenario principal | Escenario justo |
|---|---|---|
| Emisión | Día D a las 00:00 UTC | Día D-1 a las 08:00 UTC |
| Último dato observado | D-1 23:00 UTC | D-1 07:00 UTC |
| Horas pronosticadas | D 00:00 a 23:00 UTC | D 00:00 a 23:00 UTC (las mismas) |
| Anticipación | 1 a 24 h | 17 a 40 h |
| Uso | Comparar los modelos entre sí | Comparar contra ENTSO-E (caso 6.7) |

Reglas del escenario justo:

- Se evalúan las mismas horas y los mismos folds; solo cambia la información disponible.
- Ninguna feature puede usar datos posteriores a D-1 07:00 UTC. Para los modelos con lags, el lag mínimo pasa de 24 h a 48 h (un lag de 24 h para las 10:00 de D apunta a las 10:00 de D-1, que todavía no se conoce).
- Modelos mínimos: ENTSO-E, Seasonal Naive 168 (no cambia, su lag de 168 h ya es suficiente), SARIMAX y el mejor modelo de ML.
- Limitación a declarar: el pronóstico de ENTSO-E se define sobre el día local (CET/CEST) y aquí se evalúa sobre el día UTC; la diferencia es de 1 a 2 horas en los bordes del día.

### Validación walk-forward

- **Folds principales:** 12 folds mensuales en 2019. Cada fold entrena con toda la historia disponible antes del mes (train expansivo), deja un **embargo de 24 h** y evalúa todos los días del mes con pronósticos de 24 h.
- **Folds de drift:** los meses de marzo a septiembre de 2020 se evalúan aparte para medir el efecto del COVID. No se mezclan con los folds de 2019 al reportar la comparación principal.
- Los folds se definen una sola vez en `src/validation.py` y todos los modelos usan exactamente los mismos.
- El test de cada fold no participa en la selección de hiperparámetros. Para elegir hiperparámetros se usa un bloque de validación dentro del train.

### Pipeline de features (entregable 2)

Todos los modelos de ML y DL obtienen sus datos con una sola llamada:

```python
X_train, y_train, X_test, y_test, pipeline = make_fold_dataset(panel, fold)
```

`src/features.py` separa dos tipos de paso:

| Tipo | Ejemplos | Dónde se calcula |
|---|---|---|
| Sin estado | Lags, ventanas causales, calendario, feriados | Sobre toda la serie (solo miran hacia atrás) |
| Con estado | Escalado por zona, imputación de features | `FeaturePipeline.fit` con el train del fold, nunca con el test |

`make_fold_dataset` toma los límites del fold de `src/validation.py`, descarta el embargo, ajusta el pipeline con el train y transforma train y test. `tests/test_features.py` verifica que no haya fugas: cambiar un valor futuro no altera features pasadas, no hay demanda real contemporánea entre las features y `fit` no depende del bloque de test.

### Checklist anti-leakage

1. Lags construidos con `shift()` y nunca menores a 24 h, porque el pronóstico se emite un día antes.
2. Ventanas móviles calculadas sobre el pasado, con `shift` antes de `rolling`, nunca centradas.
3. Escaladores e imputaciones ajustados solo con el train de cada fold.
4. Solo covariables disponibles de antemano (sección 4).
5. Embargo de 24 h entre train y test.
6. El test se consulta una sola vez por modelo.

### Métricas

| Tipo | Métrica | Lectura |
|---|---|---|
| Puntual | MAE en MW | Error promedio en unidades del operador |
| Puntual | MASE (escala: Seasonal Naive 168 en train) | Menor que 1 significa que supera al naive |
| Puntual | Brecha contra ENTSO-E | ¿El modelo mejora al pronóstico oficial? |
| Intervalo | Cobertura empírica al 80 % y 95 % | Debe acercarse a la nominal |
| Intervalo | Violaciones superior (Y > U) e inferior (Y < L) | Con intervalo simétrico al 95 %, cerca de 2.5 % de cada lado |
| Intervalo | Ancho medio | A igual cobertura, más angosto es mejor |
| Intervalo | Test de Kupiec | ¿El número de violaciones es compatible con la tasa nominal? |
| Distribución | Pinball loss y CRPS aproximado | Calidad global de los cuantiles |

No hay una meta numérica. Se reportan los valores obtenidos y se interpretan contra el baseline y contra ENTSO-E.

### Formato común de predicciones

Todos los modelos guardan sus predicciones en `outputs/predictions/<modelo>.csv` con las columnas definidas en `src/schema.py`:

`zone, ds, fold, model, y, y_hat, lower_80, upper_80, lower_95, upper_95`

`src/schema.validate_predictions()` verifica el formato antes de guardar. Este contrato no cambia después de la etapa de Adrián.

### Intervalos por familia de modelo

| Familia | Cómo se obtiene el intervalo |
|---|---|
| Seasonal Naive y benchmark ENTSO-E | Cuantiles empíricos de los residuos de train (`src/intervals.py`) |
| ETS, ARIMA, SARIMA, SARIMAX | Intervalos nativos de statsmodels |
| LightGBM local y global, LSTM, N-BEATS | Intervalo conformal con `src/intervals.py`: cuantiles empíricos de los residuos en un bloque de calibración dentro del train |
| LightGBM cuantílico | Un modelo por cuantil (P2.5, P10, P50, P90, P97.5) |

---

## 6. Modelos

| # | Modelo | Semana del curso | Responsable | Pregunta que responde |
|---|---|---|---|---|
| 1 | Seasonal Naive 24 y 168 | 1 | Adrián | ¿Cuánto logra copiar el ciclo anterior? |
| 2 | ETS | 2 | Adrián | ¿Mejora un suavizado con estacionalidad? |
| 3 | ARIMA | 2 | Adrián | ¿Aporta modelar la dependencia lineal? |
| 4 | SARIMA | 3 | Adrián | ¿Aporta declarar la estacionalidad diaria? |
| 5 | SARIMAX con ENTSO-E | 3 | Adrián | ¿Cuánto aporta la exógena disponible de antemano? |
| 6 | LightGBM local | 4 | Ernesto | ¿Mejoran las features y un modelo no lineal? |
| 7 | LightGBM global | 5 | Ernesto | ¿Ayuda aprender de las 4 zonas a la vez? |
| 8 | LSTM | 6 | Ernesto | ¿Justifica el deep learning secuencial su costo? |
| 9 | N-BEATS | 7 | Ernesto | ¿Mejora una arquitectura moderna? |
| 10 | LightGBM cuantílico | 8 | Diego | ¿Se obtienen intervalos mejor calibrados? |
| — | Pronóstico ENTSO-E | — | Adrián | Referencia profesional externa |

Cada modelo debe compararse contra el Seasonal Naive y contra ENTSO-E bajo los mismos folds. Si un modelo complejo no gana, se reporta así: es un resultado válido y coincide con la tesis del curso.

---

## 7. Estructura del repositorio

```
proyecto-forecasting-opsd/
├── data/                  dataset curado, receipt y ficha
├── src/
│   ├── schema.py          contrato de predicciones (listo); guardar y leer predicciones: Adrián
│   ├── data.py            Adrián
│   ├── validation.py      Adrián (folds, validación interna, guardar folds)
│   ├── intervals.py       Adrián (intervalos por cuantiles de residuos, los reutiliza Ernesto)
│   ├── metrics.py         Adrián (puntuales, cobertura, tabla resumen), Diego (pinball, CRPS, Kupiec)
│   ├── plots.py           Adrián (gráfico con banda), Diego (cobertura por modelo)
│   ├── models_stats.py    Adrián
│   ├── features.py        Ernesto (pipeline sin fugas: FeaturePipeline, make_fold_dataset)
│   ├── models_ml.py       Ernesto
│   ├── models_dl.py       Ernesto
│   └── probabilistic.py   Diego
├── notebooks/
│   ├── 01_eda.ipynb                     Adrián
│   ├── 02_modelos_estadisticos.ipynb    Adrián
│   ├── 03_modelos_ml_dl.ipynb           Ernesto
│   ├── 04_probabilistico_mlops.ipynb    Diego
│   └── 05_informe_final.ipynb           Diego (documento evaluado)
├── outputs/predictions/   predicciones en formato común
├── outputs/figures/       figuras para el informe y la presentación
├── reports/model_card.md  Diego
├── reports/presentacion/  Diego
└── tests/                 test_contract.py (listo), test_features.py (anti-leakage, se activa con Ernesto)
```

**Regla de código:** la lógica reutilizable va en `src/`; los notebooks importan de `src/` y se dedican a ejecutar, mostrar y explicar. Semilla global `SEED = 42`.

---

## 8. Relevo progresivo

```
Adrián (A)  ──entrega──►  Ernesto (B)  ──entrega──►  Diego (C)  ──►  Entrega final
semanas 1–3 del curso     semanas 4–7                semana 8         30 de noviembre
```

**Adrián entrega a Ernesto:** módulos de `src/` de su etapa funcionando, folds congelados, predicciones de los modelos estadísticos y de ENTSO-E en `outputs/predictions/`, tabla de resultados y notebooks 01 y 02 ejecutados.

**Ernesto entrega a Diego:** predicciones de todos sus modelos en el mismo formato, tabla comparativa completa (Adrián + Ernesto), notebook 03 ejecutado y notas de qué funcionó y qué no.

**Diego cierra:** evaluación probabilística, notebook final, model card y presentación.

### Reglas

1. El formato de predicciones de `src/schema.py` no cambia después de la etapa de Adrián.
2. Una entrega se acepta solo si corre: el siguiente integrante ejecuta el código del anterior en su máquina antes de empezar.
3. La cadena no se detiene: lo que no esté listo al entregar se registra como deuda abierta en el informe y el siguiente integrante continúa.
4. Folds y métricas los define Adrián y no se modifican sin avisar a todo el grupo.
5. Cada integrante trabaja en una rama propia (`etapa-a-adrian`, `etapa-b-ernesto`, `etapa-c-diego`) y la integra a `main` al entregar.

---

## 9. Informe final

El notebook `05_informe_final.ipynb` sigue la indicación del profesor (resumen, métricas, gráficos y mejor modelo según cada caso) y cierra con un apartado breve que cubre lo que pide la rúbrica.

### Parte principal

| # | Sección | Contenido | Dimensión que cubre | Aporta |
|---|---|---|---|---|
| 1 | Resumen ejecutivo | Problema, qué hicimos y recomendación principal; tabla corta "si tu caso es X, usa Y" | D1, D10 | Diego |
| 2 | Problema y datos | Decisión day-ahead, audiencia, costo de cada error, 5 series, variables disponibles de antemano, extensión respecto a la clase | D1, D4, D6 | Adrián y Diego |
| 3 | Método | Walk-forward con embargo, pipeline sin fugas, los 10 modelos y cómo se obtiene cada intervalo | D5 | Adrián y Ernesto |
| 4 | Métricas generales | Todos los modelos, también los que pierden: MAE, MASE, cobertura 80/95 %, violaciones, ancho, CRPS, tiempo de entrenamiento | D7, D8 | Todos |
| 5 | Gráficos | Serie con banda y violaciones, cobertura contra nominal, error por hora, 2019 frente a 2020 | D8 | Todos |
| 6 | Mejor modelo según cada caso | Una subsección por caso, con métrica, gráfico y argumento | D7, D11 | Diego (con `best_by_case`) |
| 7 | Recomendación final | Tabla de decisión: caso, modelo, por qué, riesgo | D11 | Diego |

### Casos de la sección 6

| Caso | Pregunta |
|---|---|
| 6.1 Por zona | ¿El mejor modelo es el mismo en las 4 zonas y en el total? |
| 6.2 Por tipo de hora | ¿Quién predice mejor los picos y quién los valles? |
| 6.3 Por tipo de día | Laborables, fines de semana y feriados |
| 6.4 Normal frente a cambio de régimen | 2019 frente al COVID de 2020 |
| 6.5 Por tipo de decisión | P50 para generación base frente a intervalo para dimensionar reserva |
| 6.6 Por recursos disponibles | Precisión frente a tiempo de entrenamiento y mantenimiento |
| 6.7 Frente al operador | ¿Reemplazar, complementar o mantener el pronóstico de ENTSO-E? Se responde con el escenario justo (sección 5), no con el principal |

### Apartado final

| # | Sección | Contenido | Dimensión | Aporta |
|---|---|---|---|---|
| 8 | Alcance y límites | Nivel de análisis operacional, qué se puede afirmar y qué no, pendientes | D2, D3 | Diego |
| 9 | Ética, reproducibilidad y uso de IA | Licencia de los datos, cómo reproducir, declaración del uso de IA | D6, D9 | Diego |

---

## 10. Alcance

**Incluido:** las 5 series, horizonte de 24 h, los 10 modelos de la sección 6, intervalos al 80 % y 95 % para todos, evaluación de cobertura y violaciones, drift COVID, model card y presentación.

**Fuera de alcance:** precio y columnas `DE_LU_*`, generación observada como predictor, DeepAR, TFT completo, GPU. Como extensión opcional, si sobra tiempo: reconciliación jerárquica entre zonas y total nacional.

---

## 11. Pendientes fuera del código

| Pendiente | Responsable |
|---|---|
| Invitar a Adrián y Diego como colaboradores del repositorio en GitHub | Ernesto (dueño del repositorio) |
| Compartir la página del plan con el grupo | Ernesto |
| Supuesto de costo por MW de error para la presentación (citar fuente o declararlo como supuesto) | Diego |
| Congelar versiones exactas al final (`pip freeze > requirements.lock.txt`) | Diego |
| Integración continua en GitHub Actions que corra los tests (opcional, suma en reproducibilidad) | Adrián |

---

## 12. Referencias

- Wiese, F., et al. (2019). Open Power System Data – Frictionless data for electricity system modelling. *Applied Energy, 236*, 401–409. https://doi.org/10.1016/j.apenergy.2018.11.097
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: principles and practice* (3rd ed.). OTexts.
- Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688.
- Gneiting, T., & Katzfuss, M. (2014). Probabilistic forecasting. *Annual Review of Statistics and Its Application, 1*, 125–151.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives, 3*(2), 73–84.
- Oreshkin, B. N., et al. (2020). N-BEATS: Neural basis expansion analysis for interpretable time series forecasting. *ICLR*.
- Monografía del curso: *Forecasting de Series Temporales en Ocho Dominios Industriales*, capítulos 1–9.
