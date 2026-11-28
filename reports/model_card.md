# Model Card — Pronóstico Probabilístico de Demanda Eléctrica Day-Ahead (OPSD Germany)

> **Responsable de integración (Etapa C):** Diego (Rol C · Probabilístico, MLOps y comunicación)**Aportes previos:** Adrián (Rol A · Datos y modelos estadísticos), Ernesto (Rol B · Pipeline ML/DL y escenario justo)

---

## 1. Detalles del modelo

- **Nombre y versión:** Sistema Multi-Modelo de Pronóstico Probabilístico Day-Ahead OPSD (`v1.0.0-etapa-c`, noviembre 2026).
  - **Modelos principales recomendados por decisión:**
    - `LGBM_global` (LightGBM global con pérdida L1 e intervalo conformal sobre validación interna de 28 días): pronóstico puntual para programación de generación base.
    - `LGBM_quantile` (5 modelos LightGBM globales con `objective="quantile"` para $\tau \in \{0.025, 0.10, 0.50, 0.90, 0.975\}$ y corrección monótona de cruces): cuantiles adaptativos; en precisión puntual empata en la práctica con `LGBM_global` (diferencias menores al 1 % en feriados, fines de semana, 50Hertz y régimen COVID-19), con un costo de entrenamiento unas 46 veces mayor.
    - `SARIMAX` (`SARIMA(1,0,1)(1,0,0,24)` con exógena `tso_forecast` e intervalo gaussiano de espacio de estados): calibración probabilística al 95 % para dimensionamiento de reserva, zona Amprion y adaptación rápida bajo cambio de régimen en el total nacional (`DE`).
- **Familia:** Ensamble comparativo de Baselines (`SNaive24`, `SNaive168`, benchmark `ENTSOE`), Modelos Estadísticos de Espacio de Estados (`ETS`, `ARIMA`, `SARIMA`, `SARIMAX`), Gradient Boosted Decision Trees (`LGBM_local`, `LGBM_global`, `LGBM_quantile`) y Deep Learning (`LSTM`, `NBEATS`).
- **Fecha de entrenamiento y evaluación:** Noviembre de 2026 (rama `etapa-c-diego`, semilla global fija `SEED = 42`).
- **Propietario (owner):** Equipo de Forecasting OPSD — Adrián (Etapa A), Ernesto (Etapa B) y Diego (Etapa C).

---

## 2. Uso previsto

- **Decisión que habilita:** Programación operativa *day-ahead* (24 horas siguientes emitidas diariamente a las 00:00 UTC en el escenario principal, o en D-1 a las 08:00 UTC con anticipación de 17 a 40 h en el escenario de comparación justa) de generación eléctrica base (usando el pronóstico central $P_{50}$ / $\hat{y}$) y dimensionamiento de reserva de balance secundaria/terciaria por zona de transmisión (usando los límites superiores $P_{90}$ y $P_{97.5}$ e inferiores $P_{10}$ y $P_{2.5}$).
- **Usuarios objetivo:** Equipos de planificación de operación de red de los operadores del sistema de transmisión (TSO: 50Hertz, Amprion, TenneT, TransnetBW) y analistas cuantitativos de energía.
- **Usos no previstos (fuera de alcance):**
  - Despacho intradiario en tiempo real o control automático de frecuencia de sub-hora (15 minutos o segundos).
  - Especulación financiera directa sobre precios *day-ahead* (las columnas `DE_LU_*` tienen cobertura < 35 % y fueron excluidas).
  - Extrapolación directa a otras redes eléctricas fuera de Alemania sin re-entrenamiento y validación walk-forward local.
  - Inferencia causal de políticas públicas o atribución causal del efecto COVID-19.

---

## 3. Datos

- **Fuente:** Open Power System Data (*Time series*, versión `2020-10-06`), derivada de ENTSO-E Transparency Platform.
- **Archivo e integridad verificada:** `data/germany_energy.csv` (50,401 filas × 43 columnas, frecuencia horaria en UTC).
  - **SHA-256:** `b0aa46353d19a7c0d398f737b22ea4bf7a3041666ebfe208de3c7dc9782665ec` (verificado automáticamente en `tests/test_contract.py` contra `data/germany_energy.csv.receipt.json`).
- **Series modeladas (5 series, en MW):**
  - 4 zonas TSO: `50hertz` (media ~10,371 MW), `amprion` (~21,116 MW), `tennet` (~17,352 MW), `transnetbw` (~7,021 MW).
  - Total nacional: `DE` (~55,859 MW), que equivale a la suma física de las 4 zonas TSO (mediana del cociente = 1.000). **Regla crítica:** nunca sumar el impacto o error de `DE` con el de las 4 zonas TSO, pues produce doble conteo.
- **Periodo de entrenamiento y evaluación (Walk-Forward con embargo de 24 h):**
  - Historia inicial de entrenamiento: desde `2015-01-01 00:00 UTC`.
  - **Comparación principal (`main`):** 12 folds mensuales en 2019 (`2019-01` a `2019-12`, 8,760 horas por zona, 43,800 filas por modelo).
  - **Evaluación de concept drift (`drift`):** 7 folds mensuales de marzo a septiembre de 2020 (`2020-03` a `2020-09`, 5,136 horas por zona, 25,680 filas por modelo). Enero y febrero de 2020 no forman parte del backtesting congelado en `outputs/folds.csv` y nunca se mezclan.
- **Covariables y disponibilidad ex-ante:**
  - **Incluidas (100 % ex-ante):** rezagos de la demanda ($\ge 24\text{ h}$ en escenario principal: 24, 48, 168 h; $\ge 48\text{ h}$ en escenario justo: 48, 72, 168 h), estadísticos móviles causales (`mean`, `std`, `min`, `max` de 24 y 168 h desplazados 24/48 h hacia atrás), calendario cíclico en hora local de Berlín (`Europe/Berlin`), feriados nacionales alemanes (`holidays.Germany`) y feriado 7 días antes (`is_holiday_lag7`), pronóstico oficial day-ahead del operador (`tso_forecast`) y su error rezagado (`tso_error_lag24` / `48`).
  - **Excluidas por riesgo de fuga (*oracle*) o cobertura incompleta:** generación solar y eólica observada (disponible solo ex-post), capacidad instalada (termina en dic-2019) y precios `DE_LU_*` (solo desde oct-2018).

---

## 4. Supuestos

1. **Protocolo operativo day-ahead (Decisión D2):** Los parámetros, escaladores por zona (`FeaturePipeline.zone_scale_`) e hiperparámetros (*early stopping* en los últimos 28 días del train con `inner_validation_split`) se estiman una sola vez por fold mensual usando únicamente datos $\le \text{train\_end}$. En cada emisión diaria el estado/rezagos se actualizan con observaciones reales previas al origen.
2. **Imputación causal (Decisión D1):** El hueco de 24 horas en `tso_forecast` del 24 de septiembre de 2018 (en `DE` y `transnetbw`) se imputa causalmente con la misma hora 168 h antes, luego forward-fill hasta 24 h y mediana del train del fold.
3. **Distinción punto vs. cuantil:** En `LGBM_quantile`, `LGBM_global` y `LGBM_local` (entrenados con pérdida L1 / pinball $\tau=0.50$), `y_hat` estima la **mediana condicional ($P_{50}$)**, mientras que en `ETS`, `ARIMA`, `SARIMA` y `SARIMAX` `y_hat` estima la **media condicional**.
4. **Independencia en Kupiec POF:** El test de razón de verosimilitud de Kupiec supone ensayos Bernoulli independientes. Dado que el pronóstico day-ahead emite bloques de 24 horas con autocorrelación horaria, los p-valores de Kupiec se reportan como **diagnósticos descriptivos de calibración incondicional**, no como certificación de independencia condicional.
5. **Escenario económico:** Los cálculos de costo de desbalance en euros (€) se formulan bajo **supuestos explícitos de escenario** ($|e_t|\text{ MW} \times 1\text{ h} = |e_t|\text{ MWh}$, con penalización asimétrica hipotética por déficit y exceso), aclarando que una reducción de MAE o de violaciones **no equivale a ahorro contable probado** sin un modelo de mercado de balance en tiempo real.

---

## 5. Métricas medidas (Backtesting Congelado)

### 5.1 Resultados por zona en 2019 (`main`, 12 folds, $n = 8,760\text{ h}$ por zona)

#### A. Modelo Cuantílico (`LGBM_quantile` — Etapa C)

| Zona                 |         MAE (MW) |            MASE | Cobertura 80 % | Cobertura 95 % | Viol. sup. 95 % | Viol. inf. 95 % | Ancho 95 % (MW) | CRPS aprox. (MW) |
| -------------------- | ---------------: | --------------: | -------------: | -------------: | --------------: | --------------: | --------------: | ---------------: |
| **50hertz**    | **457.05** | **0.695** |          0.644 |          0.856 |          6.80 % |          7.61 % |         1,817.2 |           108.95 |
| **amprion**    |           493.71 |           0.491 |          0.716 |          0.910 |          3.74 % |          5.23 % |         2,262.3 |           113.47 |
| **tennet**     |           444.94 |           0.629 |          0.648 |          0.863 |          8.53 % |          5.22 % |         2,091.3 |           110.60 |
| **transnetbw** |           186.88 |           0.435 |          0.716 |          0.904 |          5.39 % |          4.17 % |           964.3 |  **44.07** |
| **DE (Total)** |         1,040.66 |           0.439 |          0.696 |          0.910 |          5.41 % |          3.58 % |         5,477.6 | **247.21** |

*(Cruces de cuantiles previos a corrección en los 19 folds: 4,611 de 69,480 filas = **6.636 %**, 100 % corregidos monótonamente por fila).*

#### B. Mejor Modelo Puntual Global (`LGBM_global` — Etapa B, intervalo conformal 28 d)

| Zona                 |           MAE (MW) |            MASE | Cobertura 80 % | Cobertura 95 % | Viol. sup. 95 % | Viol. inf. 95 % | Ancho 95 % (MW) | CRPS aprox.* (MW) |
| -------------------- | -----------------: | --------------: | -------------: | -------------: | --------------: | --------------: | --------------: | ----------------: |
| **50hertz**    |             459.27 |           0.699 |          0.773 |          0.923 |          3.22 % |          4.52 % |         2,223.8 |  **105.09** |
| **amprion**    |             492.96 |           0.490 |          0.760 |          0.920 |          2.88 % |          5.14 % |         2,370.5 |            114.95 |
| **tennet**     |             443.89 |           0.627 |          0.769 |          0.922 |          3.81 % |          3.94 % |         2,237.6 |  **103.89** |
| **transnetbw** |   **186.75** | **0.434** |          0.761 |          0.913 |          4.06 % |          4.61 % |           934.4 |             45.30 |
| **DE (Total)** | **1,036.86** | **0.437** |          0.757 |          0.905 |          3.70 % |          5.78 % |         4,949.6 |            247.71 |

#### C. Mejor Modelo Estadístico Calibrado (`SARIMAX` — Etapa A, intervalo gaussiano nativo)

| Zona                 |         MAE (MW) |            MASE | Cobertura 80 % |  Cobertura 95 % | Viol. sup. 95 % | Viol. inf. 95 % | Ancho 95 % (MW) | CRPS aprox.* (MW) |
| -------------------- | ---------------: | --------------: | -------------: | --------------: | --------------: | --------------: | --------------: | ----------------: |
| **50hertz**    |           594.68 |           0.904 |          0.832 | **0.953** |          2.04 % |          2.69 % |         3,039.7 |            131.64 |
| **amprion**    | **424.88** | **0.422** |          0.866 | **0.962** |          0.95 % |          2.83 % |         2,371.9 |   **99.56** |
| **tennet**     |           929.80 |           1.313 |          0.810 |           0.893 |          8.57 % |          2.13 % |         4,396.6 |            243.20 |
| **transnetbw** |           229.75 |           0.534 |          0.847 | **0.952** |          3.66 % |          1.10 % |         1,243.7 |             52.54 |
| **DE (Total)** |         1,117.09 |           0.471 |          0.839 | **0.956** |          2.75 % |          1.68 % |         5,862.0 |            255.33 |

*(\*En modelos que solo reportan bandas + predicción puntual, `crps_approx` es una aproximación de 5 puntos sobre `[lower_95, lower_80, y_hat, upper_80, upper_95]`).*

### 5.2 Resumen de Drift COVID-19 (Marzo–Septiembre 2020, 7 folds, $n = 5,136\text{ h}$ por zona)

- En **las 4 zonas TSO**, `LGBM_quantile` y `LGBM_global` mantienen el menor MAE en 2020 (`50hertz`: **387.65 MW** cuantílico vs 387.84 global; `amprion`: **495.31 MW** cuantílico vs 495.82 global; `tennet`: **516.57 MW** global vs 516.63 cuantílico; `transnetbw`: **177.89 MW** cuantílico vs 177.94 global).
- En **Alemania (`DE`)**, `SARIMAX` pasa al primer lugar en 2020 con **1,011.75 MW** (−9.4 % respecto a 2019), superando a `LGBM_quantile` (**1,097.49 MW**, +5.5 %) y `LGBM_global` (**1,098.72 MW**, +6.0 %), gracias a que el filtro de Kalman actualiza su nivel hora a hora tras el desplome de −9.0 % del confinamiento.
- En el **escenario justo frente a ENTSO-E** (emisión D-1 08:00 UTC, anticipación 17–40 h, `outputs/results_justo.csv`), `LGBM_global_justo` supera al operador oficial en **4 de 5 zonas** (`DE`: 1,230.9 vs 1,989.2 MW, −38.1 %; `50hertz`: 514.1 vs 1,066.9 MW; `tennet`: 516.5 vs 1,164.1 MW; `transnetbw`: 231.0 vs 316.5 MW) y queda prácticamente empatado en `amprion` (522.0 vs 513.1 MW, donde gana `SARIMAX_justo` con 498.5 MW).

---

## 6. Limitaciones conocidas

1. **Sub-cobertura en intervalos GBDT (conformal de 28 días y cuantílico directo):**
   - `LGBM_global` (conformal 28 d) alcanza cobertura 95 % de **0.905–0.923** (80 %: **0.757–0.773**).
   - `LGBM_quantile` alcanza cobertura 95 % de **0.856–0.910** en 2019 (80 %: **0.644–0.716**) y mejora en 2020 a **0.867–0.927**. Aunque genera bandas dinámicas que se ensanchan en horas punta y feriados (logrando el mejor CRPS en `DE`, `amprion` y `transnetbw`), los árboles cuantílicos en P2.5/P97.5 sufren estrechamiento por particionamiento finito sin corrección conformalizada (*Conformalized Quantile Regression*, CQR). No se ajustaron los intervalos mirando el test para preservar la integridad científica.
2. **Feriados regionales no codificados (Decisión E1):** Solo se marcaron los 9 feriados nacionales alemanes (`is_holiday = 1`). Los feriados regionales (p. ej. *Corpus Christi*, *Todos los Santos*) tienen `is_holiday = 0` porque las fronteras de los 4 TSO no coinciden exactamente con los *Länder*. Los feriados siguen siendo el segmento de mayor error (**644.2 MW** medio en `LGBM_quantile`).
3. **Sesgo estructural del pronóstico de ENTSO-E en TenneT:** El operador subestima sistemáticamente la carga en TenneT (violaciones superiores del 10.89 % al 95 % en 2019), lo que degrada a `SARIMAX` (929.8 MW en escenario principal, 1,951.5 MW en escenario justo). La ablación demostró que `LGBM_global_sin_tso` reduce el MAE en TenneT de 443.9 a **414.2 MW**.
4. **Comparabilidad de tiempos de cómputo:** `LSTM` (40.3 s) y `NBEATS` (61.7 s) se entrenaron en GPU (RTX 5070 Ti) sin reajuste final sobre todo el train, mientras que `LGBM_global` (199.7 s) y `LGBM_quantile` (2,328 s wall-clock / 9,135.6 s CPU-zonas para $5 \times 19 = 95$ modelos globales) se ejecutaron en CPU con 4 procesos en paralelo.
5. **Desfase horario en el escenario justo:** El pronóstico day-ahead de ENTSO-E se publica para el día local CET/CEST y la evaluación del contrato se realiza sobre días UTC (1 a 2 h de diferencia en los bordes).

---

## 7. Riesgos y consideraciones éticas

- **Asimetría de riesgo operativo (Déficit vs. Exceso):** En operación de red, una **violación superior** ($Y_t > U_{95}$, demanda real supera la banda superior) implica déficit de generación programada y obliga a activar reserva de emergencia cara o arriesgar estabilidad de frecuencia. Una **violación inferior** ($Y_t < L_{95}$) implica sobrecosto por generación ociosa o vertimiento. Usar un intervalo mal calibrado en la cola superior (como `ENTSOE` o `SARIMAX` en TenneT con >8.5 % de violaciones superiores) expone al TSO a déficit recurrente en horas punta (08:00–19:59 hora de Berlín).
- **Transparencia y licencia:** Datos públicos abiertos bajo atribución OPSD / ENTSO-E (Wiese et al., 2019). No contienen datos personales ni información sensible de consumidores individuales.

---

## 8. Plan de monitoreo en producción (MLOps)

> **Nota aclaratoria:** Los umbrales siguientes son **reglas operativas de ingeniería asumidas** (basadas en el capítulo 9 de la monografía del curso y en la evidencia empírica de 2019–2020), **no umbrales regulatorios oficiales** de la Bundesnetzagentur ni de ENTSO-E.

| Señal monitoreada                                                     | Ventana de cálculo                                                       | Umbral de alerta                                                                                   | Acción operativa                                                                                                                                                          | Responsable                         |
| ---------------------------------------------------------------------- | ------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------- |
| **Drift de MAE**                                                 | Móvil de 7 y 28 días por zona                                           | Deterioro **> 25 %** respecto al MAE baseline del train/validación de la zona               | Investigar cambio de nivel (p. ej. shock industrial/confinamiento), activar fallback a `SARIMAX` en `DE` y disparar reentrenamiento fuera de ciclo                     | Ingeniero ML / MLOps de guardia     |
| **Cobertura empírica 80 %** ($[P_{10}, P_{90}]$)              | Móvil de 28 días ($672\text{ h}$)                                     | Fuera del rango **[0.75, 0.85]**                                                             | Recalibrar aditivamente los cuantiles mediante *Conformalized Quantile Regression* (CQR) sobre los últimos 28–56 días observados                                      | Científico de Datos de Forecasting |
| **Cobertura empírica 95 %** ($[P_{2.5}, P_{97.5}]$)           | Móvil de 28 días ($672\text{ h}$)                                     | Fuera del rango **[0.92, 0.98]** o p-valor descriptivo de Kupiec $< 0.01$ sostenido        | Ensanchar banda de reserva con cuantiles empíricos de residuos recientes o conmutar dimensionamiento de reserva a `SARIMAX`                                             | Planificador de Reserva TSO         |
| **Violaciones superiores 95 %** ($Y_t > U_{95}$)               | Móvil de 14 días, segmentado en **horas punta (08–19h Berlín)** | Tasa **> 6.0 %** (nominal 2.5 %; en 2019–2020 la tasa en punta ya es de 4.4–5.7 % según el modelo, por lo que se recomienda calibrar por franja horaria antes de producción) o racha de $\ge 4\text{ h}$ consecutivas en un mismo día | Alerta de subestimación (riesgo de déficit); en `tennet`, desactivar `tso_forecast` (`LGBM_global_sin_tso`) e incrementar margen de reserva rodante                | Centro de Control de Red / MLOps    |
| **Integridad y antigüedad de datos (`tso_forecast` y carga)** | En cada emisión diaria (00:00 UTC / D-1 08:00 UTC)                       | Retraso $> 1\text{ h}$, hueco $> 24\text{ h}$ o salto $> 4\sigma$                            | Ejecutar `impute_causal(seasonal_lag=168, limit=24, fill_value=mediana_train)`; si falla la publicación de ENTSO-E, conmutar automáticamente a `LGBM_global_sin_tso` | Ingeniería de Datos                |

---

## 9. Política de reentrenamiento

1. **Cadencia regular (Walk-Forward Mensual Expansivo + Escalado Reciente):**
   - **Reestimación mensual** al inicio de cada mes (respetando embargo de 24 h) con **ventana expansiva** desde 2015 para los árboles de `LGBM_global` y `LGBM_quantile` (capturando múltiples ciclos anuales y feriados), combinada con actualización de `FeaturePipeline.zone_scale_` y *early stopping* sobre los últimos 28 días (`inner_validation_split`).
   - Para `SARIMAX` y `ETS`, mantener **ventana deslizante de 365 días** (Decisión D5/D8) con filtrado causal diario de estados (Decisión D2), lo que demostró en marzo–septiembre de 2020 la adaptación más rápida al cambio brusco de nivel (−9.4 % de MAE en `DE`).
2. **Calibración de intervalos (Mejora post-Etapa C):**
   - La evidencia de 2019–2020 demuestra que 28 días de validación interna producen bandas conformales ligeramente estrechas (cobertura 95 % de 0.905–0.923) mientras que toda la historia del train (Decisión D4) alcanza ~0.946. Se recomienda incorporar **Conformalized Quantile Regression (CQR)** combinando la forma heterocedástica de `LGBM_quantile` con una ventana de calibración de residuos de **90 a 365 días** (con pesos exponenciales recientes cuando se detecte drift > 25 %).
3. **Disparador por cambio de régimen (Trigger-based Retraining):**
   - Si el monitor detecta una caída o subida estructural del nivel medio de demanda $> 5\text{ \%}$ durante 14 días consecutivos (como ocurrió en el confinamiento del 23 de marzo al 10 de mayo de 2020 con −9.0 %), re-ajustar inmediatamente el escalador `zone_scale_` con los últimos 28 días para eliminar el sesgo de nivel en los modelos globales.
