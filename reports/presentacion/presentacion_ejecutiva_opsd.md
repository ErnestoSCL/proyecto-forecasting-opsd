# Presentación Ejecutiva · Pronóstico Probabilístico Day-Ahead de la Demanda Eléctrica en Alemania (OPSD)

**Equipo del Proyecto Integrador:** Adrián (Etapa A · Datos y Estadísticos) · Ernesto (Etapa B · ML, DL y Escenario Justo) · Diego (Etapa C · Probabilístico, MLOps y Decisión)  
**Audiencia:** Dirección de Planificación Operativa de Red (TSOs alemanes) y Comité de Ciencia de Datos  
**Fecha de entrega:** 30 de noviembre de 2026 · **Formato:** 12 diapositivas ejecutivas (con documento HTML interactivo adjunto para exportación directa a PDF / PPTX)

---

## Diapositiva 1 · El Problema del Operador (TSO) y el Costo Asimétrico del Error

### ¿Por qué un pronóstico puntual no basta para operar la red eléctrica?
* **La decisión operativa day-ahead:** Cada día el operador de transmisión (TSO) debe programar con 24 horas de anticipación cuánta **generación base** despachar y cuánta **reserva de balance** contratar para cada hora del día siguiente.
* **Dos errores con consecuencias físicas y económicas asimétricas:**
  * **Subestimar la demanda ($Y_t > \hat{Y}_t$, déficit / violación superior $Y_t > U_t$):** Falta energía en la red; obliga a activar reserva secundaria/terciaria de emergencia a alto costo o arriesga caídas de frecuencia.
  * **Sobreestimar la demanda ($Y_t < \hat{Y}_t$, exceso / violación inferior $Y_t < L_t$):** Se contrató y despachó generación que no se consumió (costo de capacidad ociosa o redespacho a pérdida).
* **De un punto a una distribución calibrada:**
  * El pronóstico central ($P_{50}$) guía el despacho base.
  * Las bandas al **80 % ($[P_{10}, P_{90}]$)** y **95 % ($[P_{2.5}, P_{97.5}]$)** dimensionan el requerimiento de reserva con probabilidad explícita.
* **Pregunta central del proyecto:** Bajo una validación temporal estricta sin fugas de información, ¿qué familia de modelos predice mejor la demanda horaria por zona en Alemania, y sus intervalos cumplen realmente la cobertura que prometen?

---

## Diapositiva 2 · Datos, Contrato de Integridad y Extensión respecto al Curso

### Panel OPSD Germany (2015–2020): 5 series horarias verificadas por contrato
* **Fuente y trazabilidad:** Open Power System Data (`2020-10-06`, ENTSO-E Transparency Platform), `data/germany_energy.csv` (**50,401 horas** en rejilla UTC continua sin saltos ni duplicados, SHA-256 `b0aa4635...665ec` verificado en tests).
* **Las 5 series (4 TSOs + Total Nacional):**
  * **Amprion** (Oeste, media 21,116 MW) · **TenneT** (Centro-norte, 17,352 MW) · **50Hertz** (Este, 10,371 MW, +20.6 % de crecimiento 2015–2018) · **TransnetBW** (Sudoeste industrial, 7,021 MW).
  * **Alemania (`DE`, 55,859 MW):** Suma exacta de las 4 zonas (mediana del cociente = 1.000). **Regla metodológica:** nunca sumar los errores en MW de `DE` con los de las 4 zonas al estimar impacto económico (evita doble conteo).

| Dimensión | Análisis visto en clase (Semana 6) | Extensión de este proyecto |
|---|---|---|
| **Alcance espacial** | Solo serie nacional (`DE`) | Panel de **4 zonas TSO + total nacional** con modelos locales y globales (*cross-learning*) |
| **Tipo de salida** | Solo pronóstico puntual | **Intervalos al 80 % y 95 %**, cobertura empírica, violaciones sup./inf., Pinball, CRPS y Kupiec |
| **Variables exógenas** | Sin exógena disponible ex-ante | `tso_forecast` (publicado D-1, **no es oracle**), imputado causalmente con rezago 168 h |
| **Benchmark externo** | Sin referencia profesional | Comparación contra **ENTSO-E oficial** en escenario principal y **escenario justo (D-1 08:00 UTC)** |
| **Cambio de régimen** | Ventana estática de 730 días | **Concept drift real por COVID-19** en marzo–septiembre de 2020 (−9.0 % en confinamiento) |

---

## Diapositiva 3 · Diseño Metodológico: Validación Walk-Forward y Checklist Anti-Leakage

### Rigor científico: los 19 folds congelados y pipeline único sin fugas
* **Esquema Walk-Forward (`outputs/folds.csv`):**
  * `TRAIN [desde 2015-01-01]` $\longrightarrow$ **`EMBARGO (24 h vacías)`** $\longrightarrow$ `TEST [1 mes completo, emisiones diarias 00:00 UTC de 24 h]`.
  * **12 folds principales (`main`, 2019):** 8,760 horas por zona (43,800 filas por modelo).
  * **7 folds de drift (`drift`, mar–sep 2020):** 5,136 horas por zona (25,680 filas por modelo). Enero y febrero de 2020 no se mezclan.
  * **Validación interna (`inner_validation_split`):** Últimos **28 días del train** de cada fold para elegir órdenes, ventanas, *early stopping* y cuantiles conformales. **El bloque de test se consulta una sola vez para medir.**
* **Pipeline único (`make_fold_dataset`) verificado por 135 tests automáticos (`pytest`):**
  1. **Sin estado (solo miran al pasado):** Rezagos $\ge 24\text{ h}$ (`lag_24`, `lag_48`, `lag_168`; o $\ge 48\text{ h}$ en escenario justo), ventanas móviles causales (`shift(24)` antes de `rolling` de 24 y 168 h), calendario cíclico en hora de Berlín, feriados nacionales y `is_holiday_lag7`, pronóstico del operador y su error hace 24 h.
  2. **Con estado (`FeaturePipeline.fit` solo en train):** Escalado dividiendo cada serie en MW por su media de train del fold e imputación causal con respaldo en la mediana del train.
  3. **Exclusión estricta de variables *oracle*:** Generación solar y eólica observada queda prohibida como predictor.

---

## Diapositiva 4 · Mapa de las 4 Familias y 12 Modelos Evaluados

### De la regla más simple al Deep Learning y Gradient Boosting Cuantílico

| Familia | Modelos evaluados | Cómo pronostica el punto ($\hat{y}$) | Cómo construye los intervalos 80 % y 95 % | Tiempo total (19 folds) |
|---|---|---|---|---:|
| **1. Referencia y Baselines** (Etapa A) | `ENTSOE` (operador), `SNaive24`, `SNaive168` | Pronóstico oficial D-1 / copiar hace 24 h o 168 h | **Cuantiles empíricos** de los residuos en toda la historia del train (Decisión D4) | $< 1\text{ s}$ (CPU) |
| **2. Estadísticos de Espacio de Estados** (Etapa A) | `ETS(A,N,A)`, `ARIMA`, `SARIMA`, `SARIMAX` | Filtro de Kalman causal actualizado día a día sin reestimar parámetros (ventana 365 d) | **Intervalos gaussianos nativos** de `statsmodels` ($\pm 1.28\sigma, \pm 1.96\sigma$) | $95\text{ s} - 881\text{ s}$ (CPU) |
| **3. Machine Learning y Deep Learning** (Etapa B) | `LGBM_local`, `LGBM_global`, `LSTM`, `NBEATS` | Árboles GBDT (pérdida L1) / Redes neuronales globales con ventana de 168 h + exógenas futuras | **Intervalo conformal** (`empirical_interval` sobre los residuos de los 28 días de validación interna) | $150 - 200\text{ s}$ (CPU) / $40 - 62\text{ s}$ (GPU) |
| **4. Probabilístico Directo** (Etapa C) | `LGBM_quantile` | Mediana condicional directa **$P_{50}$** ($\tau = 0.50$) sobre el panel global | **5 modelos LightGBM independientes** ($\tau \in \{0.025, 0.10, 0.50, 0.90, 0.975\}$) con corrección monótona de cruces (`fix_quantile_crossing`) | $2,328\text{ s}$ reloj ($9,136\text{ s}$ CPU) |

*(Todos los modelos exportan al contrato inmutable `src/schema.py`: 69,480 filas validadas por archivo).*

---

## Diapositiva 5 · Resultados Puntuales por Zona en 2019 (12 Folds Principales)

### `LGBM_global` y `LGBM_quantile` dominan en 3 zonas y el total nacional; `SARIMAX` en Amprion y `LSTM` en TenneT

| Modelo | DE (Total) MAE (MW) | Amprion MAE (MW) | TenneT MAE (MW) | 50Hertz MAE (MW) | TransnetBW MAE (MW) | MASE Medio (4 TSOs) |
|---|---:|---:|---:|---:|---:|---:|
| **LGBM_global** | **1,036.9** | 493.0 | 443.9 | 459.3 | **186.8** | **0.563** |
| **LGBM_quantile** (P50) | 1,040.7 | 493.7 | 444.9 | **457.0** | 186.9 | **0.562** |
| **LGBM_local** | 1,141.1 | 475.2 | 460.6 | 494.6 | 194.4 | 0.582 |
| **LSTM** | 1,223.1 | 598.0 | **440.1** | 484.5 | 248.2 | 0.632 |
| **NBEATS** | 1,440.8 | 652.1 | 505.9 | 491.1 | 260.9 | 0.679 |
| **SARIMAX** | 1,117.1 | **424.9** | 929.8 | 594.7 | 229.7 | 0.794 |
| **ENTSOE** (Referencia) | 1,989.2 | 513.1 | 1,164.1 | 1,066.9 | 316.5 | 1.129 |
| **SNaive168** | 2,558.1 | 1,075.5 | 833.1 | 757.6 | 457.2 | 1.116 |
| **ARIMA / SARIMA / ETS / SNaive24** | $3,678 - 4,558$ | $1,391 - 1,669$ | $1,120 - 1,398$ | $837 - 1,023$ | $633 - 760$ | $1.427 - 1.738$ |

* **Hallazgos clave:**
  1. **El aprendizaje cruzado (*cross-learning*) funciona:** `LGBM_global` supera a `LGBM_local` en 4 de 5 series (en `DE` baja de 1,141 a 1,037 MW).
  2. **Más complejidad no implica menor error:** `LSTM` y `NBEATS` no superan a LightGBM global salvo en TenneT por apenas 3.8 MW (`LSTM` 440.1 vs 443.9 MW).
  3. **El sesgo del operador en TenneT:** En la ablación sin `tso_forecast`, `LGBM_global_sin_tso` mejora en TenneT de 443.9 a **414.2 MW**, demostrando que el pronóstico oficial estorba en esa zona.

---

## Diapositiva 6 · Calibración Probabilística (80 % y 95 %), Sharpness y CRPS

### El dilema fundamental: Calibración exacta (`SARIMAX`) vs. Nitidez adaptativa (`LGBM_quantile` / `LGBM_global`)

![Cobertura por modelo](../../outputs/figures/cobertura_por_modelo_2019.png)

| Modelo (Media 4 Zonas TSO / DE en 2019) | Cobertura 80 % (Nom. 0.80) | Cobertura 95 % (Nom. 0.95) | Viol. Sup. 95 % (Riesgo Déficit) | Viol. Inf. 95 % (Exceso) | Ancho Banda 95 % (4 TSOs / DE, MW) | CRPS Aprox. (4 TSOs / DE, MW) |
|---|---:|---:|---:|---:|---:|---:|
| **SARIMAX** (Gaussiano nativo) | **0.839 / 0.839** | **0.940 / 0.956** | **3.8 % / 2.8 %** | 2.2 % / 1.7 % | 2,763 / 5,862 | 131.7 / 255.3 |
| **LGBM_global** (Conformal 28 d) | 0.766 / 0.757 | 0.920 / 0.905 | 3.5 % / 3.7 % | 4.6 % / 5.8 % | 1,942 / **4,950** | **92.3** / 247.7 |
| **LGBM_quantile** (Cuantiles directos) | 0.681 / 0.696 | 0.883 / **0.910** | 6.1 % / 5.4 % | 5.6 % / 3.6 % | **1,784** / 5,478 | 94.3 / **247.2** |
| **LSTM** (Conformal 28 d) | 0.762 / 0.769 | 0.919 / 0.906 | 3.7 % / 4.1 % | 4.4 % / 5.3 % | 2,114 / 6,044 | 105.1 / 310.7 |
| **ENTSOE** (Empírico train) | 0.754 / 0.746 | 0.940 / 0.941 | 3.4 % / 4.1 % | 2.6 % / 1.8 % | 3,378 / 8,283 | 165.3 / 409.1 |
| **SNaive168** (Empírico train) | 0.745 / 0.780 | **0.949 / 0.945** | 2.4 % / 2.6 % | 2.7 % / 2.9 % | 4,973 / 18,028 | 208.2 / 732.1 |

* **Balance calibración–ancho (*sharpness*):** `SNaive168` y `SNaive24` cubren ~95 %, pero con bandas de **18,028 a 31,710 MW** en `DE` (inútiles para operar). `LGBM_quantile` logra el **mejor CRPS en `DE` (247.2 MW), `amprion` (113.5 MW) y `transnetbw` (44.1 MW)** y corrige el **6.64 %** de cruces de cuantiles, pero sus colas P2.5/P97.5 quedan estrechas (0.856–0.910). `SARIMAX` ofrece la **mejor calibración al 95 % (0.953–0.962 en 4 series)** con un ancho razonable (5,862 MW en `DE`).

---

## Diapositiva 7 · Diagnóstico de Violaciones, Perfil Horario y Límites del Test de Kupiec

### ¿Cuándo y hacia qué lado fallan los intervalos de predicción?

![Perfil horario de error y violaciones](../../outputs/figures/perfil_hora_error_violaciones_DE_2019.png)

* **Concentración de violaciones superiores ($Y_t > U_{95}$):**
  * En **horas punta (08:00–19:59 hora local de Berlín)** y **mañanas post-feriado**, el incremento brusco de carga industrial genera picos de subestimación.
  * En **TenneT**, el operador (`ENTSOE`) sufre **10.89 % de violaciones superiores** al 95 % (954 horas al año por encima de P97.5 frente a las 219 nominales) y solo 0.67 % inferiores. `LGBM_global` equilibra ambas colas (3.81 % superior y 3.94 % inferior).
* **Lectura rigurosa del Test POF de Kupiec:**
  * A nivel anual ($n = 8,760\text{ h}$), cualquier desviación $> 0.6\text{ puntos porcentuales}$ respecto a 0.95 produce $p < 0.05$: solo `SARIMAX` (en `50hertz` $p=0.256$ y `transnetbw` $p=0.300$), `SNaive168` (en 4 zonas, $p \in [0.081, 0.732]$) y `SNaive24` (en `DE` $p=0.526$ y `amprion` $p=0.348$) no rechazan $H_0$.
  * **Limitación metodológica crítica:** El test de Kupiec asume independencia Bernoulli i.i.d. En pronóstico *day-ahead* se emiten bloques de 24 horas cuyos errores están fuertemente autocorrelacionados (rachas de violación en un mismo día feriado o frío). Por tanto, los p-valores de Kupiec se utilizan como **indicador descriptivo de cobertura incondicional**, nunca como prueba formal de independencia.

---

## Diapositiva 8 · Robustez y Concept Drift: Régimen Normal (2019) vs. COVID-19 (Mar–Sep 2020)

### Impacto del confinamiento (−9.0 % de demanda): ¿Se mantiene el ranking y la cobertura?

![Drift COVID 2019 vs 2020](../../outputs/figures/drift_covid_2019_vs_2020_DE.png)

| Zona | Mejor MAE 2019 (MW) | Mejor MAE COVID 2020 (MW) | Cambio MAE `LGBM_quantile` (2019 $\to$ 2020) | Cambio MAE `SARIMAX` (2019 $\to$ 2020) | Mejor Calibración 95 % en COVID 2020 |
|---|---|---|---|---|---|
| **DE (Total)** | `LGBM_global` (1,036.9) | **`SARIMAX` (1,011.8)** | $1,040.7 \to 1,097.5$ (+5.5 %) | $1,117.1 \to 1,011.8$ (**−9.4 %**) | `ENTSOE` (0.930) / `LSTM` (0.932) |
| **50hertz** | `LGBM_quantile` ≈ `LGBM_global` (457.0 / 459.3) | **`LGBM_quantile` ≈ `LGBM_global` (387.7 / 387.8)** | $457.0 \to 387.7$ (−15.2 %) | $594.7 \to 424.8$ (−28.6 %) | `ARIMA` (0.951) / `LGBM_local` (0.952) |
| **amprion** | `SARIMAX` (424.9) | **`LGBM_quantile` ≈ `LGBM_global` (495.3 / 495.8)** | $493.7 \to 495.3$ (+0.3 %) | $424.9 \to 518.3$ (+22.0 %) | **`LSTM` (0.952)** / `LGBM_global` (0.940) |
| **tennet** | `LSTM` (440.1) | **`LGBM_global` = `LGBM_quantile` (516.6)** | $444.9 \to 516.6$ (+16.1 %) | $929.8 \to 722.1$ (−22.3 %) | **`SARIMAX` (0.953)** |
| **transnetbw** | `LGBM_global` (186.8) | **`LGBM_quantile` = `LGBM_global` (177.9)** | $186.9 \to 177.9$ (−4.8 %) | $229.7 \to 184.0$ (−19.9 %) | `LSTM` (0.940) / `LGBM_global` (0.934) |

* **¿Por qué gana `SARIMAX` en `DE` durante el COVID y LightGBM en las zonas TSO?**
  * Durante marzo–mayo de 2020 el operador (`ENTSOE`) sobreestimó la demanda nacional entre 1.3 y 1.9 GW (sus violaciones en 2020 pasan a ser **7.01 % inferiores y 0.02 % superiores** en `DE`).
  * `SARIMAX` filtra el estado hora a hora y corrige el cambio de nivel inmediatamente. Los modelos globales (`LGBM_global` / `LGBM_quantile`), en cambio, mantienen la mejor precisión en las **4 zonas TSO** y sus intervalos **no colapsan**: la cobertura 95 % de `LGBM_quantile` en `DE` sube de **0.910 a 0.927** y la de `LGBM_global` de **0.905 a 0.921**.
  * *(Nota científica: el cambio entre 2019 y mar–sep 2020 se reporta como **drift empírico observado** coincidente con la pandemia, sin afirmar causalidad aislada).*

---

## Diapositiva 9 · Caso 6.7: Comparación Justa frente al Operador ENTSO-E (D-1 08:00 UTC)

### Igualdad de información (`outputs/results_justo.csv` y `error_por_anticipacion.png`)

![Error por hora de anticipación](../../outputs/figures/error_por_anticipacion.png)

* **¿Por qué no basta la tabla principal para evaluar a ENTSO-E?**
  * En el escenario principal (emisión D 00:00 UTC), nuestros modelos conocen la demanda real hasta las **23:00 de D-1** (anticipación de 1 a 24 h). El operador ENTSO-E publica su pronóstico la mañana de D-1 antes del mercado diario (datos hasta **D-1 07:00 UTC**, anticipación de **17 a 40 h**).
  * A 1 hora del origen, `SARIMAX` tiene un MAE de ~333 MW frente a ~1,719 MW de ENTSO-E; pero a partir de la hora 17 de anticipación esa ventaja autorregresiva desaparece.

| Zona (Folds 2019, Anticipación 17–40 h) | `ENTSOE` (Oficial) MAE (MW) | `LGBM_global_justo` ($\text{lag} \ge 48\text{ h}$) MAE (MW) | `SARIMAX_justo` ($\text{gap}=16\text{ h}$) MAE (MW) | `SNaive168` MAE (MW) | Mejora de `LGBM_global_justo` vs. `ENTSOE` |
|---|---:|---:|---:|---:|---:|
| **DE (Total Nacional)** | 1,989.25 | **1,230.86** | 1,468.53 | 2,558.15 | **−758.4 MW (−38.1 %)** |
| **50hertz** | 1,066.86 | **514.12** | 821.95 | 757.59 | **−552.7 MW (−51.8 %)** |
| **tennet** | 1,164.13 | **516.47** | 1,951.46 | 833.07 | **−647.7 MW (−55.6 %)** |
| **transnetbw** | 316.47 | **230.95** | 295.34 | 457.18 | **−85.5 MW (−27.0 %)** |
| **amprion** | 513.08 | 522.05 | **498.52** | 1,075.48 | +9.0 MW (+1.7 %, empate técnico; gana `SARIMAX_justo` −2.8 %) |

* **Veredicto del Caso 6.7:** En estricta igualdad de información (`results_justo.csv`), **`LGBM_global_justo` supera al operador en 4 de las 5 zonas** (reduciendo el error entre 27 % y 56 %) y empata en Amprion. En cambio, `SARIMAX_justo` pierde gran parte de su ventaja y en TenneT colapsa (**1,951.5 MW**, un 67.6 % peor que ENTSO-E). **Recomendación:** Complementar el pronóstico de ENTSO-E (usándolo como predictor ex-ante dentro de `LGBM_global`, excepto en TenneT) en lugar de mantener el pronóstico oficial crudo.

---

## Diapositiva 10 · Traducción a Impacto de Negocio (Escenario Económico con Supuestos Explícitos)

### Escenario ilustrativo de volumen de desbalance y riesgo de cola (2019, $8,760\text{ h}$)

> **Declaración obligatoria de supuestos (No es ahorro contable probado):**
> 1. **Conversión física horaria:** En resolución horaria, un error absoluto $|e_t|\text{ MW}$ sostenido durante $1\text{ h}$ equivale a un volumen de desbalance de **$|e_t|\text{ MWh}$**.
> 2. **Supuesto de costo asimétrico de desbalance (Escenario Hipotético Ilustrativo basado en magnitudes típicas de energía de balance reBAP en Alemania):**
>    * **Costo por MWh de déficit** ($Y_t > \hat{Y}_t$, activación de reserva positiva): **$c_{\text{déficit}} = 65\text{ €/MWh}$**.
>    * **Costo por MWh de exceso** ($Y_t < \hat{Y}_t$, redespacho/capacidad ociosa): **$c_{\text{exceso}} = 35\text{ €/MWh}$**.
>    * *(Con errores simétricos esto equivale a una tasa media ponderada de **$50\text{ €/MWh}$**; si el modelo subestima como ENTSO-E, la tasa efectiva por MWh es mayor).*
> 3. **Prohibición de doble conteo:** El escenario se calcula o bien sobre el **Total Nacional (`DE`)** o bien como la **suma de las 4 zonas TSO por separado**, **nunca sumando `DE` + las 4 zonas**.

| Indicador Operativo y de Escenario (Año 2019, $8,760\text{ h}$) | `ENTSOE` (Pronóstico Oficial) | `LGBM_global_justo` (Misma info D-1 08:00) | `LGBM_global` (Emisión D 00:00) | `SARIMAX` (Emisión D 00:00) |
|---|---:|---:|---:|---:|
| **1. MAE en `DE` (% de demanda media 55,859 MW)** | 1,989.2 MW (**3.56 %**) | 1,230.9 MW (**2.20 %**) | **1,036.9 MW (1.86 %)** | 1,117.1 MW (**2.00 %**) |
| **2. Volumen anual de error en `DE` ($\sum |e_t|\text{ MWh}$)** | 17.43 millones MWh | 10.78 millones MWh | **9.08 millones MWh** | 9.79 millones MWh |
| **3. Volumen anual sumando las 4 zonas TSO (sin `DE`)** | 26.81 millones MWh | 15.62 millones MWh | **13.87 millones MWh** | 19.09 millones MWh |
| **4. Horas/año con déficit severo ($Y_t > P_{97.5}$ en `DE`, nom. 219 h)** | 363 h/año (TenneT: **954 h**) | 310 h/año (TenneT: 430 h) | 324 h/año (TenneT: 334 h) | **241 h/año** (Amprion: **83 h**) |
| **5. Ancho medio de reserva 95 % en `DE` vs `SNaive168` (18,028 MW)** | 8,283 MW (−54 %) | 5,719 MW (−68 %) | **4,950 MW (−73 %)** | 5,862 MW (−67 %) |
| **6. Costo anual hipotético de escenario en `DE` ($65\text{ € déficit} / 35\text{ € exceso}$)** | **~1,047 M€/año** (sesgo déficit) | **~537 M€/año** (−510 M€ vs ENTSO-E) | **~454 M€/año** (no comparable con ENTSO-E\*) | **~505 M€/año** (no comparable con ENTSO-E\*) |

*(\*) `LGBM_global`, `LGBM_quantile` y `SARIMAX` se emiten el día D a las 00:00 UTC, con entre 14 y 16 horas más de información que ENTSO-E al publicar: su costo **no es comparable** con el del operador. La única comparación válida contra ENTSO-E es la del escenario justo (`LGBM_global_justo`, −510 M€).*

*(Aclaración: Las cifras en M€ representan el valor económico bruto del volumen horario de error bajo las tarifas hipotéticas declaradas; en la operación real el ahorro neto depende de la posición neta del sistema, contratos intradiarios y curva marginal de reserva).*

---

## Diapositiva 11 · Elección del Mejor Modelo según Cada Caso (`best_by_case`)

### No existe un ganador universal: la recomendación depende de la zona, el régimen y la decisión

| Caso de Decisión | Segmento Evaluado | Mejor por Precisión Puntual (MAE) | Mejor por Calibración (Cobertura 95 % $\approx 0.95$) | Argumento Técnico y Operativo |
|---|---|---|---|---|
| **6.1 Por Zona** (19 folds) | `DE`, `tennet`, `transnetbw` | **`LGBM_global`** (1,059.7 / 470.8 / 183.5 MW) | `SNaive168` (0.952–0.953) / Op.: **`SARIMAX`** (0.952 en TransnetBW) | El modelo global aprovecha las 5 series; en 2019 puro `LSTM` gana por 3.8 MW en TenneT (440.1 vs 443.9 MW). |
| **6.1 Por Zona** | `50hertz` | **`LGBM_quantile` ≈ `LGBM_global`** (431.4 / 432.9 MW; 457.0 / 459.3 en 2019) | `SNaive24` (0.948) / Op.: **`SARIMAX`** (**0.953** en 2019) | Empate práctico (menos del 1 % de diferencia); `LGBM_global` es unas 46 veces más barato de entrenar. |
| **6.1 Por Zona** | `amprion` | **`SARIMAX`** (**459.4 MW**; 424.9 en 2019) | **`SARIMAX`** (**0.954** en 19 folds; 0.962 en 2019) | El pronóstico de ENTSO-E en Amprion es muy limpio; combinarlo con estructura ARMA(1,1)(1,0)24 es imbatible. |
| **6.2 Tipo de Hora** | **Punta** (08–19h Berlín) y **Valle** | **`LGBM_global`** (Punta: **582.6 MW**, Valle: **473.7 MW**) | Punta: `SNaive24` (0.943) · Valle: `ARIMA` (0.949) · Op.: **`SARIMAX`** | Los árboles capturan la interacción no lineal entre hora local, día laboral y pronóstico del operador. |
| **6.3 Tipo de Día** | **Feriados** y **Fines de semana** | **`LGBM_quantile` ≈ `LGBM_global`** (Feriado: 644.2 / 650.0 MW; Fin de sem.: 470.1 / 470.6 MW) | Feriado: `ENTSOE` (0.922) · Fin de sem.: **`LGBM_global`** (**0.949**) | En días atípicos (feriados caen 24 %–32 %) ambos LightGBM empatan (menos del 1 % de diferencia) y superan con claridad a `SARIMAX` (796 MW en feriados). En **laborables** gana **`LGBM_global`** (547.7 MW) y en cobertura **`SARIMAX`** (0.944). |
| **6.4 Cambio de Régimen** | **2019 Normal** vs **COVID 2020** | 2019: **`LGBM_global`** (523.9 MW) · COVID 2020 (media 5 series): **`LGBM_quantile` ≈ `LGBM_global`** (535.0 / 535.4 MW); en `DE` 2020: **`SARIMAX`** (**1,011.8 MW**) | 2019: `SNaive24` (0.950) / `SARIMAX` (0.956 en `DE`) · COVID 2020: **`LSTM`** (**0.938** media; 0.952 en Amprion) | En las 4 zonas TSO ambos LightGBM empatan durante el COVID (diferencias de 0.0 a 0.5 MW); pero en la serie nacional `DE` gana `SARIMAX` porque actualiza el estado hora a hora. |
| **6.5 Tipo de Decisión** | **Despacho Base ($P_{50}$)** vs **Reserva ($[P_{2.5}, P_{97.5}]$)** | Despacho puntual: **`LGBM_global` / `LGBM_quantile`** (CRPS 92.3–94.3 MW en TSOs, 247.2 MW en `DE`) | Dimensionamiento de reserva 95 %: **`SARIMAX`** (0.953–0.962 en 4 series, ancho 5,862 MW en `DE`) | Para energía base interesa minimizar MAE/CRPS (`LGBM`); para reserva de seguridad interesa cumplir el 95 % nominal sin bandas gigantes (`SARIMAX`). |
| **6.6 Recursos** | **Bajo costo** ($\le \text{mediana}$) vs **Sin restricción** | Bajo costo (GPU): **`LSTM`** (613.4 MW, 40 s GPU) · Bajo costo (CPU): **`LGBM_local`** (150 s CPU) | Sin restricción: **`LGBM_global`** (528.2 MW, 200 s CPU) y en cobertura **`SARIMAX`** (0.951, 881 s CPU) |En CPU, `LGBM_global` ofrece el óptimo Pareto precisión/tiempo (3.3 min para 19 folds × 5 zonas). |

---

## Diapositiva 12 · Límites, Plan de Monitoreo MLOps y Recomendación Final

### Hoja de ruta para adopción operativa en los TSOs

1. **Arquitectura Híbrida Recomendada frente a ENTSO-E:**
   * **Reemplazar el uso directo del pronóstico crudo de ENTSO-E** e integrarlo como covariable ex-ante dentro de **`LGBM_global`** para el despacho puntual ($P_{50}$; es el modelo evaluado en el escenario justo), **excepto en TenneT**, donde debe usarse **`LGBM_global_sin_tso`** (o `LSTM`) hasta que el operador corrija su subestimación sistemática.
   * **En Amprion y para dimensionar la banda de reserva al 95 %** (o como modelo de respaldo ante shocks bruscos de nivel como COVID-19 en `DE`), operar en paralelo **`SARIMAX`**.
2. **Plan de Monitoreo y Gobernanza MLOps (`reports/model_card.md`):**
   * *Reglas operativas asumidas:* Recalibrar intervalos cuando la **cobertura 80 % móvil de 28 días salga de $[0.75, 0.85]$**; investigar y re-escalar `zone_scale_` cuando el **MAE móvil empeore $> 25\text{ \%}$** o las **violaciones superiores al 95 % en horas punta superen el $6.0\text{ \%}$** (hoy ya están en 4.4–5.7 %, por encima del 2.5 % nominal: conviene calibrar por franja horaria antes de producción).
3. **Límites declarados y próximos pasos:**
   * Incorporar **feriados regionales ponderados por población** de cada TSO (para reducir el MAE de 644 MW en feriados).
   * Aplicar **Conformalized Quantile Regression (CQR)** sobre las salidas de `LGBM_quantile` usando una ventana de residuos de 90–365 días para elevar su cobertura 95 % de ~0.91 a ~0.95 conservando su nitidez adaptativa.
   * Implementar **reconciliación jerárquica** (MinT / Bottom-Up) para que los pronósticos de las 4 zonas TSO sumen exactamente el pronóstico nacional `DE`.

