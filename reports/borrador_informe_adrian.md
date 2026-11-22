# Borrador para el informe final · Aportes de Adrián (etapa A)

Texto pensado para que Diego lo integre en `notebooks/05_informe_final.ipynb`. Cada bloque indica a qué sección va. Las cifras salen de los notebooks 01 y 02 y de los archivos de `outputs/`; las decisiones citadas (D1 a D8) están explicadas en `docs/decisiones_adrian.md`.

---

## Para la sección 2 · Problema y datos (parte de datos)

### 2.x Fuente y contrato de datos

Trabajamos con la serie horaria de Alemania de **Open Power System Data** (*Time series*, versión 2020-10-06), que a su vez proviene de la plataforma de transparencia de ENTSO-E. Del archivo original (130 MB, todos los países) extrajimos el timestamp y las columnas de Alemania: `data/germany_energy.csv`, con 50,401 filas y 43 columnas, desde el 31 de diciembre de 2014 a las 23:00 hasta el 30 de septiembre de 2020 a las 23:00 (UTC).

Para que cualquiera pueda comprobar que usa exactamente el mismo archivo, fijamos su huella SHA-256 (`b0aa4635…665ec`) en `data/germany_energy.csv.receipt.json`, y `tests/test_contract.py` la verifica cada vez que se corren las pruebas.

Antes de modelar revisamos el archivo como un contrato (`src/data.py`, `data_contract()`):

- **Rejilla horaria completa.** 50,401 horas esperadas y 50,401 presentes, sin duplicados ni saltos. Trabajamos siempre en UTC: la columna en hora alemana repite una hora en octubre y pierde otra en marzo por el cambio de horario, así que solo la usamos para derivar el calendario local.
- **La demanda real está limpia.** Cada serie objetivo tiene un único nulo, en la primera fila, por lo que el panel empieza el 1 de enero de 2015 a las 00:00 UTC.
- **El hueco real está en el pronóstico del operador.** En TransnetBW y en el total nacional faltan 24 horas seguidas: el 24 de septiembre de 2018 completo, en hora alemana. Lo imputamos de forma causal con el valor de la misma hora de la semana anterior (decisión D1). Esa opción da un error de 2,542 MW en el total nacional contra 14,712 MW del forward-fill de 24 h, que convierte el día en una línea plana. Las dos solo usan el pasado.

### 2.x Las cinco series

Pronosticamos la demanda de las cuatro zonas de transmisión y del total nacional. Las cuatro zonas suman el total (la mediana del cociente es 1.000), así que el panel es coherente.

| Zona | Operador (TSO) | Demanda media 2015–2019 (MW) | Rasgo que la distingue |
|---|---|---|---|
| Alemania (DE) | Total nacional | 55,859 | La suma de las cuatro |
| Amprion | Oeste | 21,116 | La más grande; el pronóstico del operador es muy bueno |
| TenneT | Centro-norte | 17,352 | El operador la subestima de forma sistemática |
| 50Hertz | Este | 10,371 | Patrones más débiles y nivel que subió 20.6 % entre 2015 y 2018 |
| TransnetBW | Sudoeste | 7,021 | La más industrial: la mayor caída en fines de semana, feriados y en el confinamiento |

### 2.x Variables disponibles de antemano

No toda columna con datos se puede usar. La pregunta que filtra cada variable es si se **conoce en el momento de emitir el pronóstico**: el día D a las 00:00 UTC en el escenario principal, o el día anterior a las 08:00 UTC en el escenario de comparación justa frente al operador. Si no se conoce y la usamos igual, el modelo aprende con información del futuro (un escenario *oracle*) y su error en el backtest no se repite en la operación real.

| Variable | ¿Se conoce al pronosticar? | Uso | Evidencia en el CSV |
|---|---|---|---|
| Calendario (hora, día, mes) | Sí | Predictor | Se deriva de la fecha |
| Feriados alemanes | Sí | Predictor | Calendario oficial (librería `holidays`) |
| Rezagos de la demanda (24 h o más) | Sí | Predictor | Ya observados al emitir |
| Pronóstico del operador (`*_load_forecast_*`) | Sí, se publica el día anterior | Exógena y referencia | 5 columnas, 100 % de cobertura |
| Demanda real contemporánea | No | Es el objetivo | 5 columnas |
| Generación solar y eólica observada | No (*oracle*) | Excluida | 16 columnas con casi 100 % de cobertura, pero se conocen después del hecho |
| Capacidad instalada y perfiles | Solo hasta 2019 | Excluida | Terminan el 2019-12-30; no cubren el drift de 2020 |
| Precio day-ahead y columnas `DE_LU_*` | Solo desde octubre de 2018 | Excluidas | Entre 33 % y 35 % de cobertura |

El caso de la generación solar y eólica resume la idea: tiene casi todos los datos, mejoraría las métricas y aun así no se puede usar, porque el operador no la conoce cuando tiene que decidir.

### 2.x Qué muestran los datos

El análisis exploratorio (notebook 01) dejó cinco hallazgos que orientan todo el modelado:

1. **Dos ciclos fuertes, y el semanal pesa más que el diario.** La hora pico (11:00) consume 1.47 veces lo que la hora valle (3:00), y un día laborable 1.28 veces lo que un domingo. En la descomposición MSTL, la fuerza de ambos ciclos va de 0.82 a 0.93, y la autocorrelación del nivel a 168 h (0.84–0.92) supera a la de 24 h (0.69–0.77): la demanda de hoy se parece más a la del mismo día de la semana pasada que a la de ayer.
2. **Una diferencia estacional basta para la estacionariedad.** Los tests ADF y KPSS, leídos juntos sobre el train 2015–2018, rechazan la estacionariedad del nivel en cuatro de las cinco zonas y la aceptan en las cinco después de una diferencia diaria o semanal.
3. **Los feriados son la mayor fuente de error predecible.** Un feriado en día laborable baja la demanda 24.4 % en el total nacional (hasta 32 % en TransnetBW), más que un domingo. Copiar la semana anterior falla dos veces: el propio feriado y una semana después, con errores unas 6.6 veces mayores que en un día normal.
4. **El COVID-19 produjo un cambio de nivel abrupto y desigual.** Entre el 23 de marzo y el 10 de mayo de 2020 la demanda nacional cayó 9.0 % frente a 2019. Las zonas industriales cayeron cerca del doble que 50Hertz (−5.3 %), y el operador sobreestimó la demanda entre 1.3 y 1.9 GW de marzo a mayo.
5. **Hay un piso de error razonable.** El residuo de la descomposición es alrededor del 3.5 % de la demanda. Un error de backtest muy por debajo de ese nivel nos haría sospechar de una fuga de información.

> **Nota.** La caída de 9.0 % mide el peor momento (el confinamiento); en el acumulado de enero a septiembre la caída es de 4.9 %. Conviene reportar ambas: la primera es el impacto máximo y la segunda el efecto promedio.

---

## Para la sección 3 · Método (parte estadística)

### 3.x Validación walk-forward con embargo

Evaluamos todos los modelos con el mismo esquema, definido una sola vez en `src/validation.py` y congelado en `outputs/folds.csv`:

```
TRAIN: todo el pasado desde 2015   |   EMBARGO: 24 h   |   TEST: un mes completo
```

- **19 folds mensuales.** Doce de 2019 forman la comparación principal (`main`); siete, de marzo a septiembre de 2020, miden el comportamiento durante el COVID-19 (`drift`) y se reportan aparte para no mezclar regímenes.
- **Train expansivo.** Cada fold aprende con toda la historia anterior: pasa de 35,040 horas (fold de enero de 2019) a 49,656 (septiembre de 2020).
- **Embargo de 24 h.** Entre el último dato de entrenamiento y el primero de prueba queda un día vacío, para que nada del final del train se cuele en el test.
- **El test se mira una sola vez.** Todas las decisiones de modelado (órdenes, ventanas, especificaciones) se tomaron con una **validación interna**: los últimos 28 días del train de cada fold. El test solo sirvió para medir.

Como los folds quedan en un archivo, Ernesto y Diego evalúan sus modelos exactamente en las mismas horas. Un test (`test_frozen_folds_file_matches_definition`) avisa si alguien los cambia sin acordarlo con el grupo.

### 3.x Protocolo day-ahead

El problema real no es pronosticar un mes de golpe, sino lo que hace un operador cada día: **a las 00:00 UTC emitir las 24 horas siguientes** con lo que sabe hasta ese momento. Por eso cada mes de test se recorre día por día (31 emisiones en enero). Para todos los modelos fijamos la misma regla (decisión D2):

- Los **parámetros** se estiman **una vez por fold**, solo con el train.
- En cada emisión diaria el modelo **actualiza su estado** con la demanda ya observada (hasta la hora anterior), sin reestimar nada.

Así trabaja un operador, que no recalibra su modelo cada noche pero sí conoce el consumo de ayer, y evita reajustar 31 veces por mes. En los modelos de espacio de estados (ETS, ARIMA, SARIMA y SARIMAX) lo implementamos filtrando la serie una sola vez con los parámetros fijos y pronosticando desde el estado de cada origen. Dos tests comprueban que el resultado es idéntico al de statsmodels re-filtrando hasta cada día.

### 3.x Métricas

| Métrica | Qué mide | Lectura |
|---|---|---|
| MAE (MW) | Error promedio, en las unidades del operador | Menor es mejor |
| MASE | MAE dividido por el error del Seasonal Naive 168 dentro del train de cada fold | Menor que 1: mejor que copiar la semana pasada. Pone las cinco zonas en la misma escala |
| Cobertura 80 % y 95 % | Proporción de horas en que la demanda real cae dentro de la banda | Debe acercarse a 0.80 y 0.95 |
| Violaciones superior e inferior | Horas en que la demanda queda por encima o por debajo de la banda | Al 95 %, cerca de 2.5 % de cada lado. La superior es la peligrosa (riesgo de déficit) |
| Ancho medio de la banda (MW) | Cuánto rango entrega el modelo | A igual cobertura, más angosto es más útil |

Todas se calculan con `src/metrics.py` (`summarize()`), la misma función que usan Ernesto y Diego para que las tablas sean comparables.

### 3.x Modelos estadísticos y sus intervalos

Avanzamos de lo más simple a lo más complejo. Cada modelo tenía que justificar su costo frente a los anteriores.

| Modelo | Qué hace | Cómo elegimos su forma | Intervalo |
|---|---|---|---|
| **ENTSO-E** | Pronóstico oficial del operador, publicado el día anterior; es la referencia profesional | — | Cuantiles empíricos de su error en el train (D4: toda la historia) |
| **Seasonal Naive 24** | Copia la demanda de ayer a la misma hora | — | Cuantiles empíricos de sus errores en el train |
| **Seasonal Naive 168** | Copia la demanda de la semana pasada, mismo día y hora | — | Cuantiles empíricos de sus errores en el train |
| **ETS(A,N,A), *m* = 24** | Suavizado con nivel y patrón diario que se actualizan con cada hora | Ventana de 365 días, por validación interna (D5) | Nativo (normal) |
| **ARIMA** | Autorregresivo con rezagos 1, 2, 3 y 23 a 26 ("la hora anterior" y "el mismo momento de ayer") | Candidatos desde la PACF, AIC en el train y MAE en validación (D6) | Nativo (normal) |
| **SARIMA (1,0,1)(1,0,0)<sub>24</sub>** | Agrega un bloque estacional diario | El orden del curso ganó en validación a tres variantes más ricas (D7) | Nativo (normal) |
| **SARIMAX** | El SARIMA anterior con el pronóstico del operador como exógena | Ganó en validación a una regresión con errores AR(2) y al ARIMA con la exógena (D8) | Nativo (normal) |

**Intervalos empíricos.** Para los modelos sin varianza propia (el operador y los naive), la banda se arma con los cuantiles de los errores que el modelo cometió en el train. No supone normalidad y permite bandas asimétricas. Para elegir qué errores usar comparamos, en validación interna, toda la historia contra ventanas de 28 a 365 días: toda la historia fue la que más se acercó a la cobertura prometida (D4). Ernesto reutiliza este mismo método (`src/intervals.py`) como intervalo conformal para sus modelos.

**Dos lecciones de la selección de modelos.**

- **El AIC no basta.** En el SARIMA, el AIC prefería la variante más compleja; la validación eligió el orden del curso, que tiene el mismo error y es doce veces más rápido. Elegir solo por AIC nos habría costado más de una hora de cómputo sin mejorar nada.
- **La estacionalidad semanal no cabe en un SARIMA.** El EDA sugería un término estacional de periodo 168, pero un solo ajuste con el rezago 168 superó los 8 minutos (el modelo arrastra 168 estados internos), y harían falta 95 ajustes. La semana entra al modelo a través de la exógena: el pronóstico del operador ya incorpora el día de la semana y los feriados.

### 3.x Detalles de implementación que afectan la reproducibilidad

- **Exógena del SARIMAX.** El pronóstico del operador se imputa con D1 y se centra con su media del train, igual que la demanda. Es información disponible de antemano, no un escenario *oracle*.
- **Estabilidad numérica.** En ARIMA, SARIMA y SARIMAX la serie se centra con su media del train y el filtro de Kalman arranca con inicialización aproximadamente difusa. Sin esos dos ajustes, el optimizador no convergía en los modelos con rezagos diarios y algunas bandas salían vacías (`NaN`). Con ellos, el 100 % de los 95 ajustes por modelo convergió.
- **Tiempo de entrenamiento** (95 ajustes por modelo, `outputs/train_times.csv`): el operador y los naive, menos de un segundo en total; ETS 95 s; ARIMA 205 s; SARIMA 370 s; SARIMAX 881 s (unos 15 minutos).
- **Reproducción.** El notebook 02 lee por defecto las predicciones guardadas y corre en alrededor de un minuto; con `RECALCULAR = True` reentrena los siete modelos en unos 30 minutos.

---

## Apéndice para las secciones 4 y 6 · Resultados de la etapa A (referencia)

No es parte de lo asignado a Adrián, pero puede servir a Diego para redactar. Tablas completas en `outputs/results_stats_main.csv`, `results_stats_drift.csv` y `best_by_case_stats.csv`.

| Modelo | MASE 2019 | Cobertura 95 % | Ancho banda 95 % (MW) | MASE COVID 2020 |
|---|---|---|---|---|
| SARIMAX | **0.73** | 0.943 | **3,383** | **0.60** |
| ENTSO-E | 1.07 | 0.940 | 4,359 | 0.83 |
| SNaive168 | 1.11 | 0.948 | 7,584 | 0.93 |
| ARIMA | 1.45 | 0.906 | 7,921 | 1.24 |
| ETS | 1.54 | 0.870 | 6,904 | 1.47 |
| SARIMA | 1.56 | 0.903 | 8,424 | 1.39 |
| SNaive24 | 1.78 | 0.950 | 12,878 | 1.51 |

En una frase: dentro de la etapa A, ningún modelo que solo mira la propia serie le gana a copiar la semana pasada, y el que combina la serie con el pronóstico del operador (SARIMAX) es el mejor en cuatro de las cinco zonas. La excepción es TenneT, donde gana el Seasonal Naive 168 porque el pronóstico del operador viene sesgado.

**Cuidado al compararlo con el operador.** En el escenario principal el SARIMAX reduce el error de ENTSO-E entre 17 % (Amprion) y 44 % (DE y 50Hertz), pero emite a las 00:00 UTC con la demanda hasta las 23:00, unas 14 horas más de información que el operador al publicar. En el escenario de comparación justa (emisión el día anterior a las 08:00 UTC, `outputs/results_justo.csv`) la ventaja se reduce a 26 % en DE, 23 % en 50Hertz, 7 % en TransnetBW y 3 % en Amprion, y en TenneT el SARIMAX queda 68 % peor que el operador. Además, en la etapa B el LightGBM global supera al SARIMAX en cuatro de las cinco zonas (ver `reports/borrador_informe_ernesto.md`).
