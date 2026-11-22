# Borrador para el informe final · Etapa B (Ernesto)

Material para que Diego integre en `notebooks/05_informe_final.ipynb`. Cifras: MAE en MW sobre los 12 folds de 2019, salvo donde se indica. Fuentes: `outputs/results_mldl_main.csv`, `results_mldl_drift.csv`, `results_justo.csv`, `best_by_case_all.csv`.

---

## Sección 3 · Método (parte de ML y DL)

**Pipeline de features sin fugas.** Todos los modelos de machine learning reciben sus datos de una única función, `make_fold_dataset`. Primero imputa de forma causal con la mediana del train del fold. Luego construye features que solo miran hacia atrás: rezagos de 24, 48 y 168 horas, ventanas de 24 y 168 horas que terminan un día antes de la hora a pronosticar, calendario en hora local de Berlín (con una marca de feriado para los feriados nacionales) y el pronóstico publicado por el operador con su error de hace un día. Por último, divide cada serie por su demanda media del train, que se aprende de nuevo en cada fold. Seis pruebas automáticas verifican que ninguna feature use información posterior a la emisión.

**Modelos.**

* **LightGBM local:** un modelo por zona.
* **LightGBM global:** un modelo para las cinco series, con la zona como variable.
* **LSTM y N-BEATS:** modelos globales que leen la última semana de demanda y las variables conocidas del día a pronosticar.

Todos usan pérdida L1 y eligen cuándo detenerse con los últimos 28 días del train; ningún parámetro ni hiperparámetro se elige con el test. La única excepción, declarada: el modelo que se usa en la ablación y en el escenario justo (LightGBM global) se eligió por su error en 2019 entre las dos variantes de LightGBM.

**Intervalos.** Para estos modelos el intervalo es conformal: se toman los errores del modelo en esos 28 días de validación y sus percentiles 2.5/10/90/97.5 se suman al pronóstico.

**Escenario de comparación justa.** Para comparar con el operador se repite la evaluación emitiendo el pronóstico el día anterior a las 08:00 UTC, con datos hasta las 07:00. Es la misma información que tenía ENTSO-E al publicar.

---

## Notas para la sección 6 · Mejor modelo según cada caso

| Caso | Hallazgo de la etapa B |
|---|---|
| 6.1 Por zona | LightGBM global gana en DE (1,037), 50Hertz (459) y TransnetBW (187); en TenneT la LSTM gana por poco (440 frente a 444). En Amprion gana el SARIMAX (425 frente a 493). |
| 6.2 Por tipo de hora | LightGBM global es el mejor en horas punta (583) y valle (474) agregando zonas (`best_by_case_all.csv`). |
| 6.3 Por tipo de día | LightGBM global gana en laborables, fines de semana y feriados; los feriados siguen siendo el caso con más error (650). |
| 6.4 Normal frente a COVID | En 2020 LightGBM global sigue primero en 4 de 5 zonas; en DE gana el SARIMAX (1,012 frente a 1,099). |
| 6.5 Por tipo de decisión | Para el valor puntual, LightGBM global. Para el intervalo, el SARIMAX está mejor calibrado (cobertura 0.95–0.96 al 95 %, salvo TenneT con 0.89); los intervalos de ML y DL cubren 0.90–0.93. |
| 6.6 Por recursos | Tiempo total de entrenamiento (19 folds, 5 zonas): LSTM 40 s y N-BEATS 62 s en GPU, LightGBM local 150 s y global 200 s en CPU, SARIMAX 881 s. Con GPU, el deep learning es lo más barato de entrenar, pero no lo más preciso; sin GPU su costo sube mucho. LightGBM global da la mejor relación precisión/costo en CPU. Los tiempos no son estrictamente comparables entre GPU y CPU. |
| 6.7 Frente al operador | En el escenario justo, LightGBM global le gana a ENTSO-E en 4 de 5 zonas (DE 1,231 frente a 1,989) y empata en Amprion (522 frente a 513). El SARIMAX pierde la ventaja (DE 1,469; TenneT 1,951, peor que el operador): su resultado principal dependía de conocer la última hora. |

**Ablación (para 6.7 y 6.1).** Sin el pronóstico del operador, LightGBM global empeora en DE (+10 %) y Amprion (+12 %), casi no cambia en 50Hertz y TransnetBW, y mejora en TenneT (444 → 414): el pronóstico del operador en TenneT está sesgado.

---

## Para la sección 8 · Alcance y límites (parte de ML y DL)

Lo que los resultados de la etapa B permiten afirmar y lo que no:

* **Intervalos algo angostos.** Los intervalos conformales de LightGBM, LSTM y N-BEATS cubren entre 0.90 y 0.93 con un nominal de 95 % (0.72–0.77 al 80 %). Se calibraron con los 28 días de validación interna. No se ajustó ese bloque mirando la cobertura del test, porque eso habría sido elegir con el test. En cambio, los intervalos del SARIMAX cubren 0.95–0.96, salvo en TenneT (0.89).
* **El deep learning no se reentrena con todo el train.** LSTM y N-BEATS usan el modelo ajustado antes de la validación interna, por costo. Esto puede desfavorecerlos un poco frente a LightGBM, que sí se reajusta.
* **Residuos de calibración de LightGBM.** Vienen del modelo ajustado antes del reajuste final, así que calibran una versión algo más débil que la usada en el test.
* **Solo se marcaron como feriado los nacionales.** Todos los días se usan para entrenar y evaluar, pero la variable `is_holiday` vale 1 solo en los 9 feriados nacionales. Los feriados regionales (por ejemplo, Corpus Christi o Todos los Santos) se tratan como días normales, porque los límites de las zonas de transmisión no coinciden con los de los estados y no hay un valor único por zona. Los feriados siguen siendo el caso con más error (MAE 650 MW agregando zonas). Una mejora posible es una variable con la fracción de la población de cada zona que tiene feriado ese día.
* **Una elección miró el test.** El modelo usado en la ablación y en el escenario justo (LightGBM global) se eligió entre las dos variantes de LightGBM por su error en 2019. Los parámetros e hiperparámetros, en cambio, se eligieron solo con la validación interna.
* **Hiperparámetros sin búsqueda.** LightGBM usa una receta fija con *early stopping*; una búsqueda más amplia podría mejorar algo los resultados.
* **Tiempos no estrictamente comparables.** LSTM y N-BEATS se entrenaron en GPU y LightGBM en CPU con 4 folds en paralelo. Los tiempos sirven como orden de magnitud, no como comparación exacta.
* **Escenario justo aproximado.** Supone que el operador publica antes de las 08:00 UTC del día anterior. Además, el pronóstico de ENTSO-E se define sobre el día local de Alemania y aquí se evalúa sobre el día UTC (1 a 2 horas de diferencia en los bordes del día).
* **Validez.** Los resultados valen para OPSD Alemania entre 2019 y septiembre de 2020 y para este protocolo. Son asociativos, no causales: la importancia de features no indica qué causa la demanda.
