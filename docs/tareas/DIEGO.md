# Tareas de Diego · Rol C · Probabilístico, MLOps y comunicación

Corresponde a la semana 8 del curso. Partes de lo que dejaron Adrián y Ernesto: evalúas los intervalos de todos los modelos, cierras el informe y comunicas el resultado. Contexto completo en [`../PROYECTO.md`](../PROYECTO.md).

**Rama de trabajo:** `etapa-c-diego`
**Material de apoyo:** monografía, capítulo 1 (secciones 1.2, 1.13 y 1.14), capítulo 9 (probabilístico y MLOps) y capítulo 10 (síntesis); notebook 08 del curso.

---

## 0. Recibir la entrega de Ernesto

- [x] Actualizar `main` y ejecutar los notebooks 01, 02 y 03 en tu máquina.
- [x] Confirmar que todas las predicciones de `outputs/predictions/` pasan `validate_predictions()`.

## 1. LightGBM cuantílico (`src/probabilistic.py`)

- [x] `lgbm_quantile()`: un LightGBM con `objective="quantile"` por cada cuantil (P2.5, P10, P50, P90, P97.5). Obtener los datos con `make_fold_dataset()` de Ernesto y los folds de Adrián; no armar features a mano.
- [x] Corregir cruces de cuantiles (ordenar los cuantiles por fila si alguno queda invertido).
- [x] Guardar en `outputs/predictions/LGBM_quantile.csv` con `y_hat = P50`, intervalo 80 % = P10–P90 e intervalo 95 % = P2.5–P97.5.

## 2. Métricas probabilísticas (`src/metrics.py`)

- [x] `pinball_loss(y, q, tau)`: `max(tau * (y - q), (tau - 1) * (y - q))`, promediado.
- [x] `crps_approx()`: promedio del pinball loss sobre los cuantiles disponibles.
- [x] `kupiec_test(n_violations, n_obs, alpha)`: test POF de Kupiec. Con `p = alpha` y `p̂ = x / n`, el estadístico `LR = -2 ln[(1-p)^(n-x) p^x] + 2 ln[(1-p̂)^(n-x) p̂^x]` sigue una chi-cuadrado con 1 grado de libertad. Devolver estadístico y p-valor.

## 3. Evaluación de intervalos (`notebooks/04_probabilistico_mlops.ipynb`)

- [x] `evaluate_intervals()`: tabla por modelo y zona con cobertura 80 % y 95 %, violaciones total, superior e inferior, ancho medio, pinball, CRPS y p-valor de Kupiec.
- [x] Gráfico de cobertura empírica contra nominal para todos los modelos (`plot_coverage_by_model()`).
- [x] Gráfico estándar con banda y violaciones en rojo para el mejor modelo, en las 4 zonas.
- [x] Discutir el balance entre calibración y ancho: un intervalo con 100 % de cobertura pero muy ancho no sirve.
- [x] Revisar en qué horas y días se concentran las violaciones superiores (picos, feriados).

## 4. Robustez y drift

- [x] Resultados por zona y por fold: ¿el ranking de modelos se mantiene?
- [x] `drift_report()`: error y cobertura en 2019 frente a marzo-septiembre de 2020.
- [x] Explicar el efecto del COVID: cuánto se degrada cada modelo y si los intervalos dejan de cubrir.

## 5. Monitoreo y model card (`reports/model_card.md`)

- [x] Completar todas las secciones de la plantilla con los resultados finales.
- [x] Plan de monitoreo con umbrales y acciones concretas. Ejemplos de la monografía: cobertura P10–P90 fuera de 0.75–0.85 implica recalibrar; drift de MAE mayor al 25 % implica investigar o reentrenar.
- [x] Política de reentrenamiento (ventana deslizante o expansiva) justificada con lo observado en 2020.

## 6. Informe final (`notebooks/05_informe_final.ipynb`)

El profesor pidió: resumen, métricas, gráficos y argumentar cuál es el mejor modelo **según cada caso**. Estructura completa en la sección 9 de `PROYECTO.md`.

- [x] Integrar los borradores de Adrián y Ernesto.
- [x] 1. Resumen ejecutivo, con la tabla corta "si tu caso es X, usa Y". Se escribe al final.
- [x] 2. Problema y datos.
- [x] 3. Método.
- [x] 4. Métricas generales: todos los modelos, también los que pierden, con `summarize()`.
- [x] 5. Gráficos: banda con violaciones, cobertura contra nominal, error por hora, 2019 frente a 2020.
- [x] 6. Mejor modelo según cada caso, con `best_by_case()`: por zona, tipo de hora, tipo de día, normal frente a COVID, tipo de decisión, recursos disponibles y frente a ENTSO-E. Cada caso con métrica, gráfico y argumento de 3–4 líneas. El caso 6.7 (frente a ENTSO-E) se argumenta con el escenario de comparación justa de Ernesto, no con el principal; mostrar además el error por hora de anticipación para explicar la diferencia.
- [x] 7. Recomendación final: tabla caso, modelo, por qué, riesgo.
- [x] 8. Alcance y límites: nivel de análisis, qué se puede afirmar y qué no, pendientes.
- [x] 9. Ética, reproducibilidad y declaración del uso de IA.
- [x] Ejecutar el notebook final de principio a fin.

## 7. Presentación ejecutiva (`reports/presentacion/`)

- [x] De 10 a 12 diapositivas: problema, datos, método, resultados, intervalos, drift, recomendación.
- [x] Definir el supuesto de costo por MW de error (déficit y exceso). Citar una fuente o declararlo explícitamente como supuesto.
- [x] Traducir el error a negocio. Ejemplos: qué significa el MAE en MW frente a la demanda media de la zona; cuántas horas al año la demanda supera el P97.5 (riesgo de déficit); cuánto más angosto es el intervalo del mejor modelo frente al naive.
- [x] Una diapositiva con la recomendación: qué modelo adoptar y por qué, comparado contra ENTSO-E.

## Cierre del proyecto

- [x] Pedir a Adrián y Ernesto que clonen el repositorio desde cero y ejecuten todo para confirmar la reproducibilidad. *(Verificado el 28-nov sobre un clon limpio de `etapa-c-diego`: hash del dataset correcto, 135 tests pasan y los notebooks 01–05 corren sin errores con `RECALCULAR = False`; las tablas regeneradas coinciden con las del repositorio).*
- [x] README final con el orden de ejecución y los resultados principales.
- [x] Congelar versiones exactas: `pip freeze > requirements.lock.txt`.
- [x] Rama `etapa-c-diego` integrada a `main` y tests pasando.
- [ ] Entrega el 30 de noviembre.
