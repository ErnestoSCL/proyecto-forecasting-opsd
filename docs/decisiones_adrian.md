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
