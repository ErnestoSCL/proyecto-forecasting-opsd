# Model Card — Pronóstico probabilístico de demanda eléctrica (OPSD Germany)

> Responsable: Integrante C (etapa 3). Completar con los resultados finales.

## 1. Detalles del modelo
- Nombre y versión:
- Familia:
- Fecha de entrenamiento:
- Propietario (owner):

## 2. Uso previsto
- Decisión que habilita: programación day-ahead de generación y reserva por zona.
- Usuarios: planificación de operación de red.
- Usos no previstos:

## 3. Datos
- Fuente: Open Power System Data (2020-10-06), ENTSO-E Transparency Platform.
- Periodo de entrenamiento / evaluación:
- Covariables y su disponibilidad ex-ante:

## 4. Supuestos
-

## 5. Métricas
| Zona | MAE (MW) | MASE | Cobertura 80 % | Cobertura 95 % | Violaciones sup. | Violaciones inf. |
|---|---|---|---|---|---|---|

## 6. Limitaciones
-

## 7. Riesgos y consideraciones éticas
-

## 8. Plan de monitoreo
| Señal | Umbral | Acción | Responsable |
|---|---|---|---|
| Drift de MAE | | | |
| Cobertura 80 % | fuera de 0.75–0.85 | recalibrar | |
| Violaciones superiores | | | |
| Antigüedad de datos | | | |

## 9. Política de reentrenamiento
-
