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

No toda columna con datos se puede usar. La pregunta que filtra cada variable es si se **conoce en el momento de emitir el pronóstico**, a las 00:00 UTC del día anterior. Si no se conoce y la usamos igual, el modelo aprende con información del futuro (un escenario *oracle*) y su error en el backtest no se repite en la operación real.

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

> **Nota para el grupo.** El análisis corrige tres datos de `PROYECTO.md`: los nulos están en el pronóstico del operador y no en la demanda; la caída de 2020 es de 4.9 % si se comparan los mismos meses (enero a septiembre), no 5.3 %; y las razones pico/valle y laborable/domingo son 1.47 y 1.28 con hora local de Berlín (el documento dice 1.46 y 1.30).
