# Guía para defender el proyecto

**Proyecto:** pronóstico del nivel del río Orinoco a 1–14 días en Ciudad Bolívar y Palúa.
Todas las cifras de esta guía salen de los resultados guardados en `outputs/completo/` y `outputs/reciente/` (error medio MAE a 14 días sobre la prueba 2020–feb 2025).

---

## 0. La idea en 30 segundos

1. El Orinoco sube y baja con un ciclo anual muy marcado, y la onda de crecida **viaja aguas abajo**: llega a Ciudad Bolívar unos 18 días después de Ayacucho y 4 días después de Caicara. Eso permite "ver venir" la crecida.
2. Cada modelo recibe, para un día *t*, el nivel de las cuatro estaciones, sus tendencias y la lluvia reciente, y predice **cuánto cambiará el río** en 1 a 14 días: ŷ(t+h) = y(t) + f(x(t)).
3. Se comparan 14 modelos, desde los más simples (que sirven de vara de medir) hasta redes neuronales y un modelo de Google.
4. Resultado: el mejor se equivoca unos **33 cm** a 14 días, frente a **102 cm** (Ciudad Bolívar) y **77 cm** (Palúa) si se asume que el río queda como hoy. Es una mejora de 68 % y 57 %.

---

## 0b. Antecedentes

**El problema.** El Orinoco tiene un ciclo anual muy marcado: aguas bajas (estiaje) de enero a abril y crecida de julio a septiembre. En Ciudad Bolívar existe una **cota de alerta de 16,5 m**; anticipar cuándo el río se acerca a ella permite avisar a la población y a quienes dependen del río (navegación, puertos, zonas inundables). Predecir el nivel con dos semanas de anticipación es útil porque da tiempo de reaccionar.

**Por qué es posible predecirlo.** El río no cambia de golpe: la **onda de crecida viaja aguas abajo**. Las estaciones, de aguas arriba a aguas abajo, son Puerto Ayacucho, Caicara, Ciudad Bolívar y Palúa, y la señal tarda unos 18 días en llegar de Ayacucho a Ciudad Bolívar y unos 4 desde Caicara. Además, la lluvia que cae en las subcuencas (Meta, Guaviare, Apure, Ventuari y Caroní) llega al cauce días o semanas después.

**Los datos de partida.** Se dispone de registros diarios de niveles desde hace décadas (Ciudad Bolívar desde 1935, Palúa desde 1943, Ayacucho desde 1963 y Caicara desde 1968). Antes de modelar se hizo una **auditoría**, porque los archivos de origen tenían problemas:
- unos archivos "imputados" rellenaban con datos inventados el hueco de Ayacucho de 2007 y 2008 (700 días);
- una hoja de trabajo tenía a Ciudad Bolívar corrida un día en 2020 y 2021;
- había 28 días con valores aberrantes;
- los supuestos cambios de referencia de Ciudad Bolívar (1987 y 2019) resultaron ser pulsos de 7 a 10 días, no escalones.

Se descartó todo lo dudoso y se trabajó solo con valores reales.

**Cómo empezó el proyecto.** La primera versión pronosticaba a 15 días y se entrenaba solo con 2009–2016, con la persistencia como referencia. El equipo fue añadiendo modelos y herramientas (un simulador de pronóstico, TimesFM, SARIMAX con AutoARIMA). En esta etapa se unificó todo: un único flujo de entrenamiento, horizonte de 14 días, datos desde 1981, lluvia por subcuenca como variable nueva y una interfaz que lee los resultados.

**Fundamento en la literatura.** Los métodos usados tienen respaldo:
- **Medida de error:** el coeficiente de Nash–Sutcliffe (NSE) es la métrica estándar en hidrología (Nash y Sutcliffe, 1970).
- **Series de tiempo clásicas:** modelos ARIMA/SARIMAX (Box, Jenkins, Reinsel y Ljung, 2015).
- **Árboles:** gradient boosting y LightGBM (Ke et al., 2017).
- **Redes neuronales:** LSTM (Hochreiter y Schmidhuber, 1997), con aplicación en hidrología (Kratzert et al., 2018); convoluciones causales dilatadas (Bai, Kolter y Koltun, 2018); Transformer (Vaswani et al., 2017).
- **Modelo fundacional:** TimesFM, de Google (Das et al., 2024).
- **Ensamble:** apilamiento o *stacking* (Wolpert, 1992).
- **Lluvia:** CHIRPS, precipitación satelital con estaciones (Funk et al., 2015).

**Qué aporta este trabajo:** no inventa un método nuevo, sino que **compara con rigor** modelos conocidos sobre datos auditados, con una partición temporal sin fugas, y los pone en una interfaz que muestra el pronóstico día a día.

---

## 1. Por qué se escogieron estos modelos

El criterio fue **cubrir familias distintas** y tener **puntos de comparación**, siguiendo el plan definido al inicio del proyecto.

| Familia | Modelos | Por qué están |
|---|---|---|
| Líneas base | Persistencia, Climatología, Anomalía amortiguada | Son la "vara de medir". Si un modelo complejo no gana a la persistencia, no sirve. |
| Lineal | Ridge | Es la referencia lineal. Si un modelo sencillo casi iguala a los complejos, el problema es en gran parte lineal. |
| Árboles | Random Forest, XGBoost, LightGBM | Capturan relaciones no lineales (por ejemplo, el efecto de la lluvia depende de la época). LightGBM fue el punto de partida; los otros dos se añadieron para comparar tres árboles distintos. |
| Series de tiempo | SARIMAX | Es el método clásico para series con memoria. Se usa con las estaciones aguas arriba como variables externas. |
| Aditivo | Prophet | **No estaba en el plan original**: lo añadieron los compañeros del equipo como alternativa con estacionalidad explícita. |
| Redes neuronales | LSTM, CNN 1D, Transformer | Se incluyen para ver si el aprendizaje profundo aprovecha la ventana de días anteriores (memoria secuencial, convoluciones, atención). |
| Modelo fundacional | Google TimesFM | Modelo preentrenado con millones de series; sirve para ver qué tan bien funciona **sin entrenarlo** con nuestros datos. |
| Ensamble | Apilado (stacking) | Combina los modelos con pesos aprendidos en validación; es el cierre natural de la comparación. |

**Lo honesto que conviene decir:** no son "los mejores posibles", son los del plan inicial más lo que se fue sumando. Y la comparación misma justifica descartar varios como principales (TimesFM, SARIMAX, Prophet).

---

## 2. Qué hace cada modelo y en qué favorece

| Modelo | Qué hace | En qué favorece | Límite |
|---|---|---|---|
| **Persistencia** | Dice que dentro de *h* días el nivel será igual al de hoy. | Es la comparación más exigente a 1 día. | A 14 días se equivoca más de un metro. |
| **Climatología** | Predice el nivel típico de esa fecha del año (2 armónicos ajustados con datos de entrenamiento). | Muestra cuánto explica el ciclo anual por sí solo. | Ignora la situación actual del río. |
| **Anomalía amortiguada** | Toma la anomalía de hoy (nivel − típico) y la va apagando hacia lo normal con un factor aprendido por horizonte. | Línea base sólida y barata: ya reduce el error a la mitad de la persistencia. | No usa otras estaciones ni lluvia. |
| **Ridge** | Regresión lineal con penalización, sobre las 104 variables. | Rápido, estable e interpretable; casi iguala a los árboles. | Solo relaciones lineales. |
| **Random Forest** | Cientos de árboles de decisión que votan. | Robusto, casi sin ajustar; el mejor en Palúa (33,0 cm). | Más lento; no extrapola fuera del rango visto. |
| **XGBoost / LightGBM** | Árboles construidos en secuencia, cada uno corrige los errores del anterior; paran cuando la validación deja de mejorar. | Muy precisos con datos tabulares; aprovechan la lluvia mejor que Ridge. | Pueden sobreajustar sin parada temprana. |
| **SARIMAX** | Modela la anomalía del nivel como una serie con memoria (orden elegido por AutoARIMA) y usa las anomalías de las otras estaciones, con 14 días de retraso. | Es el método estadístico clásico; da explicación de la memoria del río. | Necesita serie continua (parte de dic-2008) y no usa lluvia. |
| **Prophet** | Estacionalidad anual flexible más regresores de las estaciones. | Maneja bien el ciclo anual. | Rinde peor que Ridge y los árboles. |
| **TimesFM (Google)** | Modelo preentrenado de 200 millones de parámetros; lee 128 días de la serie y proyecta. | Funciona sin entrenar: útil para ver el poder de un modelo fundacional. | Solo ve la serie de un punto, no las otras estaciones ni la lluvia: es el peor (69 y 59 cm). |
| **LSTM / CNN 1D / Transformer** | Leen una ventana de 60 días de las 4 estaciones y predicen los 14 horizontes a la vez; llevan un atajo lineal. | Capturan patrones secuenciales sin definir las variables a mano. | Con ~12 000 muestras no superan a los árboles; más difíciles de explicar. |
| **Ensamble** | Combina las predicciones de los demás con pesos no negativos ajustados en validación. | Reduce el error al promediar fallos distintos: el mejor en Ciudad Bolívar (33,2 cm). | La ganancia sobre el mejor individual es pequeña. |

---

## 3. Cómo predicen los modelos

**Estrategia directa.** No se predice el nivel, sino el **cambio**: ŷ(t+h) = y(t) + f(x(t)), usando solo información disponible hasta el día *t*. Se entrena un modelo por horizonte (1, 2, …, 14 días) y por estación. Así se evita acumular errores día tras día.

**Las 104 variables que ve cada modelo** (todas conocidas en *t*):

| Grupo | Cantidad | Qué es |
|---|---:|---|
| Cíclicas | 7 | Seno y coseno anuales (3 armónicos) de la fecha objetivo y el cambio que se espera por la época del año. |
| Rezagos | 40 | Nivel de las 4 estaciones hace 0, 1, 2, 3, 5, 7, 10, 15, 20 y 30 días. |
| Tendencias | 20 | Cuánto cambió cada estación en 1, 3, 7, 15 y 30 días. |
| Suavizado | 12 | Media de 7 y 30 días y anomalía de cada estación. |
| Lluvia | 25 | Lluvia acumulada (3, 7, 15, 30 y 60 días) en 5 subcuencas: Meta, Guaviare, Apure, Ventuari y Caroní. |

**Qué aporta cada grupo** (análisis de contribución, Ciudad Bolívar, error al quitarlo):
- **Las otras estaciones** son lo más importante: sin ellas, LightGBM pasa de 34,3 a 40,0 cm y Ridge de 37,5 a 45,6 cm. Es la onda de crecida que viaja aguas abajo.
- **La lluvia** ayuda a LightGBM en Ciudad Bolívar (35,8 → 34,3 cm al incluirla), pero en Palúa no mejora. Hay que decirlo así.

**Sin hacer trampa:** la climatología y los escaladores se ajustan solo con datos de entrenamiento, y una prueba automática comprueba que cambiar el futuro no altera ninguna variable pasada.

---

## 4. Rango de fechas

**Datos de niveles:** 1 de enero de 1981 a 24 de febrero de 2025, diarios, de las 4 estaciones. **Lluvia:** CHIRPS diaria 1981–2025.

**Partición cronológica (nunca aleatoria):**

| Conjunto | Fechas | Para qué |
|---|---|---|
| Entrenamiento | desde el inicio del rango hasta 31-dic-2016 | Los modelos aprenden aquí. |
| Validación | 2017 a 2019 | Elegir hiperparámetros, parar el entrenamiento y ajustar el ensamble. |
| Prueba | 2020 a 24-feb-2025 | Medir el error real, con datos que ningún modelo vio. |

**Dos rangos de entrenamiento** (la prueba es la misma, así que se pueden comparar):
- **Completo:** desde 1981.
- **Reciente:** desde 2009.

**Por qué 1981 y no antes:**
- La lluvia satelital CHIRPS empieza en 1981 (y con 60 días de acumulado, la primera muestra útil es el 1-mar-1981).
- Antes de 1974 no están disponibles las cuatro estaciones juntas.

**Por qué hay un rango "reciente" desde 2009:** es el único bloque continuo sin huecos en las 4 estaciones. Entre el 1-ene-2007 y el 30-nov-2008 **Ayacucho no tiene datos reales** (700 días). Los archivos "imputados" rellenaban ese hueco con datos inventados; la auditoría lo detectó y **no se rellena**: las muestras que lo tocan se descartan.

**Por qué el rango completo es el recomendado:** pasa de 2.849 a 12.346 muestras de entrenamiento. Experimento a 14 días con la misma prueba:

| | Reciente (2009) | Completo (1981) |
|---|--:|--:|
| Ciudad Bolívar, LightGBM | 36,6 cm | **34,4 cm** |
| Palúa, LightGBM | 34,9 cm | **33,9 cm** |
| Palúa, Ridge | 37,5 cm | **35,1 cm** |
| Ciudad Bolívar, Ridge | 37,2 cm | 37,5 cm (igual) |

**Auditoría de datos (por qué confiar en ellos):** se compararon todos los archivos con la fuente original, se descartaron 28 días aberrantes, se detectó que la hoja `Entrenar` tenía a Ciudad Bolívar corrida un día en 2020–2021, y los supuestos "cambios de referencia" de 1987 y 2019 resultaron ser pulsos de 7–10 días, no escalones.

---

## 5. Resultados para tener a mano (MAE a 14 días, prueba 2020–feb 2025)

| Modelo | C. Bolívar completo | Palúa completo |
|---|--:|--:|
| Ensamble | **33,2 cm** | 33,1 cm |
| Random Forest | 33,8 | **33,0** |
| XGBoost | 34,0 | 34,0 |
| LightGBM | 34,3 | 34,1 |
| Transformer / LSTM | 35,2 / 35,5 | 37,8 / 36,5 |
| Ridge | 37,5 | 35,1 |
| SARIMAX | 47,1 | 40,4 |
| TimesFM | 69,2 | 58,9 |
| Persistencia (referencia) | 102,0 | 77,0 |

El NSE (calidad del ajuste, 1 es perfecto) está por encima de 0,98 en los mejores modelos.


---

## 5b. El mejor modelo y por qué

**El mejor es el Ensamble apilado.** Con el rango completo a 14 días:

| | Ciudad Bolívar | Palúa |
|---|--:|--:|
| Ensamble | **33,2 cm** | 33,1 cm |
| Mejor modelo individual | Random Forest 33,8 cm | Random Forest **33,0 cm** |
| Mejora frente a la persistencia | 68 % | 57 % |
| NSE | 0,990 | 0,984 |

**Por qué el Ensamble y no un modelo individual:**
1. **Es el más consistente.** Es el mejor modelo en 11 de los 14 horizontes en Ciudad Bolívar y en 10 de 14 en Palúa (rango completo); con el rango reciente, en 14 de 14 y 12 de 14. Cuando no gana, queda a menos de 0,15 cm del primero.
2. **No depende de la suerte de un solo modelo.** El Random Forest gana en Palúa a 14 días por solo 0,1 cm, pero en Ciudad Bolívar queda 0,6 cm por detrás. El Ensamble está arriba en las dos estaciones y en los dos rangos.
3. **Combina errores distintos.** Cada modelo falla en días diferentes (los árboles con la lluvia, Ridge con la tendencia lineal, las redes con la memoria de la ventana). El metamodelo aprende en validación cuánto fiarse de cada uno en cada horizonte. Por ejemplo, a 14 días en Ciudad Bolívar pesan sobre todo XGBoost (0,40), LightGBM (0,28) y CNN 1D (0,24); en Palúa, LightGBM (0,51), Transformer (0,28) y Ridge (0,28).
4. **Los pesos se aprenden con datos que el modelo no usó para entrenar** (validación 2017–2019), y se evalúa en 2020–2025, así que no hay sesgo a su favor.

**Lo que hay que decir con honestidad:** la ventaja sobre el mejor modelo individual es **pequeña** (menos de 1 cm), y en Palúa el Random Forest empata. Si se necesita algo más simple y rápido de entrenar, **Random Forest** o **LightGBM** dan casi lo mismo con un solo modelo. El valor del ensamble está en la regularidad, no en una gran diferencia.

**Y si preguntan "¿cuál recomendarías?":** el Ensamble para pronosticar; y Ridge para explicar, porque es el más sencillo de interpretar y queda a solo 2 cm (Palúa) a 4 cm (Ciudad Bolívar).

---

## 6. Preguntas que pueden hacerte

**¿Por qué no usar solo el mejor modelo?** Porque sin los demás no se sabría que es el mejor, ni cuánto aporta cada tipo de información. La comparación es el resultado.

**¿Por qué los árboles ganan a las redes neuronales?** Con ~12 000 muestras diarias, los datos son pocos para redes grandes; los árboles se ajustan bien a datos tabulares. Es un resultado habitual.

**¿Por qué TimesFM es tan malo?** No ve las otras estaciones ni la lluvia, y la clave aquí es la onda que viaja aguas abajo. Se incluyó para comprobar el poder de un modelo preentrenado, y la respuesta es que no basta sin esa información.

**¿Por qué 14 días y no más?** Se definió 14 días como horizonte del proyecto. A más horizonte el error crece (a 7 días ronda 16 cm, a 14 unos 33 cm): la mayor parte del error está en los últimos días.

**¿Cómo se sabe que no hay fuga de información?** Partición por fechas, climatología y escaladores ajustados solo con entrenamiento, evaluación solo sobre días observados, y una prueba automática que altera el futuro y verifica que las variables pasadas no cambian.

**¿Y los días sin datos?** Los huecos de hasta 30 días se interpolan y esos días no cuentan en las métricas. El hueco de 700 días de Ayacucho no se rellena.

**¿Para qué sirve esto en la práctica?** Para anticipar crecidas: la interfaz muestra la trayectoria de cada modelo a 1–14 días y un boletín automático indica si se superaría el umbral de alerta de 16,5 m en Ciudad Bolívar.

---

## 7. Limitaciones (dilas tú antes de que pregunten)

- La prueba abarca 5 años; un evento extremo raro puede no haber ocurrido en ese tiempo.
- Las subcuencas de lluvia son **rectángulos aproximados**, no los límites reales de cuenca.
- Se usa lluvia **observada hasta hoy**, no pronosticada: el modelo no sabe cuánto va a llover en los próximos días. Incorporar pronósticos de lluvia es la mejora natural.
- La ganancia del ensamble sobre el mejor modelo individual es pequeña (menos de 1 cm).
- El boletín del dashboard usa una plantilla, **no un modelo de lenguaje**. El modelo de lenguaje (`qwen2.5:7b`) está instalado, pero no integrado.

## 8. Trabajo futuro

Pronósticos de lluvia como entrada; límites reales de las subcuencas; usar la GPU para entrenar las redes; regularizar los árboles; un modelo de lenguaje local solo para redactar el boletín con cifras ya calculadas (nunca para calcularlas).
