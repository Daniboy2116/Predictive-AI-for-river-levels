# Predicción del nivel del río Orinoco a 14 días

Pronóstico del nivel diario del Orinoco en **Ciudad Bolívar** y **Palúa** con hasta 14 días de anticipación,
usando también las estaciones aguas arriba (**Puerto Ayacucho** y **Caicara**) y la lluvia por subcuenca.
Se comparan líneas base, modelos estadísticos, ensambles de árboles, redes neuronales y un ensamble apilado.

## Qué ofrece

- **Pronóstico de cualquier día de 1 a 14 días:** en el dashboard (pestaña *Pronóstico por día*) se elige una fecha de
  emisión y cuántos días ver (1 a 14) y aparece la trayectoria de cada modelo junto al nivel observado. Con la fecha más
  reciente se ve el **pronóstico operativo**: los 14 días siguientes al último dato (24-feb-2025).
- **Dos rangos de entrenamiento:** `completo` (1981–2025) o `reciente` (2009–2025), con la misma prueba 2020–2025 para
  poder compararlos. Se elige en la app o con `python main.py --rango`.
- **Evaluación honesta por horizonte:** MAE, RMSE y NSE para cada horizonte de 1 a 14 días, solo con días observados.
- **Comparación de 14 modelos** y análisis de qué grupos de variables aportan más.

## Resultados (MAE a 14 días, prueba 2020–feb 2025)

| Modelo | C. Bolívar completo | C. Bolívar reciente | Palúa completo | Palúa reciente |
|---|--:|--:|--:|--:|
| Ensamble | 33.2 cm | 34.6 cm | 33.1 cm | 33.9 cm |
| RandomForest | 33.8 cm | 37.5 cm | 33.0 cm | 35.5 cm |
| XGBoost | 34.0 cm | 36.7 cm | 34.0 cm | 35.9 cm |
| LightGBM | 34.3 cm | 36.5 cm | 34.1 cm | 35.0 cm |
| Transformer | 35.2 cm | 40.2 cm | 37.8 cm | 39.6 cm |
| LSTM | 35.5 cm | 40.2 cm | 36.5 cm | 39.8 cm |
| Ridge | 37.5 cm | 37.1 cm | 35.1 cm | 36.6 cm |
| CNN1D | 39.9 cm | 40.7 cm | 35.9 cm | 39.5 cm |
| Prophet | 41.4 cm | 42.9 cm | 38.2 cm | 39.7 cm |
| SARIMAX | 47.1 cm | 46.8 cm | 40.4 cm | 40.7 cm |
| AnomaliaAmortiguada | 52.7 cm | 53.2 cm | 45.0 cm | 44.7 cm |
| TimesFM | 69.2 cm | 69.2 cm | 58.9 cm | 58.9 cm |
| Persistencia | 102.0 cm | 102.0 cm | 77.0 cm | 77.0 cm |
| Climatologia | 122.5 cm | 121.0 cm | 108.2 cm | 109.1 cm |

`completo` entrena desde 1981 y `reciente` desde 2009; la prueba (2020–feb 2025) es la misma. Ordenado por el error en Ciudad Bolívar con el rango completo.

## Inicio rápido

```bash
pip install -r requirements.txt
python main.py --rango ambos          # entrena todos los modelos con los dos rangos (≈ 1 hora)
python -m streamlit run app.py        # dashboard en http://localhost:8501
python -m pytest                      # pruebas (fugas de información, huecos, split, métricas, eventos)
```

Para ejecutar solo algunas familias o un rango:

```bash
python main.py --rango completo --familias lineas_base lineal arboles ensamble
```

Familias: `lineas_base`, `lineal`, `arboles`, `arima`, `timesfm`, `prophet`, `redes`, `ensamble`, `contribucion`.
Cada módulo de `src/models/` también se puede ejecutar solo, por ejemplo `python -m src.models.tree_models`
(usa el rango de la variable de entorno `RANGO_ENTRENAMIENTO`, por defecto `completo`).
La app también puede lanzar el entrenamiento de un rango con el botón **Entrenar con este rango**.

## Metodología

| Paso | Qué se hace |
|------|-------------|
| Control de calidad | Detecta cambios del cero de la regla comparando cada estación con dos vecinas; corrige los confirmados en `src/configuracion.py` |
| Huecos | Interpola solo huecos de hasta 30 días; el de Ayacucho 2007-2008 (700 días) no se rellena y las muestras que lo tocan se descartan. Las métricas se calculan **solo con días observados** |
| Objetivo | Pronóstico directo: ŷ(t+h) = y(t) + f(x(t)); el modelo aprende el **cambio** a h días |
| Variables (104) | Cíclicas (7), rezagos (40), tendencias (20), suavizado (12) y lluvia acumulada CHIRPS en 5 subcuencas × 5 ventanas (25), todas conocidas en t |
| Partición | Entrenamiento hasta 2016 (desde 1981 o 2009) · validación 2017–2019 · prueba 2020–feb 2025 (por fecha objetivo) |
| Sin fugas | Climatología y escaladores ajustados solo con train; prueba automática de fuga de información futura |
| Métricas | MAE, RMSE, NSE (Nash-Sutcliffe) y mejora del MAE frente a la persistencia |

### Modelos

| Familia | Modelos | Archivo |
|---------|---------|---------|
| Líneas base | Persistencia, Climatología armónica, Anomalía amortiguada | `src/models/linea_base.py` |
| Lineal | Ridge | `src/models/lineal_model.py` |
| Árboles | Random Forest, XGBoost, LightGBM | `src/models/tree_models.py` |
| Estadístico | SARIMAX (orden elegido por AutoARIMA, anomalía + exógenas aguas arriba) | `src/models/arima_model.py` |
| Foundation Model / aditivo | Google TimesFM (zero-shot), Prophet | `src/models/google_model.py` |
| Redes neuronales | LSTM, CNN 1D causal dilatada, Transformer (salida de 14 horizontes) | `src/models/neural_models.py` |
| Ensamble | Apilamiento con pesos no negativos ajustados en validación | `src/models/ensamble.py` |

SARIMAX parte de diciembre de 2008 aunque se entrene con el rango completo (necesita una serie sin huecos). Un modelo no
se implementa dos veces: `main.py` es el único que entrena y la app solo lee sus resultados.

## Datos

1. **Niveles:** `data/niveles_reales_1981_2025.csv` (diario, 1981-01-01 a 2025-02-24, una columna por estación, en
   metros). Lo arma `data/auditoria/scripts/08_serie_completa.py` con la serie auditada (`data/auditoria/`, fuente: hojas por
   estación de `DATOS RIO ORINOCO.xlsx`; sin imputados ni días aberrantes) y `data/niveles_reales.xlsx` (2009–2025).
2. **Lluvia:** `data/lluvia_subcuencas.csv` (CHIRPS diario 1981–2025, mm/día, promedio de las subcuencas Meta, Guaviare,
   Apure, Ventuari y Caroní). Se genera con `python descargar_lluvia_gee.py --proyecto ID_DEL_PROYECTO` (requiere una
   cuenta de Google con Earth Engine y haber ejecutado `earthengine authenticate`). Las cajas de cada subcuenca son
   rectángulos aproximados.
3. **Control de calidad:** `python main.py --familias lineas_base` lista los saltos detectados. Si alguno se confirma con
   quien opera la estación, se declara en `CAMBIOS_DE_REFERENCIA` (`src/configuracion.py`).

## Estructura

```
create_dummy_data.py        # datos simulados (solo para las pruebas del control de calidad)
descargar_lluvia_gee.py     # lluvia CHIRPS por subcuenca (Earth Engine)
data/niveles_reales_1981_2025.csv   # niveles reales auditados
data/lluvia_subcuencas.csv  # lluvia diaria por subcuenca
data/auditoria/             # informe, scripts y serie real 1935-2025
data/datos_rios.xlsx        # datos simulados
src/configuracion.py        # estaciones, horizontes, rangos de entrenamiento, fechas de corte
src/preprocessing.py        # carga, control de calidad, huecos, climatología, variables, split, escalado
src/evaluate.py             # métricas y exportación a outputs/<rango>/
src/contribucion.py         # análisis de contribución por grupos de variables
src/eventos.py              # arma un pronóstico emitido en un día t0 a partir de los resultados guardados
src/models/                 # un archivo por familia de modelos (4 pasos cada uno)
tests/                      # pruebas pytest
app.py                      # dashboard Streamlit + Plotly
main.py                     # flujo completo (--rango, --familias)
proyecto_completo.ipynb     # recorrido educativo de principio a fin
```
