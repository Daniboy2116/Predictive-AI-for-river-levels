# Predicción del nivel del río Orinoco a 14 días

Pronóstico del nivel diario del Orinoco en **Ciudad Bolívar** y **Palúa** con hasta 14 días de anticipación,
usando también las estaciones aguas arriba (**Puerto Ayacucho** y **Caicara**), la lluvia y variables terrestres ERA5-Land por subcuenca.
Se comparan líneas base, modelos estadísticos, ensambles de árboles, redes neuronales y un ensamble apilado.

## Qué ofrece

- **Pronóstico de cualquier día de 1 a 14 días:** en el dashboard (pestaña *Pronóstico por día*) se elige una fecha de
  emisión y cuántos días ver (1 a 14) y aparece la trayectoria de cada modelo junto al nivel observado. Con la fecha más
  reciente se ve el **pronóstico operativo**: los 14 días siguientes al último dato (5-dic-2026).
- **Dos rangos de entrenamiento:** `completo` (1981–2026) o `reciente` (2009–2026), con la misma prueba 2020–2026 para
  poder compararlos. Se elige en la app o con `python main.py --rango`.
- **Evaluación honesta por horizonte:** MAE, RMSE y NSE para cada horizonte de 1 a 14 días, solo con días observados.
- **Comparación de 14 modelos** y análisis de qué grupos de variables aportan más.

## Resultados (MAE a 14 días, prueba 2020-01-01 – 2026-12-05)

| Modelo | C. Bolívar completo | C. Bolívar reciente | Palúa completo | Palúa reciente |
|---|--:|--:|--:|--:|
| Ensamble | 27.3 cm | 29.9 cm | 27.7 cm | 29.2 cm |
| XGBoost | 27.6 cm | 30.2 cm | 29.0 cm | 31.4 cm |
| LightGBM | 28.3 cm | 29.7 cm | 29.0 cm | 31.6 cm |
| Ridge | 30.2 cm | 33.6 cm | 29.5 cm | 30.4 cm |
| RandomForest | 31.4 cm | 35.3 cm | 30.8 cm | 33.1 cm |
| Transformer | 35.3 cm | 38.7 cm | 32.7 cm | 34.9 cm |
| LSTM | 35.8 cm | 38.7 cm | 33.1 cm | 34.8 cm |
| CNN1D | 35.9 cm | 39.1 cm | 32.8 cm | 35.0 cm |
| Prophet | 41.4 cm | 43.1 cm | 35.5 cm | 36.7 cm |
| SARIMAX | 45.4 cm | 45.9 cm | 38.0 cm | 38.0 cm |
| AnomaliaAmortiguada | 51.6 cm | 51.8 cm | 42.5 cm | 42.0 cm |
| TimesFM | 67.5 cm | 67.5 cm | 57.7 cm | 57.7 cm |
| Persistencia | 102.7 cm | 102.7 cm | 78.9 cm | 78.9 cm |
| Climatologia | 123.1 cm | 120.9 cm | 98.7 cm | 97.6 cm |

`completo` entrena desde 1981 y `reciente` desde 2009; la prueba (2020–2026) es la misma; los modelos tabulares (Ridge, árboles, ensamble) entrenan desde 2000 porque necesitan la lluvia pronosticada GEFS. Ordenado por el error en Ciudad Bolívar con el rango completo.

*Nota (diciembre 2026):* todas las cifras incluyen la lluvia pronosticada GEFS (antes de añadirla el ensamble completo daba 31.4 / 30.1 cm), ERA5-Land, el reentrenamiento con validación, los hiperparámetros de Optuna y las redes promediadas en 5 semillas.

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
| Variables (154) | Cíclicas (7), rezagos (40), tendencias (20), suavizado (12), lluvia acumulada CHIRPS en 5 subcuencas × 5 ventanas (25) y variables ERA5-Land en 5 subcuencas × 8 variables (40: humedad del suelo `swvl2`–`4`, cambio de `swvl3` a 7 días, escorrentía acumulada 7/30/90 días y evaporación acumulada 30 días) y lluvia pronosticada GEFS en 5 subcuencas × 2 tramos (10: semana 1 y resto del horizonte, emitida en t) |
| Partición | Entrenamiento hasta 2016 (desde 1981 o 2009) · validación 2017–2019 · prueba 2020–2026 (por fecha objetivo) |
| Sin fugas | Climatología y escaladores ajustados solo con train; prueba automática de fuga de información futura |
| Reentrenamiento | Con `REENTRENAR_CON_VALIDACION = True` (`src/configuracion.py`), los ajustes se eligen en validación con modelos solo-train y luego se reentrena con train + validación para prueba y pronóstico operativo; las predicciones de validación (que alimentan al ensamble) siguen siendo solo-train |
| Métricas | MAE, RMSE, NSE (Nash-Sutcliffe) y mejora del MAE frente a la persistencia |

### Modelos

| Familia | Modelos | Archivo |
|---------|---------|---------|
| Líneas base | Persistencia, Climatología armónica, Anomalía amortiguada | `src/models/linea_base.py` |
| Lineal | Ridge | `src/models/lineal_model.py` |
| Árboles | Random Forest, XGBoost, LightGBM (XGBoost y LightGBM con hiperparámetros de `ajustar_hiperparametros.py`) | `src/models/tree_models.py` |
| Estadístico | SARIMAX (orden elegido por AutoARIMA, anomalía + exógenas aguas arriba) | `src/models/arima_model.py` |
| Foundation Model / aditivo | Google TimesFM (zero-shot), Prophet | `src/models/google_model.py` |
| Redes neuronales | LSTM, CNN 1D causal dilatada, Transformer (salida de 14 horizontes) | `src/models/neural_models.py` |
| Ensamble | Apilamiento con pesos no negativos ajustados en predicciones de validación (solo-train) | `src/models/ensamble.py` |

SARIMAX parte de diciembre de 2008 aunque se entrene con el rango completo (necesita una serie sin huecos). Un modelo no
se implementa dos veces: `main.py` es el único que entrena y la app solo lee sus resultados.

## Datos

1. **Niveles:** `data/niveles_reales_1981_2026.csv` (diario, 1981-01-01 a 2026-12-05, una columna por estación, en
   metros). Lo arma `data/auditoria/scripts/11_serie_extendida.py`: corrige días corridos y la referencia de Palúa y añade
   2025-2026 con los PDF de INAMEH (`09_inameh_pdf.py`, validado al cm contra la serie auditada en
   `data/auditoria/inameh_validacion.md`) y el Telegram de Protección Civil (`10_telegram_pcivil.py`). Ciudad Bolívar
   después de feb-2025 solo tiene lo publicado (~40 % de los días). La base 1981-2025 la arma
   `data/auditoria/scripts/08_serie_completa.py` con la serie auditada (`data/auditoria/`, fuente: hojas por
   estación de `DATOS RIO ORINOCO.xlsx`; sin imputados ni días aberrantes) y `data/niveles_reales.xlsx` (2009–2026).
2. **Lluvia:** `data/lluvia_subcuencas.csv` (CHIRPS diario 1981–2026 + preliminar v3 para los últimos días con `descargar_chirps_prelim.py`, mm/día, promedio de las subcuencas Meta, Guaviare,
   Apure, Ventuari y Caroní). Se genera con `python descargar_lluvia_gee.py --proyecto ID_DEL_PROYECTO` (requiere una
   cuenta de Google con Earth Engine y haber ejecutado `earthengine authenticate`). Las cajas de cada subcuenca son
   rectángulos aproximados.
3. **Suelo, escorrentía y evaporación ERA5-Land (en producción):** `data/era5_land_subcuencas.csv` (diario
   desde 1981 por subcuenca). Se genera con `python descargar_era5_land_gee.py --proyecto ID_DEL_PROYECTO` (Google
   Earth Engine). En `src/preprocessing.py` (`construir_variables_era5`) aporta 40 variables (`era5_*`): `swvl2`–`4`,
   cambio de `swvl3` a 7 días, escorrentía acumulada 7/30/90 días y evaporación acumulada 30 días.
   **Lluvia pronosticada GEFS (en producción):** `data/gefs_lluvia_pronosticada.csv` (reforecast GEFSv12 2000–2019,
   `descargar_gefs_reforecast.py`) y `data/gefs_operativo.csv` (GEFS operativo 2020 en adelante, bucket `noaa-gefs-pds`,
   `descargar_gefs_operativo.py`; v11 hasta el 22-sep-2020 y v12 después). Miembro de control, lluvia por subcuenca para
   los días de plazo d01–d16 de cada emisión de 00 UTC. Para pronosticar desde un día nuevo hay que actualizar antes
   `gefs_operativo.csv` (`python descargar_gefs_operativo.py --inicio <última fecha>`). Aporta 10 variables (`lluvia_gefs_*`).
4. **Control de calidad:** `python main.py --familias lineas_base` lista los saltos detectados. Si alguno se confirma con
   quien opera la estación, se declara en `CAMBIOS_DE_REFERENCIA` (`src/configuracion.py`).
5. **Solo para experimentos (`experimentos.py`):**
   - `data/indices_climaticos.csv` (`descargar_indices_climaticos.py`): índices mensuales NOAA PSL (desplazados un mes)
     y MJO diario del BOM; no mejoró, descartado.
   - `data/guri_nivel.csv` (`descargar_guri.py`): nivel del embalse de Guri por altimetría (NASA GWM), cada ~10 días
     desde 1992; no mejoró, descartado.
   - `data/glofas_caudales.csv` (`descargar_glofas.py`): caudales GloFAS v4 de EWDS/Copernicus; requiere un archivo de credenciales
     EWDS (por ejemplo `~/.ewdsapirc`, indicado con la variable `CDSAPI_RC`) y aceptar la licencia del conjunto. Descarga un año por solicitud (opción `--del-mas-reciente`) y los
     NetCDF crudos quedan en `data/glofas/` (ignorados por git); no mejoró, descartado.

## Experimentos e hiperparámetros

- **Banco de variables (`experimentos.py`):** compara combinaciones de variables (`EXPERIMENTOS`) con Ridge y LightGBM
  bajo los esquemas `validacion` (2017–2019) y `bloques` (origen rodante anual 2010–2019, reajustando climatología y
  escalador por pliegue, sin tocar nunca 2020+). Opciones CLI: `--experimentos`, `--esquema` y `--horizontes`. Guarda
  resultados en `outputs/experimentos/`.
- **Búsqueda de hiperparámetros (`ajustar_hiperparametros.py`):** optimización con Optuna (`TPESampler` +
  `MedianPruner`, SQLite reanudable en `outputs/hiperparametros/optuna.db`) para `lightgbm`, `xgboost` y
  `randomforest` sobre los mismos bloques 2010–2019; guarda resultados en `outputs/hiperparametros/`. De esta búsqueda
  salen los hiperparámetros de XGBoost y LightGBM en `src/models/tree_models.py`.

## Estructura

```
create_dummy_data.py        # datos simulados (solo para las pruebas del control de calidad)
descargar_lluvia_gee.py     # lluvia CHIRPS por subcuenca (Earth Engine)
descargar_era5_land_gee.py  # variables ERA5-Land por subcuenca (Earth Engine, en producción)
descargar_gefs_reforecast.py  # lluvia pronosticada GEFSv12 reforecast 2000-2019 (en producción)
descargar_gefs_operativo.py   # lluvia pronosticada GEFS operativo 2020+ (en producción)
descargar_indices_climaticos.py  # índices NOAA PSL y MJO BOM (solo experimentos; descartado)
descargar_guri.py           # nivel del embalse de Guri por altimetría (solo experimentos; descartado)
descargar_glofas.py         # caudales GloFAS v4 EWDS/Copernicus (solo experimentos; descartado)
experimentos.py             # banco de experimentos de variables (--experimentos, --esquema, --horizontes)
ajustar_hiperparametros.py  # búsqueda Optuna (TPE + MedianPruner) sobre bloques 2010-2019
data/niveles_reales_1981_2026.csv   # niveles reales auditados, corregidos y extendidos
data/lluvia_subcuencas.csv  # lluvia diaria por subcuenca
data/era5_land_subcuencas.csv       # ERA5-Land diario por subcuenca (en producción)
data/gefs_lluvia_pronosticada.csv   # GEFS reforecast d01-d16 por subcuenca (en producción)
data/gefs_operativo.csv             # GEFS operativo d01-d16 por subcuenca (en producción)
data/indices_climaticos.csv # índices climáticos (experimentos; descartado)
data/guri_nivel.csv         # nivel de Guri cada ~10 días (experimentos; descartado)
data/glofas_caudales.csv    # caudales GloFAS v4 extraídos (experimentos; descartado)
data/glofas/                # NetCDF crudos anuales de GloFAS (ignorados por git)
data/auditoria/             # informe, scripts y serie real 1935-2025
data/datos_rios.xlsx        # datos simulados
src/configuracion.py        # estaciones, horizontes, rangos, fechas de corte, REENTRENAR_CON_VALIDACION
src/preprocessing.py        # carga, control de calidad, huecos, climatología, variables (154), split, escalado
src/evaluate.py             # métricas y exportación a outputs/<rango>/
src/contribucion.py         # análisis de contribución por grupos de variables (incluye 'suelo')
src/eventos.py              # arma un pronóstico emitido en un día t0 a partir de los resultados guardados
src/models/                 # un archivo por familia de modelos (4 pasos cada uno)
tests/                      # pruebas pytest
app.py                      # dashboard Streamlit + Plotly
main.py                     # flujo completo (--rango, --familias)
proyecto_completo.ipynb     # recorrido educativo de principio a fin
```
