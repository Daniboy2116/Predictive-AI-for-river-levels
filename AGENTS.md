# AGENTS.md — Predicción de Niveles de Ríos

## Rol
Actuar como Ingeniero Senior de IA y Ciencia de Datos. Código modular, tipado, documentado (docstrings en español) y reproducible (semillas fijas).

## Objetivo
Pronosticar el nivel del río Orinoco (en metros) a **14 días vista** en `Ciudad_Bolivar` y `Palua`,
aprovechando la información de las estaciones aguas arriba. El análisis de referencia está en
`Nivel_Orinoco_Analisis_y_Modelos.pdf` (a 15 días: persistencia MAE 109,2 cm / 82,0 cm; LightGBM: 38,5 cm / 36,1 cm).
El horizonte se configura en `src/configuracion.py` (`HORIZONTE_PRINCIPAL`, `HORIZONTE_MAXIMO`).

## Estaciones
De aguas arriba a aguas abajo: `Ayacucho`, `Caicara`, `Ciudad_Bolivar`, `Palua`.
- Estaciones objetivo: `Ciudad_Bolivar` y `Palua` (configurable en `src/configuracion.py`).
- Las cuatro estaciones se usan como variables de entrada.

## Datos
- Niveles reales: `data/niveles_reales_1981_2026.csv` (1981-01-01 a 2026-12-05), que arma
  `data/auditoria/scripts/11_serie_extendida.py` sobre `data/niveles_reales_1981_2025.csv` (script 08) con lo extraído de
  los PDF de INAMEH (`09_inameh_pdf.py`, copias de archive.org 2017-2026 en `data/inameh/pdf/`, ignorado por git) y del
  Telegram de Protección Civil (`10_telegram_pcivil.py`). Corrige los tramos 1-mar..31-dic corridos un día por el 29-feb
  (Ayacucho 2021-2022, Caicara 2021, Palúa 2023-2024) y pone Palúa en la referencia de INAMEH (−0,43 m el 2020-01-01,
  `CAMBIOS_DE_REFERENCIA`). Después del 2025-02-24 Ciudad Bolívar solo tiene ~260 de ~650 días (lo publicado): el resto
  queda vacío y esas muestras se descartan. La serie termina el último día con las cuatro estaciones y lluvia.
  `data/niveles_reales_1981_2025.csv` lo arma `data/auditoria/scripts/08_serie_completa.py` a partir de la auditoría (`data/auditoria/`) y de `data/niveles_reales.xlsx`
  (hoja `Niveles`, 2009-2025). No usar la hoja `Entrenar` (Ciudad Bolívar corrida 1 día en 2020-2021) ni los archivos
  imputados (Ayacucho 2007-2008 es sintético). Ayacucho no tiene datos reales entre 2007-01-01 y 2008-11-30: ese hueco
  **no se rellena**; las muestras cuyas entradas lo tocan se descartan.
  Los cambios de referencia de Ciudad Bolívar 1987 y 2019 resultaron ser pulsos transitorios, no escalones permanentes.
- Lluvia: `data/lluvia_subcuencas.csv` (CHIRPS diario definitivo 1981-2026, media por subcuenca Meta, Guaviare, Apure,
  Ventuari y Caroní), la genera `descargar_lluvia_gee.py` con Google Earth Engine; los días que aún no tiene (~2 meses de
  retraso) salen de `data/lluvia_subcuencas_prelim.csv` (CHIRPS v3 preliminar escalado por subcuenca,
  `descargar_chirps_prelim.py`).
- Suelo: `data/era5_land_subcuencas.csv` (ERA5-Land diario 1981-2026 por subcuenca: humedad del suelo, escorrentía,
  evaporación), la genera `descargar_era5_land_gee.py` con Google Earth Engine.
- Lluvia pronosticada: `data/gefs_lluvia_pronosticada.csv` (GEFSv12 reforecast 2000-2019, `descargar_gefs_reforecast.py`)
  y `data/gefs_operativo.csv` (GEFS operativo 2020+, `descargar_gefs_operativo.py`; falta 2020-08-28, 404 en NOAA).
  Miembro de control, columnas `<Subcuenca>_d01..d16` por fecha de emisión (d01 = el día t). Rutas en `RUTAS_GEFS`.
  Como empieza en 2000, los modelos tabulares entrenan desde 2000 (las filas con alguna variable vacía se descartan).
- Solo para experimentos (`experimentos.py`): `data/indices_climaticos.csv` y `data/guri_nivel.csv` (no mejoraron,
  descartados) y `data/glofas_caudales.csv` (caudales GloFAS v4 de EWDS, `descargar_glofas.py`; NetCDF crudos en
  `data/glofas/`, ignorados por git; tampoco mejoró).
- **Rango de entrenamiento** (`RANGO_ENTRENAMIENTO`, `src/configuracion.py`): `completo` (desde 1981) o `reciente`
  (desde 2009). `python main.py --rango completo|reciente|ambos`. Cada rango guarda sus resultados en `outputs/<rango>/`.
  La prueba (2020–2026) es la misma en los dos, así que son comparables.
- `create_dummy_data.py` → `data/datos_rios.xlsx` queda solo para probar el control de calidad (saltos conocidos).

## Estructura
```
create_dummy_data.py
descargar_lluvia_gee.py     # lluvia CHIRPS por subcuenca (Earth Engine)
descargar_era5_land_gee.py  # ERA5-Land por subcuenca (Earth Engine)
descargar_gefs_reforecast.py, descargar_gefs_operativo.py  # lluvia pronosticada GEFS por subcuenca
descargar_indices_climaticos.py, descargar_guri.py, descargar_glofas.py  # datos solo para experimentos
experimentos.py             # banco de experimentos de variables (esquemas validacion y bloques 2010-2019)
ajustar_hiperparametros.py  # búsqueda Optuna de hiperparámetros de los árboles sobre los bloques 2010-2019
data/niveles_reales_1981_2026.csv
data/lluvia_subcuencas.csv
src/__init__.py
src/configuracion.py        # estaciones, horizontes, rango de entrenamiento, fechas de corte, rutas, semilla
src/preprocessing.py        # carga, control de calidad, huecos, climatología, variables, split, escalado
src/evaluate.py             # MAE, RMSE, NSE, mejora vs persistencia, exportación CSV/JSON
src/contribucion.py         # ablación por grupos de variables (Figura 8 del PDF)
src/eventos.py              # arma un pronóstico emitido en un día t0 a partir de outputs/<rango>/predictions.csv
src/models/__init__.py
src/models/linea_base.py    # Persistencia, Climatología armónica, Anomalía amortiguada
src/models/lineal_model.py  # Regresión Ridge
src/models/tree_models.py   # RandomForest, XGBoost, LightGBM
src/models/arima_model.py   # SARIMAX (orden elegido por AutoARIMA; anomalía + exógenas aguas arriba)
src/models/google_model.py  # Google TimesFM (zero-shot) y Prophet
src/models/neural_models.py # LSTM, CNN1D causal dilatada, Transformer (salida multi-horizonte, atajo lineal)
src/models/ensamble.py      # Ensamble apilado (stacking)
tests/                      # pruebas pytest (fugas, split, huecos, métricas, eventos, reentrenamiento, descargas, Optuna)
outputs/<rango>/            # predictions.csv, predicciones_validacion.csv, metrics.json, escaladores
app.py                      # Streamlit + Plotly (tema en .streamlit/config.toml)
main.py                     # entrenamiento y evaluación (--rango, --familias)
proyecto_completo.ipynb     # flujo completo, educativo, de principio a fin
requirements.txt
pytest.ini
```

## Reglas técnicas
1. **Preprocesamiento:** fecha → `datetime` como índice con frecuencia diaria; corregir los cambios de referencia
   declarados en la configuración; interpolar con `interpolate(method="time")` solo huecos de hasta
   `MAXIMO_HUECO_INTERPOLADO` días y **evaluar solo en días observados**.
2. **Pronóstico directo:** ŷ(t+h) = y(t) + f(x(t)). El modelo aprende el **cambio** y(t+h) − y(t) usando solo
   información disponible hasta el día t. Se pronostica y evalúa cada horizonte de 1 a 14 días (principal: 14).
   Desde el último dato disponible se emite además el **pronóstico operativo** de los próximos 14 días
   (se guarda en `predictions.csv` con `Real` vacío y `Observado = False`; no entra en las métricas).
3. **Variables (154):** cíclicas (seno/coseno k = 1..3 del día del año en t+h y cambio climatológico esperado),
   rezagos y(t−L) con L ∈ {0, 1, 2, 3, 5, 7, 10, 15, 20, 30}, tendencias Δw = y(t) − y(t−w) con
   w ∈ {1, 3, 7, 15, 30}, medias móviles de 7 y 30 días y anomalía (las cuatro estaciones), y lluvia acumulada
   (3, 7, 15, 30 y 60 días) en las cinco subcuencas, y ERA5-Land por subcuenca (humedad del suelo swvl2-4, cambio de
   swvl3 a 7 días, escorrentía acumulada 7/30/90 días, evaporación acumulada 30 días), solo con datos hasta t, y lluvia pronosticada GEFS emitida en t
   (suma de t+1..t+min(h,7) y del resto hasta t+h, por subcuenca: 10 variables).
4. **Split cronológico estricto por años:** validación 2017–2019 y prueba 2020–2026 (según la fecha objetivo t+h);
   el entrenamiento es todo lo anterior a 2017 desde el inicio del rango elegido. **Nunca** mezclar aleatoriamente.
   La climatología armónica y los escaladores (Z-Score, guardados con joblib) se ajustan **solo con train** para evitar
   *data leakage*. Todos los modelos se entrenan con train; validación sirve para *early stopping*, selección y para
   ajustar el ensamble. Con `REENTRENAR_CON_VALIDACION` (`src/configuracion.py`) cada modelo se reentrena después con
   train + validación (con los ajustes ya elegidos) para predecir prueba y futuro; las predicciones de validación que
   usa el ensamble siguen saliendo del modelo entrenado solo con train. Las decisiones de variables e hiperparámetros
   se toman con `experimentos.py` / `ajustar_hiperparametros.py`, que nunca miran 2020+.
5. **Modelos:** líneas base (persistencia, climatología armónica, anomalía amortiguada); Ridge; RandomForest,
   XGBoost y LightGBM; SARIMAX; LSTM, CNN 1D (Conv1D causal dilatada + MaxPooling1D) y Transformer (self-attention);
   Google TimesFM; Prophet; ensamble apilado. Un modelo no se implementa dos veces: `main.py` es el único que entrena.
6. **Evaluación:** métricas sobre prueba en metros: MAE, RMSE, NSE (Nash-Sutcliffe) y mejora del MAE respecto a la
   persistencia. Guardar `outputs/<rango>/predictions.csv` y `outputs/<rango>/metrics.json`.
7. **App:** Streamlit, selector de rango de entrenamiento (con botón para entrenarlo), de estación y de modelos. Pestaña
   "Pronóstico por día": se elige cualquier fecha de emisión (prueba o último dato) y cuántos días ver (1-14) y se
   muestra la trayectoria de cada modelo junto al nivel observado. La app solo lee los resultados de `main.py`.
8. **Código educativo:** imports normales al inicio del archivo (sin importaciones perezosas, `try/except ImportError`
   ni *fallbacks*), sin decoradores ni sintaxis hipercompacta. Cada modelo sigue 4 pasos marcados con encabezados
   (`# === PASO 1: PREPARACIÓN DE DATOS ===`, definición, entrenamiento, predicción + inversión de escala).
   Si un modelo se aparta de la plantilla, añadir un comentario `# [JUSTIFICACIÓN]: ...`.
9. Avanzar paso a paso; validar cada módulo antes de continuar (`python -m pytest`).
