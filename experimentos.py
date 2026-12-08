"""Banco rápido de experimentos para comparar variables sin tocar el periodo de prueba."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

from src.configuracion import (
    CARPETA_BASE_SALIDA, CARPETA_PROYECTO, ESTACIONES_OBJETIVO, FECHA_FIN_TRAIN,
    FECHA_FIN_VAL, SEMILLA, SUBCUENCAS_LLUVIA,
)
from src.preprocessing import (
    ajustar_climatologias, cambio_a_nivel, cargar_datos, construir_tabla,
    construir_variables_era5, leer_lluvia, nombres_variables,
)

ANIOS_BLOQUES = list(range(2010, 2020))
VENTANAS_LLUVIA_LARGA = [90, 120, 180]
VENTANAS_LLUVIA_ANOMALIA = [90, 120]
CARPETA_EXPERIMENTOS = CARPETA_BASE_SALIDA / "experimentos"
RUTA_HISTORIAL = CARPETA_EXPERIMENTOS / "historial.csv"
NOMBRES_MODELOS = ["Ridge", "LightGBM"]

RUTA_INDICES = CARPETA_PROYECTO / "data" / "indices_climaticos.csv"
RUTA_GLOFAS = CARPETA_PROYECTO / "data" / "glofas_caudales.csv"
RUTA_GURI = CARPETA_PROYECTO / "data" / "guri_nivel.csv"
RUTA_GEFS = CARPETA_PROYECTO / "data" / "gefs_lluvia_pronosticada.csv"
MAXIMO_DIAS_SIN_MEDICION_GURI = 30  # la altimetría mide cada ~10 días y su hueco mayor es de 30
VENTANA_GURI_CAMBIO = 30

COLUMNAS_INDICES_MENSUALES = ["nino34", "soi", "tna", "pdo"]
COLUMNAS_INDICES_MJO = ["mjo_rmm1", "mjo_rmm2", "mjo_amplitud"]
REZAGOS_GLOFAS = [3, 7, 15]
VENTANA_GLOFAS_CAMBIO = 7
VENTANA_GLOFAS_MEDIA = 30


def _agregar_lluvias_largas(tabla: pd.DataFrame, niveles: pd.DataFrame, ventanas: list[int]) -> pd.DataFrame:
    """Agrega sumas móviles pasadas de lluvia por subcuenca para las ventanas dadas."""
    resultado = tabla.copy()
    inicio_lluvia = min(niveles.index.min(), resultado.index.min())
    fin_lluvia = resultado.index.max()
    fechas_continuas = pd.date_range(inicio_lluvia, fin_lluvia, freq="D")
    lluvia = leer_lluvia(fechas_continuas)

    for subcuenca in SUBCUENCAS_LLUVIA:
        for ventana in ventanas:
            nombre_col = f"lluvia_{subcuenca}_suma_{ventana}"
            acumulada = lluvia[subcuenca].rolling(ventana).sum()
            resultado[nombre_col] = acumulada.reindex(resultado.index)

    resultado = resultado.dropna(subset=nombres_variables(resultado))
    return resultado


def _climatologia_circular_doy(serie_train: pd.Series, mitad_ventana: int = 15) -> pd.Series:
    """Calcula la media por día del año suavizada con media móvil circular de 31 días."""
    medias_doy = serie_train.groupby(serie_train.index.day_of_year).mean()
    medias_completas = medias_doy.reindex(range(1, 367))
    borde_inicio = medias_completas.iloc[-mitad_ventana:]
    borde_fin = medias_completas.iloc[:mitad_ventana]
    extendida = pd.concat([borde_inicio, medias_completas, borde_fin])
    ventana = 2 * mitad_ventana + 1
    suavizada = extendida.rolling(ventana, center=True, min_periods=1).mean()
    return suavizada.iloc[mitad_ventana:-mitad_ventana]


def experimento_base(tabla: pd.DataFrame, niveles: pd.DataFrame, fin_train: str | pd.Timestamp) -> pd.DataFrame:
    """Devuelve la tabla base de variables sin modificaciones."""
    return tabla.copy()


def experimento_sin_lluvia(tabla: pd.DataFrame, niveles: pd.DataFrame, fin_train: str | pd.Timestamp) -> pd.DataFrame:
    """Elimina todas las columnas de lluvia de la tabla de variables."""
    columnas_lluvia = []
    for columna in tabla.columns:
        if columna.startswith("lluvia_"):
            columnas_lluvia.append(columna)
    return tabla.drop(columns=columnas_lluvia).copy()


def experimento_lluvia_larga(tabla: pd.DataFrame, niveles: pd.DataFrame, fin_train: str | pd.Timestamp) -> pd.DataFrame:
    """Agrega acumulados móviles pasados de lluvia de 90, 120 y 180 días por subcuenca."""
    return _agregar_lluvias_largas(tabla, niveles, VENTANAS_LLUVIA_LARGA)


def experimento_lluvia_anomalia(tabla: pd.DataFrame, niveles: pd.DataFrame,
                                fin_train: str | pd.Timestamp) -> pd.DataFrame:
    """Reemplaza cada acumulado de lluvia por su anomalía respecto al ciclo anual de entrenamiento."""
    resultado = _agregar_lluvias_largas(tabla, niveles, VENTANAS_LLUVIA_ANOMALIA)
    en_train = resultado.index <= pd.Timestamp(fin_train)
    dias_del_anio = resultado.index.day_of_year

    columnas_suma = []
    for columna in resultado.columns:
        if columna.startswith("lluvia_") and "_suma_" in columna:
            columnas_suma.append(columna)

    for columna in columnas_suma:
        climatologia_doy = _climatologia_circular_doy(resultado.loc[en_train, columna])
        esperado = dias_del_anio.map(climatologia_doy).to_numpy(dtype=float)
        resultado[columna] = resultado[columna].to_numpy(dtype=float) - esperado

    return resultado


def leer_csv_diario(ruta: Path | str) -> pd.DataFrame:
    """Lee un CSV diario con columna Fecha y lo normaliza a frecuencia diaria."""
    ruta_archivo = Path(ruta)
    if not ruta_archivo.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de datos requerido: {ruta_archivo}"
        )
    datos = pd.read_csv(ruta_archivo, index_col="Fecha", parse_dates=["Fecha"])
    datos = datos.sort_index()
    duplicadas = datos.index.duplicated(keep="first")
    if duplicadas.any():
        datos = datos.loc[~duplicadas]
    return datos.asfreq("D")


def alinear_a_tabla(datos_diarios: pd.DataFrame, indice_tabla: pd.DatetimeIndex) -> pd.DataFrame:
    """Alinea valores diarios al índice de fechas de emisión usando solo el día t."""
    return datos_diarios.reindex(indice_tabla)


def construir_variables_glofas(datos_diarios: pd.DataFrame) -> pd.DataFrame:
    """Calcula rezagos, cambio a 7 días y media móvil de 30 días para cada punto GloFAS."""
    caracteristicas = {}
    for punto in datos_diarios.columns:
        serie = datos_diarios[punto]
        caracteristicas[f"glofas_{punto}"] = serie
        for rezago in REZAGOS_GLOFAS:
            caracteristicas[f"glofas_{punto}_rezago_{rezago}"] = serie.shift(rezago)
        caracteristicas[f"glofas_{punto}_cambio_{VENTANA_GLOFAS_CAMBIO}"] = (
            serie - serie.shift(VENTANA_GLOFAS_CAMBIO)
        )
        caracteristicas[f"glofas_{punto}_media_{VENTANA_GLOFAS_MEDIA}"] = (
            serie.rolling(VENTANA_GLOFAS_MEDIA).mean()
        )
    return pd.DataFrame(caracteristicas, index=datos_diarios.index)


def experimento_indices(tabla: pd.DataFrame, niveles: pd.DataFrame,
                        fin_train: str | pd.Timestamp) -> pd.DataFrame:
    """Agrega índices climáticos diarios; nino34 se convierte a anomalía mensual según fin_train."""
    resultado = tabla.copy()
    datos = leer_csv_diario(RUTA_INDICES)
    if "amo" in datos.columns:
        datos = datos.drop(columns=["amo"])

    for columna in COLUMNAS_INDICES_MENSUALES:
        datos[columna] = datos[columna].ffill()

    fin_train_ts = pd.Timestamp(fin_train)
    en_train = datos.index <= fin_train_ts
    if not en_train.any():
        raise ValueError("No hay filas en indices_climaticos hasta fin_train para calcular la anomalía de nino34.")
    medias_nino34 = datos.loc[en_train, "nino34"].groupby(datos.loc[en_train].index.month).mean()

    if not resultado.empty and resultado.index.max() > datos.index.max():
        rango_completo = pd.date_range(datos.index.min(), resultado.index.max(), freq="D")
        datos = datos.reindex(rango_completo)
        for columna in COLUMNAS_INDICES_MENSUALES:
            datos[columna] = datos[columna].ffill()

    esperado_nino34 = datos.index.month.map(medias_nino34).to_numpy(dtype=float)
    datos["nino34"] = datos["nino34"].to_numpy(dtype=float) - esperado_nino34

    for columna in COLUMNAS_INDICES_MJO:
        datos[columna] = datos[columna].fillna(0.0)

    alineado = alinear_a_tabla(datos, resultado.index)
    columnas_nuevas = {}
    for columna in COLUMNAS_INDICES_MENSUALES + COLUMNAS_INDICES_MJO:
        columnas_nuevas[f"indice_{columna}"] = alineado[columna]

    resultado = pd.concat([resultado, pd.DataFrame(columnas_nuevas, index=resultado.index)], axis=1)
    resultado = resultado.dropna(subset=nombres_variables(resultado))
    return resultado


def experimento_era5(tabla: pd.DataFrame, niveles: pd.DataFrame,
                     fin_train: str | pd.Timestamp) -> pd.DataFrame:
    """Alias sin cambios de base: ERA5-Land ya forma parte de la tabla de producción."""
    return experimento_base(tabla, niveles, fin_train)


def experimento_sin_era5(tabla: pd.DataFrame, niveles: pd.DataFrame,
                         fin_train: str | pd.Timestamp) -> pd.DataFrame:
    """Elimina todas las columnas de suelo, escorrentía y evaporación ERA5-Land."""
    columnas_era5 = []
    for columna in tabla.columns:
        if columna.startswith("era5_"):
            columnas_era5.append(columna)
    return tabla.drop(columns=columnas_era5).copy()


def experimento_glofas(tabla: pd.DataFrame, niveles: pd.DataFrame,
                       fin_train: str | pd.Timestamp) -> pd.DataFrame:
    """Agrega variables históricas de caudales diarios de GloFAS sin fuga de futuro."""
    resultado = tabla.copy()
    datos = leer_csv_diario(RUTA_GLOFAS)
    variables_glofas = construir_variables_glofas(datos)
    alineado = alinear_a_tabla(variables_glofas, resultado.index)
    resultado = pd.concat([resultado, alineado], axis=1)
    resultado = resultado.dropna(subset=nombres_variables(resultado))
    return resultado


def leer_guri_diario() -> pd.Series:
    """Nivel de Guri llevado a frecuencia diaria con la última medición disponible hasta cada día."""
    guri = leer_csv_diario(RUTA_GURI)["guri_nivel_m"]
    return guri.ffill(limit=MAXIMO_DIAS_SIN_MEDICION_GURI)


def experimento_guri(tabla: pd.DataFrame, niveles: pd.DataFrame,
                     fin_train: str | pd.Timestamp) -> pd.DataFrame:
    """Agrega el nivel del embalse de Guri y su cambio a 30 días (solo mediciones hasta t)."""
    resultado = tabla.copy()
    guri = leer_guri_diario()
    variables_guri = pd.DataFrame({
        "guri_nivel": guri,
        f"guri_cambio_{VENTANA_GURI_CAMBIO}": guri - guri.shift(VENTANA_GURI_CAMBIO),
    })
    alineado = alinear_a_tabla(variables_guri, resultado.index)
    resultado = pd.concat([resultado, alineado], axis=1)
    resultado = resultado.dropna(subset=nombres_variables(resultado))
    return resultado


def experimento_base_desde_guri(tabla: pd.DataFrame, niveles: pd.DataFrame,
                                fin_train: str | pd.Timestamp) -> pd.DataFrame:
    """Base con las mismas fechas que el experimento guri, para compararlos sin el efecto de perder 1981-1992."""
    con_guri = experimento_guri(tabla, niveles, fin_train)
    return tabla.loc[tabla.index.isin(con_guri.index)].copy()


def experimento_lluvia_futura_perfecta(tabla: pd.DataFrame, niveles: pd.DataFrame,
                                       fin_train: str | pd.Timestamp) -> pd.DataFrame:
    """Cota superior: agrega la lluvia REAL que cae entre t+1 y t+h, como si el pronóstico de lluvia fuera perfecto.

    Usa datos del futuro a propósito: no sirve para pronosticar, solo mide cuánto podría ganar el modelo con un
    buen pronóstico de lluvia (se divide en la primera semana y el resto del horizonte).
    """
    resultado = tabla.copy()
    fechas = pd.date_range(resultado.index.min(), resultado["fecha_objetivo"].max(), freq="D")
    acumulada = leer_lluvia(fechas).fillna(0.0).cumsum()
    horizonte = (resultado["fecha_objetivo"] - resultado.index).dt.days
    mitad = horizonte.clip(upper=7)
    fecha_mitad = resultado.index + pd.to_timedelta(mitad.to_numpy(), unit="D")
    for subcuenca in SUBCUENCAS_LLUVIA:
        en_t = acumulada[subcuenca].reindex(resultado.index).to_numpy()
        en_mitad = acumulada[subcuenca].reindex(fecha_mitad).to_numpy()
        en_objetivo = acumulada[subcuenca].reindex(resultado["fecha_objetivo"]).to_numpy()
        resultado[f"lluvia_futura_{subcuenca}_semana1"] = en_mitad - en_t
        resultado[f"lluvia_futura_{subcuenca}_resto"] = en_objetivo - en_mitad
    return resultado


def experimento_lluvia_gefs(tabla: pd.DataFrame, niveles: pd.DataFrame,
                            fin_train: str | pd.Timestamp) -> pd.DataFrame:
    """Lluvia PRONOSTICADA por GEFSv12 el día t para t+1..t+h (misma forma que lluvia_futura_perfecta).

    Columna dNN = día t+NN-1 (d01 es el propio día t), así que t+1..t+h son d02..d(h+1). Solo hay reforecast
    2000-2019: se descartan las filas sin pronóstico.
    """
    resultado = tabla.copy()
    gefs = pd.read_csv(RUTA_GEFS, index_col=0, parse_dates=True).reindex(resultado.index)
    horizonte = (resultado["fecha_objetivo"] - resultado.index).dt.days.to_numpy()
    semana = np.minimum(horizonte, 7)
    filas = np.arange(len(resultado))
    for subcuenca in SUBCUENCAS_LLUVIA:
        dias = gefs[[f"{subcuenca}_d{dia:02d}" for dia in range(2, 17)]].to_numpy()
        acumulada = np.concatenate([np.zeros((len(dias), 1)), np.cumsum(dias, axis=1)], axis=1)  # [:, k] = t+1..t+k
        resultado[f"lluvia_gefs_{subcuenca}_semana1"] = acumulada[filas, semana]
        resultado[f"lluvia_gefs_{subcuenca}_resto"] = acumulada[filas, horizonte] - acumulada[filas, semana]
    return resultado.dropna(subset=nombres_variables(resultado))


def experimento_base_desde_gefs(tabla: pd.DataFrame, niveles: pd.DataFrame,
                                fin_train: str | pd.Timestamp) -> pd.DataFrame:
    """Base con las mismas fechas que lluvia_gefs (desde 2000), para compararlos sin el efecto de perder 1981-1999."""
    con_gefs = experimento_lluvia_gefs(tabla, niveles, fin_train)
    return tabla.loc[tabla.index.isin(con_gefs.index)].copy()


def experimento_base_indices_era5(tabla: pd.DataFrame, niveles: pd.DataFrame,
                                  fin_train: str | pd.Timestamp) -> pd.DataFrame:
    """Combina las variables base con los índices climáticos y las variables ERA5-Land."""
    con_indices = experimento_indices(tabla, niveles, fin_train)
    return experimento_era5(con_indices, niveles, fin_train)


def experimento_todo(tabla: pd.DataFrame, niveles: pd.DataFrame,
                     fin_train: str | pd.Timestamp) -> pd.DataFrame:
    """Combina las variables base con índices climáticos, ERA5-Land y caudales GloFAS."""
    con_indices_y_era5 = experimento_base_indices_era5(tabla, niveles, fin_train)
    return experimento_glofas(con_indices_y_era5, niveles, fin_train)


EXPERIMENTOS: dict[str, Callable[[pd.DataFrame, pd.DataFrame, str | pd.Timestamp], pd.DataFrame]] = {
    "base": experimento_base,
    "sin_lluvia": experimento_sin_lluvia,
    "sin_era5": experimento_sin_era5,
    "lluvia_larga": experimento_lluvia_larga,
    "lluvia_anomalia": experimento_lluvia_anomalia,
    "indices": experimento_indices,
    "era5": experimento_era5,
    "glofas": experimento_glofas,
    "guri": experimento_guri,
    "lluvia_futura_perfecta": experimento_lluvia_futura_perfecta,
    "base_desde_guri": experimento_base_desde_guri,
    "lluvia_gefs": experimento_lluvia_gefs,
    "base_desde_gefs": experimento_base_desde_gefs,
    "base_indices_era5": experimento_base_indices_era5,
    "todo": experimento_todo,
}


def acotar_hasta_validacion(niveles: pd.DataFrame, observados: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recorta las series hasta FECHA_FIN_VAL para impedir cualquier uso del periodo de prueba."""
    fin_val = pd.Timestamp(FECHA_FIN_VAL)
    return niveles.loc[:fin_val].copy(), observados.loc[:fin_val].copy()


def filtrar_hasta_fecha_objetivo(tabla: pd.DataFrame, fecha_maxima: pd.Timestamp) -> pd.DataFrame:
    """Filtra filas válidas cuya fecha objetivo no excede `fecha_maxima` ni FECHA_FIN_VAL."""
    limite = min(pd.Timestamp(fecha_maxima), pd.Timestamp(FECHA_FIN_VAL))
    valida = (tabla["fecha_objetivo"] <= limite) & tabla["nivel_objetivo"].notna()
    return tabla.loc[valida].copy()


def escalar_variables(tabla_train: pd.DataFrame, tabla_eval: pd.DataFrame,
                      variables: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ajusta StandardScaler únicamente sobre entrenamiento y transforma entrenamiento y evaluación."""
    escalador = StandardScaler()
    escalador.fit(tabla_train[variables])
    x_train = pd.DataFrame(
        escalador.transform(tabla_train[variables]),
        index=tabla_train.index,
        columns=variables,
    )
    x_eval = pd.DataFrame(
        escalador.transform(tabla_eval[variables]),
        index=tabla_eval.index,
        columns=variables,
    )
    return x_train, x_eval


def calcular_mae_cm(tabla_eval: pd.DataFrame, cambio_predicho: np.ndarray) -> float:
    """Calcula el MAE en centímetros del nivel predicho solo donde `observado` es True."""
    observadas = tabla_eval["observado"].to_numpy(dtype=bool)
    if not observadas.any():
        raise ValueError("El conjunto de evaluación no tiene filas observadas.")
    nivel_predicho = cambio_a_nivel(tabla_eval["nivel_actual"], cambio_predicho)
    real_obs = tabla_eval["nivel_objetivo"].to_numpy(dtype=float)[observadas]
    pred_obs = nivel_predicho[observadas]
    return float(100.0 * mean_absolute_error(real_obs, pred_obs))


def crear_modelo_ridge() -> Ridge:
    """Crea el modelo Ridge con regularización fija alpha=10."""
    return Ridge(alpha=10.0)


def crear_modelo_lightgbm() -> LGBMRegressor:
    """Crea el regresor LightGBM con pérdida L1 y sin parada temprana."""
    return LGBMRegressor(
        objective="l1",
        n_estimators=800,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=SEMILLA,
        n_jobs=-1,
        verbose=-1,
    )


def evaluar_modelos_en_split(tabla_train: pd.DataFrame, tabla_eval: pd.DataFrame,
                             variables: list[str]) -> dict[str, float]:
    """Entrena Ridge y LightGBM en un split dado y devuelve el MAE (cm) por modelo."""
    x_train, x_eval = escalar_variables(tabla_train, tabla_eval, variables)
    y_train = tabla_train["cambio"]

    modelos = {
        "Ridge": crear_modelo_ridge(),
        "LightGBM": crear_modelo_lightgbm(),
    }
    maes = {}
    for nombre_modelo, modelo in modelos.items():
        modelo.fit(x_train, y_train)
        cambio_predicho = modelo.predict(x_eval)
        maes[nombre_modelo] = calcular_mae_cm(tabla_eval, cambio_predicho)
    return maes


def preparar_split_validacion(tabla_base: pd.DataFrame, niveles: pd.DataFrame,
                              funcion_exp: Callable[[pd.DataFrame, pd.DataFrame, str | pd.Timestamp], pd.DataFrame]
                              ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Prepara las tablas de entrenamiento y validación fija (2017-2019) para un experimento."""
    fin_train = pd.Timestamp(FECHA_FIN_TRAIN)
    fin_val = pd.Timestamp(FECHA_FIN_VAL)
    tabla_acotada = filtrar_hasta_fecha_objetivo(tabla_base, fin_val)
    tabla_exp = funcion_exp(tabla_acotada, niveles, fin_train)
    tabla_exp = filtrar_hasta_fecha_objetivo(tabla_exp, fin_val)

    variables = nombres_variables(tabla_exp)
    tabla_train = tabla_exp[tabla_exp["fecha_objetivo"] <= fin_train]
    tabla_eval = tabla_exp[(tabla_exp["fecha_objetivo"] > fin_train) & (tabla_exp["fecha_objetivo"] <= fin_val)]
    return tabla_train, tabla_eval, variables


def preparar_pliegue_bloques(niveles: pd.DataFrame, observados: pd.DataFrame, estacion: str,
                             horizonte: int, anio: int,
                             funcion_exp: Callable[[pd.DataFrame, pd.DataFrame, str | pd.Timestamp], pd.DataFrame],
                             tabla_base: pd.DataFrame | None = None
                             ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Construye entrenamiento (< anio-01-01) y evaluación (anio) reajustando climatologías por pliegue."""
    inicio_eval = pd.Timestamp(f"{anio}-01-01")
    fin_eval = min(pd.Timestamp(f"{anio}-12-31"), pd.Timestamp(FECHA_FIN_VAL))
    fin_train = pd.Timestamp(f"{anio - 1}-12-31")

    niveles_fold = niveles.loc[:fin_eval]
    observados_fold = observados.loc[:fin_eval]

    if tabla_base is None:
        climatologias = ajustar_climatologias(niveles_fold, observados_fold, fin_train=fin_train)
        tabla_fold = construir_tabla(niveles_fold, observados_fold, climatologias, estacion, horizonte)
    else:
        tabla_fold = tabla_base

    tabla_acotada = filtrar_hasta_fecha_objetivo(tabla_fold, fin_eval)
    tabla_exp = funcion_exp(tabla_acotada, niveles_fold, fin_train)
    tabla_exp = filtrar_hasta_fecha_objetivo(tabla_exp, fin_eval)

    variables = nombres_variables(tabla_exp)
    tabla_train = tabla_exp[tabla_exp["fecha_objetivo"] < inicio_eval]
    tabla_eval = tabla_exp[(tabla_exp["fecha_objetivo"] >= inicio_eval) & (tabla_exp["fecha_objetivo"] <= fin_eval)]
    return tabla_train, tabla_eval, variables


def _construir_tablas_validacion(niveles: pd.DataFrame, observados: pd.DataFrame,
                                 horizontes: list[int]) -> dict[tuple[str, int], pd.DataFrame]:
    """Construye las tablas base de validación fija (hasta FECHA_FIN_VAL)."""
    fin_val = pd.Timestamp(FECHA_FIN_VAL)
    climatologias = ajustar_climatologias(niveles, observados, fin_train=FECHA_FIN_TRAIN)
    tablas = {}
    for estacion in ESTACIONES_OBJETIVO:
        for horizonte in horizontes:
            tabla_base = construir_tabla(niveles, observados, climatologias, estacion, horizonte)
            tablas[(estacion, horizonte)] = filtrar_hasta_fecha_objetivo(tabla_base, fin_val)
    return tablas


def _construir_tablas_bloques(niveles: pd.DataFrame, observados: pd.DataFrame,
                              horizontes: list[int]) -> dict[tuple[int, str, int], pd.DataFrame]:
    """Construye las tablas base por pliegue anual (2010-2019) con climatología reajustada."""
    fin_val = pd.Timestamp(FECHA_FIN_VAL)
    tablas = {}
    for anio in ANIOS_BLOQUES:
        fin_eval = min(pd.Timestamp(f"{anio}-12-31"), fin_val)
        fin_train = pd.Timestamp(f"{anio - 1}-12-31")
        niveles_fold = niveles.loc[:fin_eval]
        observados_fold = observados.loc[:fin_eval]
        climatologias_fold = ajustar_climatologias(niveles_fold, observados_fold, fin_train=fin_train)
        for estacion in ESTACIONES_OBJETIVO:
            for horizonte in horizontes:
                tabla_fold = construir_tabla(niveles_fold, observados_fold, climatologias_fold, estacion, horizonte)
                tablas[(anio, estacion, horizonte)] = filtrar_hasta_fecha_objetivo(tabla_fold, fin_eval)
    return tablas


def ejecutar_experimentos(niveles: pd.DataFrame, observados: pd.DataFrame,
                          nombres_experimentos: list[str], horizontes: list[int],
                          esquema: str) -> list[dict]:
    """Ejecuta los experimentos solicitados bajo los esquemas indicados sin tocar el periodo de prueba."""
    niveles_acotados, observados_acotados = acotar_hasta_validacion(niveles, observados)
    usar_validacion = esquema in ("validacion", "ambos")
    usar_bloques = esquema in ("bloques", "ambos")

    tablas_val_base = {}
    if usar_validacion:
        tablas_val_base = _construir_tablas_validacion(niveles_acotados, observados_acotados, horizontes)

    tablas_bloques_base = {}
    if usar_bloques:
        tablas_bloques_base = _construir_tablas_bloques(niveles_acotados, observados_acotados, horizontes)

    resultados = []
    for nombre_exp in nombres_experimentos:
        funcion_exp = EXPERIMENTOS[nombre_exp]
        for estacion in ESTACIONES_OBJETIVO:
            for horizonte in horizontes:
                maes_val = {}
                if usar_validacion:
                    tabla_train, tabla_eval, variables = preparar_split_validacion(
                        tablas_val_base[(estacion, horizonte)], niveles_acotados, funcion_exp
                    )
                    maes_val = evaluar_modelos_en_split(tabla_train, tabla_eval, variables)

                maes_bloques = {modelo: {} for modelo in NOMBRES_MODELOS}
                if usar_bloques:
                    for anio in ANIOS_BLOQUES:
                        tabla_base = tablas_bloques_base[(anio, estacion, horizonte)]
                        tabla_train, tabla_eval, variables = preparar_pliegue_bloques(
                            niveles_acotados,
                            observados_acotados,
                            estacion,
                            horizonte,
                            anio,
                            funcion_exp,
                            tabla_base=tabla_base,
                        )
                        maes_fold = evaluar_modelos_en_split(tabla_train, tabla_eval, variables)
                        for nombre_modelo, mae_valor in maes_fold.items():
                            maes_bloques[nombre_modelo][str(anio)] = mae_valor

                for nombre_modelo in NOMBRES_MODELOS:
                    mae_val = maes_val[nombre_modelo] if usar_validacion else None
                    bloques_por_anio = maes_bloques[nombre_modelo] if usar_bloques else {}
                    mae_bloques_media = None
                    if usar_bloques:
                        mae_bloques_media = float(np.mean(list(bloques_por_anio.values())))
                    resultados.append({
                        "experimento": nombre_exp,
                        "estacion": estacion,
                        "horizonte": horizonte,
                        "modelo": nombre_modelo,
                        "mae_validacion_cm": mae_val,
                        "mae_bloques_cm": mae_bloques_media,
                        "bloques_por_anio_cm": bloques_por_anio,
                    })

    return resultados


def formatear_valor_mae(valor: float | None) -> str:
    """Formatea un valor de MAE en centímetros para impresión tabular."""
    if valor is None:
        return "-"
    return f"{valor:.2f}"


def imprimir_tabla_resultados(resultados: list[dict]) -> None:
    """Imprime en consola la tabla resumen de resultados en centímetros."""
    encabezados = ["experimento", "estacion", "horizonte", "modelo", "MAE validacion", "MAE bloques"]
    filas = []
    for fila in resultados:
        filas.append([
            str(fila["experimento"]),
            str(fila["estacion"]),
            str(fila["horizonte"]),
            str(fila["modelo"]),
            formatear_valor_mae(fila["mae_validacion_cm"]),
            formatear_valor_mae(fila["mae_bloques_cm"]),
        ])

    anchos = [len(col) for col in encabezados]
    for fila in filas:
        for indice, celda in enumerate(fila):
            if len(celda) > anchos[indice]:
                anchos[indice] = len(celda)

    linea_encabezado = " | ".join(col.ljust(anchos[i]) for i, col in enumerate(encabezados))
    separador = "-+-".join("-" * ancho for ancho in anchos)
    print(linea_encabezado)
    print(separador)
    for fila in filas:
        print(" | ".join(celda.ljust(anchos[i]) for i, celda in enumerate(fila)))


def guardar_resultados(resultados: list[dict], nombres_experimentos: list[str],
                       horizontes: list[int], esquema: str,
                       carpeta_salida: Path = CARPETA_EXPERIMENTOS) -> Path:
    """Guarda el JSON detallado de la corrida y añade el resumen a historial.csv."""
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    ahora = datetime.now()
    marca_archivo = ahora.strftime("%Y%m%d_%H%M%S")
    fecha_iso = ahora.isoformat(timespec="seconds")

    ruta_json = carpeta_salida / f"{marca_archivo}.json"
    contenido_json = {
        "fecha_ejecucion": fecha_iso,
        "esquema": esquema,
        "horizontes": horizontes,
        "experimentos": nombres_experimentos,
        "semilla": SEMILLA,
        "resultados": resultados,
    }
    with open(ruta_json, "w", encoding="utf-8") as archivo:
        json.dump(contenido_json, archivo, indent=2, ensure_ascii=False)

    filas_csv = []
    for fila in resultados:
        filas_csv.append({
            "fecha_ejecucion": fecha_iso,
            "experimento": fila["experimento"],
            "estacion": fila["estacion"],
            "horizonte": fila["horizonte"],
            "modelo": fila["modelo"],
            "mae_validacion_cm": round(fila["mae_validacion_cm"], 4) if fila["mae_validacion_cm"] is not None else np.nan,
            "mae_bloques_cm": round(fila["mae_bloques_cm"], 4) if fila["mae_bloques_cm"] is not None else np.nan,
        })

    tabla_historial = pd.DataFrame(filas_csv)
    ruta_historial = carpeta_salida / RUTA_HISTORIAL.name
    escribir_encabezado = not ruta_historial.exists() or ruta_historial.stat().st_size == 0
    tabla_historial.to_csv(ruta_historial, mode="a", header=escribir_encabezado, index=False)
    return ruta_json


def parsear_argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    """Parsea los argumentos de línea de comandos del banco de experimentos."""
    parser = argparse.ArgumentParser(description="Banco rápido de experimentos de variables para el río Orinoco.")
    parser.add_argument(
        "--experimentos",
        nargs="+",
        choices=list(EXPERIMENTOS.keys()),
        default=list(EXPERIMENTOS.keys()),
        help="Lista de experimentos a ejecutar.",
    )
    parser.add_argument(
        "--esquema",
        choices=["validacion", "bloques", "ambos"],
        default="ambos",
        help="Esquema de evaluación a utilizar.",
    )
    parser.add_argument(
        "--horizontes",
        nargs="+",
        type=int,
        default=[7, 14],
        help="Horizontes de pronóstico en días.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Punto de entrada principal del banco de experimentos."""
    args = parsear_argumentos(argv)
    niveles, observados = cargar_datos()
    niveles, observados = acotar_hasta_validacion(niveles, observados)

    resultados = ejecutar_experimentos(
        niveles=niveles,
        observados=observados,
        nombres_experimentos=args.experimentos,
        horizontes=args.horizontes,
        esquema=args.esquema,
    )
    imprimir_tabla_resultados(resultados)
    ruta_json = guardar_resultados(resultados, args.experimentos, args.horizontes, args.esquema)
    print(f"\nResultados guardados en: {ruta_json}")


if __name__ == "__main__":
    main()
