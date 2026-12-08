from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.configuracion import (
    ARMONICOS_CALENDARIO, ARMONICOS_CLIMATOLOGIA, CAMBIOS_DE_REFERENCIA, CARPETA_ESCALADORES, ESTACIONES,
    FECHA_FIN_TRAIN, FECHA_FIN_VAL, INICIO_DATOS, MAXIMO_HUECO_INTERPOLADO, REZAGOS, RUTA_DATOS, RUTA_LLUVIA_PRELIM,
    RUTA_ERA5, RUTA_LLUVIA, RUTAS_GEFS, SUBCUENCAS_LLUVIA, VECINAS_CONTROL, VENTANA_ERA5_CAMBIO_SWVL3,
    VENTANA_ERA5_EVAPORACION, VENTANAS_ERA5_ESCORRENTIA, VENTANAS_LLUVIA, VENTANAS_MEDIA_MOVIL,
    VENTANAS_TENDENCIA,
)

COLUMNAS_META = ["fecha_objetivo", "nivel_actual", "nivel_objetivo", "cambio", "observado"]
MAXIMO_RELLENO_ERA5 = 10


def leer_serie(ruta=RUTA_DATOS, inicio=INICIO_DATOS) -> pd.DataFrame:
    """Niveles diarios reales (m) desde `inicio`: una fila por día, NaN donde no hay dato."""
    tabla = pd.read_csv(ruta, index_col="Fecha", parse_dates=True).sort_index()
    tabla = tabla.asfreq("D").loc[inicio:]
    tabla = tabla.loc[:tabla.last_valid_index()]
    return tabla[ESTACIONES]


def leer_excel(ruta, hoja, columnas) -> pd.DataFrame:
    """Lee un Excel ancho con columna Fecha (se usa con los datos simulados de las pruebas)."""
    tabla = pd.read_excel(ruta, sheet_name=hoja, usecols=["Fecha"] + list(columnas))
    tabla = tabla.rename(columns=columnas)
    tabla["Fecha"] = pd.to_datetime(tabla["Fecha"])
    tabla = tabla.set_index("Fecha")
    tabla = tabla.sort_index()

    fechas_repetidas = tabla.index.duplicated(keep="first")
    tabla = tabla[~fechas_repetidas]
    tabla = tabla.asfreq("D")
    tabla = tabla.loc[:tabla.last_valid_index()]
    return tabla[ESTACIONES]


def leer_lluvia(fechas: pd.DatetimeIndex) -> pd.DataFrame:
    """Lluvia diaria (mm) por subcuenca, alineada a las fechas de los niveles: CHIRPS definitivo (descargar_lluvia_gee.py)
    y, para los días que aún no publica, el preliminar escalado (descargar_chirps_prelim.py)."""
    definitiva = pd.read_csv(RUTA_LLUVIA, index_col="Fecha", parse_dates=True)
    preliminar = pd.read_csv(RUTA_LLUVIA_PRELIM, index_col="Fecha", parse_dates=True)
    lluvia = pd.concat([definitiva, preliminar.loc[preliminar.index > definitiva.index.max()]])
    return lluvia[SUBCUENCAS_LLUVIA].reindex(fechas)


def leer_gefs(fechas: pd.DatetimeIndex) -> pd.DataFrame:
    """Lluvia pronosticada por GEFS emitida cada día (reforecast + operativo), alineada a las fechas pedidas."""
    gefs = pd.concat([pd.read_csv(ruta, index_col="Fecha_emision", parse_dates=True) for ruta in RUTAS_GEFS])
    gefs = gefs[~gefs.index.duplicated(keep="first")]
    return gefs.reindex(fechas)


def leer_era5(ruta: Path | str | None = None) -> pd.DataFrame:
    """Lee el CSV diario de ERA5-Land por subcuenca normalizado a frecuencia diaria."""
    ruta_archivo = Path(RUTA_ERA5 if ruta is None else ruta)
    if not ruta_archivo.exists():
        raise FileNotFoundError(f"No se encontró el archivo ERA5-Land requerido: {ruta_archivo}")
    datos = pd.read_csv(ruta_archivo, index_col="Fecha", parse_dates=["Fecha"])
    datos = datos.sort_index()
    duplicadas = datos.index.duplicated(keep="first")
    if duplicadas.any():
        datos = datos.loc[~duplicadas]
    return datos.asfreq("D")


def construir_variables_era5(datos_diarios: pd.DataFrame) -> pd.DataFrame:
    """Calcula variables de suelo, escorrentía y evaporación ERA5-Land sin usar datos futuros."""
    caracteristicas = {}
    for subcuenca in SUBCUENCAS_LLUVIA:
        swvl2 = datos_diarios[f"{subcuenca}_swvl2"]
        swvl3 = datos_diarios[f"{subcuenca}_swvl3"]
        swvl4 = datos_diarios[f"{subcuenca}_swvl4"]
        escorrentia = datos_diarios[f"{subcuenca}_escorrentia"]
        evaporacion = datos_diarios[f"{subcuenca}_evaporacion"]

        caracteristicas[f"era5_{subcuenca}_swvl2"] = swvl2
        caracteristicas[f"era5_{subcuenca}_swvl3"] = swvl3
        caracteristicas[f"era5_{subcuenca}_swvl4"] = swvl4
        caracteristicas[f"era5_{subcuenca}_swvl3_cambio_{VENTANA_ERA5_CAMBIO_SWVL3}"] = (
            swvl3 - swvl3.shift(VENTANA_ERA5_CAMBIO_SWVL3)
        )
        for ventana in VENTANAS_ERA5_ESCORRENTIA:
            caracteristicas[f"era5_{subcuenca}_escorrentia_suma_{ventana}"] = (
                escorrentia.rolling(ventana).sum()
            )
        caracteristicas[f"era5_{subcuenca}_evaporacion_suma_{VENTANA_ERA5_EVAPORACION}"] = (
            evaporacion.rolling(VENTANA_ERA5_EVAPORACION).sum()
        )
    return pd.DataFrame(caracteristicas, index=datos_diarios.index)


def alinear_era5_a_fechas(variables_era5: pd.DataFrame, fechas: pd.DatetimeIndex) -> pd.DataFrame:
    """Alinea variables ERA5-Land al día t (sin datos futuros) y propaga hasta 10 días tras el último dato."""
    if len(fechas) == 0 or variables_era5.empty:
        return variables_era5.reindex(fechas)
    ultima_fecha_era5 = variables_era5.index.max()
    if fechas.max() > ultima_fecha_era5:
        rango_extendido = pd.date_range(variables_era5.index.min(), fechas.max(), freq="D")
        variables_era5 = variables_era5.reindex(rango_extendido)
        # ERA5-Land se publica con varios días de rezago; propagar hasta 10 días permite el pronóstico operativo.
        mascara_extension = variables_era5.index >= ultima_fecha_era5
        variables_era5.loc[mascara_extension] = variables_era5.loc[mascara_extension].ffill(limit=MAXIMO_RELLENO_ERA5)
    return variables_era5.reindex(fechas)


def detectar_cambios_de_referencia(niveles: pd.DataFrame, estacion: str, vecina: str, desfase: int,
                                   ventana: int = 15, umbral: float = 0.5,
                                   maximo_hueco_dias: int = 7, veces_lo_normal: float = 5.0) -> pd.DataFrame:
    serie = niveles[estacion]
    referencia = niveles[vecina].shift(-desfase)

    ambos_observados = serie.notna() & referencia.notna()
    pendiente, intercepto = np.polyfit(referencia[ambos_observados], serie[ambos_observados], 1)
    residuo = serie - (intercepto + pendiente * referencia)
    residuo = residuo[ambos_observados]

    salto_diario = residuo.diff()
    dias_desde_anterior = residuo.index.to_series().diff().dt.days
    mediana_antes = residuo.rolling(ventana).median().shift(1)
    mediana_despues = residuo.iloc[::-1].rolling(ventana).median().iloc[::-1]
    salto_sostenido = mediana_despues - mediana_antes

    sin_hueco_largo = dias_desde_anterior <= maximo_hueco_dias

    salto_diario_habitual = salto_diario.abs().rolling(2 * ventana + 1, center=True, min_periods=ventana).median()
    es_aislado = salto_diario.abs() > veces_lo_normal * salto_diario_habitual * dias_desde_anterior

    es_salto = (salto_diario.abs() > umbral) & (salto_sostenido.abs() > umbral) & es_aislado & sin_hueco_largo
    filas = []
    for fecha in residuo.index[es_salto.to_numpy()]:
        filas.append({"Estacion": estacion, "Fecha": fecha, "Salto": round(float(salto_sostenido[fecha]), 2)})
    detectados = pd.DataFrame(filas, columns=["Estacion", "Fecha", "Salto"])
    detectados["Fecha"] = pd.to_datetime(detectados["Fecha"])
    return detectados


def revisar_calidad(niveles: pd.DataFrame, tolerancia_dias: int = 7) -> pd.DataFrame:
    filas = []
    for estacion in ESTACIONES:
        detecciones_por_vecina = []
        for vecina, desfase in VECINAS_CONTROL[estacion]:
            detectados = detectar_cambios_de_referencia(niveles, estacion, vecina, desfase)
            detectados["Vecina"] = vecina
            detecciones_por_vecina.append(detectados)

        for detectados in detecciones_por_vecina:
            for _, fila in detectados.iterrows():
                confirmado = True
                for otras in detecciones_por_vecina:
                    distancia_dias = (otras["Fecha"] - fila["Fecha"]).abs().dt.days
                    if not (distancia_dias <= tolerancia_dias).any():
                        confirmado = False
                filas.append({
                    "Estacion": estacion,
                    "Vecina": fila["Vecina"],
                    "Fecha": fila["Fecha"],
                    "Salto": fila["Salto"],
                    "Confirmado": confirmado,
                })
    return pd.DataFrame(filas, columns=["Estacion", "Vecina", "Fecha", "Salto", "Confirmado"])


def corregir_cambios_de_referencia(niveles: pd.DataFrame, cambios: list) -> pd.DataFrame:
    corregidos = niveles.copy()
    for estacion, fecha, salto in cambios:
        antes = corregidos.index < pd.Timestamp(fecha)
        corregidos.loc[antes, estacion] = corregidos.loc[antes, estacion] + salto
    return corregidos


def imputar_huecos(niveles: pd.DataFrame) -> tuple:
    """Interpola los huecos cortos; los de más de MAXIMO_HUECO_INTERPOLADO días se dejan en NaN."""
    observados = niveles.notna()
    imputados = niveles.copy()
    for estacion in niveles.columns:
        serie = niveles[estacion]
        vacio = serie.isna()
        largo_del_hueco = vacio.groupby((~vacio).cumsum()).transform("sum")
        interpolada = serie.interpolate(method="time", limit_area="inside")
        imputados[estacion] = interpolada.where(~(vacio & (largo_del_hueco > MAXIMO_HUECO_INTERPOLADO)))
    return imputados, observados


def cargar_datos(ruta=RUTA_DATOS, inicio=INICIO_DATOS) -> tuple:
    crudos = leer_serie(ruta, inicio)
    corregidos = corregir_cambios_de_referencia(crudos, CAMBIOS_DE_REFERENCIA)
    niveles, observados = imputar_huecos(corregidos)
    return niveles, observados


def inicio_bloque_continuo(niveles: pd.DataFrame) -> pd.Timestamp:
    """Primer día desde el que las cuatro estaciones no tienen huecos en entrenamiento (los modelos de serie continua
    parten de aquí). Los huecos de prueba (Ciudad Bolívar 2025-2026 sin publicar) no cuentan: esos días se descartan."""
    hasta_train = niveles.loc[:FECHA_FIN_TRAIN]
    con_hueco = hasta_train.index[hasta_train.isna().any(axis=1)]
    if len(con_hueco) == 0:
        return niveles.index[0]
    return con_hueco[-1] + pd.Timedelta(days=1)


def variables_calendario(fechas: pd.DatetimeIndex, armonicos: int) -> pd.DataFrame:
    dia = fechas.dayofyear.to_numpy()
    dias_del_anio = np.where(fechas.is_leap_year, 366, 365)
    calendario = pd.DataFrame(index=fechas)
    for k in range(1, armonicos + 1):
        angulo = 2 * np.pi * k * dia / dias_del_anio
        calendario["sen_" + str(k)] = np.sin(angulo)
        calendario["cos_" + str(k)] = np.cos(angulo)
    return calendario


def ajustar_climatologia(serie: pd.Series, observados: pd.Series, armonicos: int = ARMONICOS_CLIMATOLOGIA,
                         fin_train: str | pd.Timestamp = FECHA_FIN_TRAIN) -> np.ndarray:
    """Ajusta los coeficientes armónicos de la climatología usando solo datos observados hasta `fin_train`."""
    en_train = serie.index <= pd.Timestamp(fin_train)
    usar = en_train & observados.to_numpy()
    matriz = variables_calendario(serie.index[usar], armonicos).to_numpy()
    matriz = np.column_stack([np.ones(len(matriz)), matriz])
    coeficientes, _, _, _ = np.linalg.lstsq(matriz, serie.to_numpy()[usar], rcond=None)
    return coeficientes


def evaluar_climatologia(coeficientes: np.ndarray, fechas: pd.DatetimeIndex) -> np.ndarray:
    armonicos = (len(coeficientes) - 1) // 2
    matriz = variables_calendario(fechas, armonicos).to_numpy()
    matriz = np.column_stack([np.ones(len(matriz)), matriz])
    return np.dot(matriz, coeficientes)


def ajustar_climatologias(niveles: pd.DataFrame, observados: pd.DataFrame,
                          fin_train: str | pd.Timestamp = FECHA_FIN_TRAIN) -> dict:
    """Ajusta la climatología armónica de todas las estaciones usando solo datos hasta `fin_train`."""
    climatologias = {}
    for estacion in ESTACIONES:
        climatologias[estacion] = ajustar_climatologia(niveles[estacion], observados[estacion], fin_train=fin_train)
    return climatologias


def construir_tabla(niveles: pd.DataFrame, observados: pd.DataFrame, climatologias: dict,
                    estacion_objetivo: str, horizonte: int) -> pd.DataFrame:
    fechas = niveles.index
    fechas_objetivo = fechas + pd.Timedelta(days=horizonte)
    tabla = {}  # se arma como dict y se convierte una vez al final (evita fragmentar el DataFrame)

    calendario = variables_calendario(fechas_objetivo, ARMONICOS_CALENDARIO)
    for columna in calendario.columns:
        tabla["calendario_" + columna] = calendario[columna].to_numpy()
    coeficientes_objetivo = climatologias[estacion_objetivo]
    climatologia_hoy = evaluar_climatologia(coeficientes_objetivo, fechas)
    climatologia_futura = evaluar_climatologia(coeficientes_objetivo, fechas_objetivo)
    tabla["climatologia_cambio_esperado"] = climatologia_futura - climatologia_hoy

    for estacion in ESTACIONES:
        serie = niveles[estacion]
        for rezago in REZAGOS:
            tabla[estacion + "_rezago_" + str(rezago)] = serie.shift(rezago)
        for ventana in VENTANAS_TENDENCIA:
            tabla[estacion + "_tendencia_" + str(ventana)] = serie - serie.shift(ventana)
        for ventana in VENTANAS_MEDIA_MOVIL:
            tabla[estacion + "_media_" + str(ventana)] = serie.rolling(ventana).mean()
        climatologia_estacion = evaluar_climatologia(climatologias[estacion], fechas)
        tabla[estacion + "_anomalia"] = serie - climatologia_estacion

    # Lluvia acumulada hasta el día t (solo pasado, sin fuga de información)
    lluvia = leer_lluvia(fechas)
    for subcuenca in SUBCUENCAS_LLUVIA:
        for ventana in VENTANAS_LLUVIA:
            tabla["lluvia_" + subcuenca + "_suma_" + str(ventana)] = lluvia[subcuenca].rolling(ventana).sum()

    # Suelo, escorrentía y evaporación ERA5-Land alineadas al día t o anterior
    variables_era5 = construir_variables_era5(leer_era5())
    era5_alineado = alinear_era5_a_fechas(variables_era5, fechas)
    for columna in era5_alineado.columns:
        tabla[columna] = era5_alineado[columna]

    # Lluvia PRONOSTICADA por GEFS el día t para t+1..t+h (columna dNN = día t+NN-1): primera semana y resto
    gefs = leer_gefs(fechas)
    semana = min(horizonte, 7)
    for subcuenca in SUBCUENCAS_LLUVIA:
        columnas_semana = [subcuenca + "_d" + str(dia).zfill(2) for dia in range(2, semana + 2)]
        tabla["lluvia_gefs_" + subcuenca + "_semana1"] = gefs[columnas_semana].sum(axis=1, min_count=semana)
        if horizonte > semana:
            columnas_resto = [subcuenca + "_d" + str(dia).zfill(2) for dia in range(semana + 2, horizonte + 2)]
            tabla["lluvia_gefs_" + subcuenca + "_resto"] = gefs[columnas_resto].sum(axis=1, min_count=horizonte - semana)

    serie_objetivo = niveles[estacion_objetivo]
    observado_objetivo = observados[estacion_objetivo]
    tabla["fecha_objetivo"] = fechas_objetivo.to_numpy()
    tabla["nivel_actual"] = serie_objetivo
    tabla["nivel_objetivo"] = serie_objetivo.shift(-horizonte)
    tabla["cambio"] = tabla["nivel_objetivo"] - tabla["nivel_actual"]
    tabla["observado"] = observado_objetivo & observado_objetivo.shift(-horizonte, fill_value=False)

    tabla = pd.DataFrame(tabla, index=fechas)
    tabla = tabla.dropna(subset=nombres_variables(tabla))
    return tabla


def nombres_variables(tabla: pd.DataFrame) -> list:
    variables = []
    for columna in tabla.columns:
        if columna not in COLUMNAS_META:
            variables.append(columna)
    return variables


def grupos_de_variables(variables: list, estacion_objetivo: str) -> dict:
    """Agrupa las variables explicativas por fuente para el análisis de contribución."""
    grupos = {"ciclicas": [], "propias": [], "otras_estaciones": [], "lluvia": [], "lluvia_pronosticada": [],
              "suelo": []}
    for variable in variables:
        if variable.startswith("calendario_") or variable.startswith("climatologia_"):
            grupos["ciclicas"].append(variable)
        elif variable.startswith("lluvia_gefs_"):
            grupos["lluvia_pronosticada"].append(variable)
        elif variable.startswith("lluvia_"):
            grupos["lluvia"].append(variable)
        elif variable.startswith("era5_"):
            grupos["suelo"].append(variable)
        elif variable.startswith(estacion_objetivo + "_"):
            grupos["propias"].append(variable)
        else:
            grupos["otras_estaciones"].append(variable)
    return grupos


def dividir_por_fecha(tabla: pd.DataFrame) -> tuple:
    fin_train = pd.Timestamp(FECHA_FIN_TRAIN)
    fin_val = pd.Timestamp(FECHA_FIN_VAL)
    fecha_objetivo = tabla["fecha_objetivo"]

    tabla_train = tabla[fecha_objetivo <= fin_train]
    tabla_val = tabla[(fecha_objetivo > fin_train) & (fecha_objetivo <= fin_val)]
    tabla_test = tabla[fecha_objetivo > fin_val]
    return tabla_train, tabla_val, tabla_test


def preparar_datos(niveles: pd.DataFrame, observados: pd.DataFrame, estacion_objetivo: str,
                   horizonte: int) -> dict:
    climatologias = ajustar_climatologias(niveles, observados)
    tabla = construir_tabla(niveles, observados, climatologias, estacion_objetivo, horizonte)
    variables = nombres_variables(tabla)
    # El pronóstico operativo son los días cuyo objetivo cae después del último dato; los que apuntan a un hueco se descartan
    tabla_futuro = tabla[tabla["fecha_objetivo"] > niveles.index.max()]
    tabla_train, tabla_val, tabla_test = dividir_por_fecha(tabla[tabla["nivel_objetivo"].notna()])

    escalador = StandardScaler()
    escalador.fit(tabla_train[variables])
    CARPETA_ESCALADORES.mkdir(parents=True, exist_ok=True)
    nombre_archivo = estacion_objetivo + "_h" + str(horizonte) + "_zscore.joblib"
    joblib.dump(escalador, CARPETA_ESCALADORES / nombre_archivo)

    datos = {
        "estacion": estacion_objetivo,
        "horizonte": horizonte,
        "variables": variables,
        "climatologias": climatologias,
        "escalador": escalador,
        "tabla_train": tabla_train,
        "tabla_val": tabla_val,
        "tabla_test": tabla_test,
        "tabla_futuro": tabla_futuro,
    }
    conjuntos = [("train", tabla_train), ("val", tabla_val), ("test", tabla_test), ("futuro", tabla_futuro)]
    for nombre, tabla_conjunto in conjuntos:
        valores_escalados = escalador.transform(tabla_conjunto[variables])
        datos["x_" + nombre] = pd.DataFrame(valores_escalados, index=tabla_conjunto.index, columns=variables)
        datos["y_" + nombre] = tabla_conjunto["cambio"]
    return datos


def preparar_ventanas(niveles: pd.DataFrame, observados: pd.DataFrame, estacion_objetivo: str,
                      longitud_ventana: int, maximo_horizonte: int) -> dict:
    fin_train = pd.Timestamp(FECHA_FIN_TRAIN)
    fin_val = pd.Timestamp(FECHA_FIN_VAL)
    climatologias = ajustar_climatologias(niveles, observados)
    dia_en_train = niveles.index <= fin_train

    canales = pd.DataFrame(index=niveles.index)
    for estacion in ESTACIONES:
        canales[estacion + "_nivel"] = niveles[estacion]
        climatologia = evaluar_climatologia(climatologias[estacion], niveles.index)
        canales[estacion + "_anomalia"] = niveles[estacion] - climatologia
    calendario = variables_calendario(niveles.index, 1)
    canales["sen_1"] = calendario["sen_1"]
    canales["cos_1"] = calendario["cos_1"]

    escalador_canales = StandardScaler()
    escalador_canales.fit(canales[dia_en_train])
    canales_escalados = escalador_canales.transform(canales).astype(np.float32)

    ventanas = np.lib.stride_tricks.sliding_window_view(canales_escalados, longitud_ventana, axis=0)
    ventanas = np.ascontiguousarray(ventanas.transpose(0, 2, 1))
    origenes = niveles.index[longitud_ventana - 1:]

    serie_objetivo = niveles[estacion_objetivo]
    cambios = pd.DataFrame(index=niveles.index)
    for paso in range(1, maximo_horizonte + 1):
        cambios[paso] = serie_objetivo.shift(-paso) - serie_objetivo
    cambios = cambios.loc[origenes].to_numpy()

    fecha_mas_lejana = origenes + pd.Timedelta(days=maximo_horizonte)
    fecha_mas_cercana = origenes + pd.Timedelta(days=1)
    # Las ventanas o los objetivos que tocan un hueco (NaN) no se usan para entrenar ni validar
    completa = ~np.isnan(ventanas).any(axis=(1, 2)) & ~np.isnan(cambios).any(axis=1)
    en_train = np.asarray(fecha_mas_lejana <= fin_train) & completa
    en_val = np.asarray((fecha_mas_cercana > fin_train) & (fecha_mas_lejana <= fin_val)) & completa
    # [JUSTIFICACIÓN]: para predecir (prueba y futuro) los huecos dentro de la ventana se rellenan con el último
    # valor observado (solo información pasada); si no, la red devuelve NaN en los días con huecos cercanos.
    canales_rellenos = escalador_canales.transform(canales.ffill()).astype(np.float32)
    ventanas = np.lib.stride_tricks.sliding_window_view(canales_rellenos, longitud_ventana, axis=0)
    ventanas = np.ascontiguousarray(ventanas.transpose(0, 2, 1))

    escalador_objetivo = StandardScaler()
    escalador_objetivo.fit(cambios[en_train])
    cambios_escalados = escalador_objetivo.transform(cambios).astype(np.float32)

    datos = {
        "ventanas": ventanas,
        "origenes": origenes,
        "cambios_escalados": cambios_escalados,
        "escalador_objetivo": escalador_objetivo,
        "escalador_canales": escalador_canales,
        "en_train": en_train,
        "en_val": en_val,
        "canales": list(canales.columns),
    }
    return datos


def cambio_a_nivel(nivel_actual, cambio_predicho) -> np.ndarray:
    return np.asarray(nivel_actual, dtype=float) + np.asarray(cambio_predicho, dtype=float)
