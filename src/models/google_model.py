import logging

import numpy as np
import pandas as pd
from prophet import Prophet
from timesfm import ForecastConfig
from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch

from src.configuracion import ESTACIONES, ESTACIONES_OBJETIVO, HORIZONTE_MAXIMO, HORIZONTES
from src.evaluate import armar_predicciones, evaluar_y_guardar
from src.preprocessing import cargar_datos, preparar_datos

registro_cmdstanpy = logging.getLogger("cmdstanpy")
registro_cmdstanpy.addHandler(logging.NullHandler())
registro_cmdstanpy.setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

REGRESORES_PROPHET = []
for _estacion in ESTACIONES:
    REGRESORES_PROPHET.append(_estacion + "_rezago_0")
    REGRESORES_PROPHET.append(_estacion + "_tendencia_7")

LONGITUD_CONTEXTO_TIMESFM = 128
MAXIMO_HORIZONTE_TIMESFM = HORIZONTE_MAXIMO
REPOSITORIO_TIMESFM = "google/timesfm-2.5-200m-pytorch"


def tabla_prophet(tabla: pd.DataFrame) -> pd.DataFrame:
    """Convierte una tabla de preparar_datos al formato requerido por Prophet (ds, y + regresores)."""
    formato = pd.DataFrame()
    formato["ds"] = pd.to_datetime(tabla["fecha_objetivo"]).to_numpy()
    formato["y"] = tabla["nivel_objetivo"].to_numpy()
    for regresor in REGRESORES_PROPHET:
        formato[regresor] = tabla[regresor].to_numpy()
    return formato


def ejecutar_prophet(niveles: pd.DataFrame, observados: pd.DataFrame, estacion: str) -> dict:
    """Entrena y evalúa Prophet con regresores aguas arriba para una estación en todos los horizontes.

    Returns:
        Métricas de prueba por horizonte (ver evaluar_y_guardar).
    """
    predicciones_val = []
    predicciones_test = []
    for horizonte in HORIZONTES:
        # === Preparación de datos ===
        datos = preparar_datos(niveles, observados, estacion, horizonte)
        entrenamiento = tabla_prophet(datos["tabla_train"])

        # === Definición del modelo ===
        modelo = Prophet(
            growth="flat",
            yearly_seasonality=10,
            weekly_seasonality=False,
            daily_seasonality=False,
        )
        for regresor in REGRESORES_PROPHET:
            modelo.add_regressor(regresor)

        # === Entrenamiento ===
        # [JUSTIFICACIÓN]: se entrena exclusivamente con datos de train (hasta FECHA_FIN_TRAIN); no usa validación para ajustar hiperparámetros, por lo que no se reentrena.
        modelo.fit(entrenamiento)

        # === Evaluación ===
        for conjunto in ["val", "test", "futuro"]:
            tabla = datos["tabla_" + conjunto]
            prediccion = modelo.predict(tabla_prophet(tabla).drop(columns=["y"]))
            nivel_predicho = prediccion["yhat"].to_numpy()
            resultado = armar_predicciones(tabla, nivel_predicho, estacion, "Prophet", horizonte)
            if conjunto == "val":
                predicciones_val.append(resultado)
            else:
                predicciones_test.append(resultado)

    return evaluar_y_guardar(
        estacion,
        "Prophet",
        pd.concat(predicciones_val),
        pd.concat(predicciones_test),
    )


def ejecutar_timesfm(niveles: pd.DataFrame, observados: pd.DataFrame, estacion: str) -> dict:
    """Ejecuta inferencia zero-shot con Google TimesFM para una estación en todos los horizontes.

    Returns:
        Métricas de prueba por horizonte (ver evaluar_y_guardar).
    """
    tablas_por_horizonte = {}
    dias_emision_unicos = set()
    for horizonte in HORIZONTES:
        datos = preparar_datos(niveles, observados, estacion, horizonte)
        tablas_por_horizonte[horizonte] = datos
        dias_emision_unicos.update(datos["tabla_val"].index)
        dias_emision_unicos.update(datos["tabla_test"].index)
        dias_emision_unicos.update(datos["tabla_futuro"].index)

    dias_emision_ordenados = sorted(dias_emision_unicos)
    ventanas_contexto = []
    for dia in dias_emision_ordenados:
        posicion = niveles.index.get_loc(dia)
        inicio = max(0, posicion - LONGITUD_CONTEXTO_TIMESFM + 1)
        serie_contexto = niveles[estacion].iloc[inicio:posicion + 1].to_numpy(dtype=np.float32)
        ventanas_contexto.append(serie_contexto)

    # TimesFM es un modelo fundacional zero-shot preentrenado: no se entrena ni se reentrena con validación.
    modelo = obtener_modelo_timesfm()
    pronosticos_matriz, _ = modelo.forecast(horizon=MAXIMO_HORIZONTE_TIMESFM, inputs=ventanas_contexto)
    pronosticos_df = pd.DataFrame(
        pronosticos_matriz,
        index=dias_emision_ordenados,
        columns=range(1, MAXIMO_HORIZONTE_TIMESFM + 1),
    )

    predicciones_val = []
    predicciones_test = []
    for horizonte in HORIZONTES:
        datos = tablas_por_horizonte[horizonte]
        for conjunto in ["val", "test", "futuro"]:
            tabla = datos["tabla_" + conjunto]
            nivel_predicho = pronosticos_df.loc[tabla.index, horizonte].to_numpy()
            resultado = armar_predicciones(tabla, nivel_predicho, estacion, "TimesFM", horizonte)
            if conjunto == "val":
                predicciones_val.append(resultado)
            else:
                predicciones_test.append(resultado)

    return evaluar_y_guardar(
        estacion,
        "TimesFM",
        pd.concat(predicciones_val),
        pd.concat(predicciones_test),
    )


_MODELO_TIMESFM_CACHE = None


def obtener_modelo_timesfm(horizonte_maximo: int = MAXIMO_HORIZONTE_TIMESFM) -> TimesFM_2p5_200M_torch:
    """Retorna una instancia compilada de TimesFM_2p5_200M_torch con reutilización en memoria."""
    global _MODELO_TIMESFM_CACHE
    if _MODELO_TIMESFM_CACHE is None:
        # El constructor solo crea la red con pesos aleatorios: los pesos preentrenados
        # de Google se descargan de Hugging Face (~1 GB la primera vez, luego quedan en caché).
        modelo = TimesFM_2p5_200M_torch.from_pretrained(REPOSITORIO_TIMESFM, torch_compile=False)
        configuracion = ForecastConfig(
            max_context=LONGITUD_CONTEXTO_TIMESFM,
            max_horizon=max(horizonte_maximo, MAXIMO_HORIZONTE_TIMESFM),
            per_core_batch_size=32,
            normalize_inputs=True,
        )
        modelo.compile(configuracion)
        _MODELO_TIMESFM_CACHE = modelo
    return _MODELO_TIMESFM_CACHE


def predecir_timesfm_evento(
    niveles: pd.DataFrame,
    fecha_origen: pd.Timestamp,
    horizonte_maximo: int,
    estacion: str,
) -> np.ndarray:
    """Extrae la ventana de contexto e invoca TimesFM_2p5_200M_torch para un evento puntual."""
    fecha_origen = pd.Timestamp(fecha_origen)
    posicion = niveles.index.get_loc(fecha_origen)
    inicio = max(0, posicion - LONGITUD_CONTEXTO_TIMESFM + 1)
    serie_contexto = niveles[estacion].iloc[inicio:posicion + 1].to_numpy(dtype=np.float32)

    modelo = obtener_modelo_timesfm(horizonte_maximo)
    pronosticos_matriz, _ = modelo.forecast(horizon=horizonte_maximo, inputs=[serie_contexto])
    return pronosticos_matriz[0]


def ejecutar() -> None:
    """Entrena y evalúa Prophet en todas las estaciones objetivo."""
    niveles, observados = cargar_datos()
    for estacion in ESTACIONES_OBJETIVO:
        ejecutar_prophet(niveles, observados, estacion)


def ejecutar_timesfm_estaciones() -> None:
    """Evalúa TimesFM (sin entrenamiento, zero-shot) en todas las estaciones objetivo."""
    niveles, observados = cargar_datos()
    for estacion in ESTACIONES_OBJETIVO:
        ejecutar_timesfm(niveles, observados, estacion)


if __name__ == "__main__":
    ejecutar()
