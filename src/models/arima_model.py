import warnings
import numpy as np
import pandas as pd
from pmdarima.arima import auto_arima
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

from src.configuracion import (
    ESTACIONES,
    ESTACIONES_OBJETIVO,
    FECHA_FIN_TRAIN,
    HORIZONTE_PRINCIPAL,
    HORIZONTES,
)
from src.evaluate import armar_predicciones, evaluar_y_guardar
from src.preprocessing import (
    ajustar_climatologias,
    cargar_datos,
    evaluar_climatologia,
    inicio_bloque_continuo,
    preparar_datos,
)

REZAGO_EXOGENAS = HORIZONTE_PRINCIPAL


def calcular_anomalias(niveles: pd.DataFrame, climatologias: dict) -> pd.DataFrame:
    anomalias = pd.DataFrame(index=niveles.index)
    for nombre in ESTACIONES:
        anomalias[nombre] = niveles[nombre] - evaluar_climatologia(climatologias[nombre], niveles.index)
    return anomalias


def preparar_exogenas(anomalias: pd.DataFrame, estacion: str, rezago: int = REZAGO_EXOGENAS) -> tuple[pd.DataFrame, pd.DataFrame]:
    otras_estaciones = [e for e in ESTACIONES if e != estacion]
    nombres_cols = [f"{e}_t-{rezago}" for e in otras_estaciones]
    
    ultimo_dia = anomalias.index[-1]
    fechas_extendidas = pd.date_range(anomalias.index[0], ultimo_dia + pd.Timedelta(days=rezago), freq="D")
    
    exogenas_extendidas = anomalias[otras_estaciones].reindex(fechas_extendidas).shift(rezago)
    exogenas_extendidas.columns = nombres_cols
    
    exogenas_extendidas = exogenas_extendidas.iloc[rezago:]
    exogenas = exogenas_extendidas.loc[:ultimo_dia]
    
    return exogenas, exogenas_extendidas


def seleccionar_orden_arima(anomalia_train: pd.Series, exog_train: pd.DataFrame, d_estimado: int = 0) -> tuple:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        modelo_auto = auto_arima(
            anomalia_train,
            X=exog_train,
            start_p=1,
            max_p=3,
            d=d_estimado,
            start_q=0,
            max_q=2,
            seasonal=False,
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
        )
    return modelo_auto.order


def generar_pronosticos_dinamicos(
    modelo_entrenado,
    anomalia_serie: pd.Series,
    exogenas: pd.DataFrame,
    exogenas_extendidas: pd.DataFrame,
    origenes: set,
    maximo_horizonte: int = max(HORIZONTES),
) -> pd.DataFrame:
    modelo_aplicado = modelo_entrenado.apply(anomalia_serie, exog=exogenas)
    ultima_posicion = len(anomalia_serie) - 1
    pronosticos = {}

    for origen in sorted(origenes):
        posicion = anomalia_serie.index.get_loc(origen)
        fin = posicion + maximo_horizonte

        if fin <= ultima_posicion:
            pred = modelo_aplicado.get_prediction(start=posicion + 1, end=fin, dynamic=0)
        else:
            exog_futuras = exogenas_extendidas.iloc[ultima_posicion + 1:fin + 1]
            pred = modelo_aplicado.get_prediction(
                start=posicion + 1,
                end=fin,
                dynamic=0,
                exog=exog_futuras,
            )
        pronosticos[origen] = pred.predicted_mean.to_numpy()

    return pd.DataFrame.from_dict(pronosticos, orient="index", columns=range(1, maximo_horizonte + 1))


def ejecutar_sarimax(niveles: pd.DataFrame, observados: pd.DataFrame, estacion: str) -> dict:
    # === Preparación de datos ===
    climatologias = ajustar_climatologias(niveles, observados)
    # [JUSTIFICACIÓN]: SARIMAX necesita una serie continua, así que parte del último hueco largo de datos
    # (en el rango completo, el de Ayacucho 2007-2008); la climatología sí usa todo el rango.
    anomalias = calcular_anomalias(niveles, climatologias).loc[inicio_bloque_continuo(niveles):]
    exogenas, exogenas_extendidas = preparar_exogenas(anomalias, estacion, REZAGO_EXOGENAS)
    
    # Las exógenas ya están recortadas al primer día disponible tras el
    # rezago; el objetivo debe compartir exactamente ese índice temporal.
    anomalia_objetivo = anomalias[estacion].reindex(exogenas.index)
    # [JUSTIFICACIÓN]: el índice sigue diario y continuo para poder pronosticar más allá del último dato: los días
    # sin observación quedan NaN (el filtro de Kalman los salta) y una exógena faltante vale 0 (anomalía nula).
    exogenas = exogenas.fillna(0.0)
    exogenas_extendidas = exogenas_extendidas.fillna(0.0)
    en_train = anomalia_objetivo.index <= pd.Timestamp(FECHA_FIN_TRAIN)
    observado_train = en_train & anomalia_objetivo.notna().to_numpy()

    valor_p_adf = adfuller(anomalia_objetivo[observado_train].to_numpy(), maxlag=30, result_object=True).pvalue
    d_estimado = 0 if valor_p_adf < 0.05 else 1
    print(f"{estacion.ljust(15)} ADF p-valor = {valor_p_adf:.2e} -> d = {d_estimado}")

    # === Definición del modelo ===
    mejor_orden = seleccionar_orden_arima(anomalia_objetivo[observado_train], exogenas[observado_train], d_estimado=d_estimado)
    print(f"{estacion.ljust(15)} orden SARIMAX elegido: {mejor_orden}")
    modelo = SARIMAX(anomalia_objetivo[en_train], exog=exogenas[en_train], order=mejor_orden, trend="n")

    # === Entrenamiento ===
    # [JUSTIFICACIÓN]: SARIMAX no usa validación para hiperparámetros ni parada temprana y actualiza su filtro mediante apply(), por lo que se mantiene sin reentrenar.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        modelo_entrenado = modelo.fit(disp=False)

    # === Evaluación ===
    tablas_por_horizonte = {}
    origenes = set()
    for horizonte in HORIZONTES:
        datos = preparar_datos(niveles, observados, estacion, horizonte)
        tablas_por_horizonte[horizonte] = datos
        origenes.update(datos["tabla_val"].index)
        origenes.update(datos["tabla_test"].index)
        origenes.update(datos["tabla_futuro"].index)

    pronosticos_anomalia = generar_pronosticos_dinamicos(
        modelo_entrenado,
        anomalia_objetivo,
        exogenas,
        exogenas_extendidas,
        origenes,
    )

    predicciones_val = []
    predicciones_test = []

    for horizonte in HORIZONTES:
        datos = tablas_por_horizonte[horizonte]
        for conjunto in ["val", "test", "futuro"]:
            tabla = datos["tabla_" + conjunto]
            anomalia_pred = pronosticos_anomalia.loc[tabla.index, horizonte].to_numpy()
            fechas_obj = pd.DatetimeIndex(tabla["fecha_objetivo"])
            nivel_pred = evaluar_climatologia(climatologias[estacion], fechas_obj) + anomalia_pred
            
            res = armar_predicciones(tabla, nivel_pred, estacion, "SARIMAX", horizonte)

            if conjunto == "val":
                predicciones_val.append(res)
            else:
                predicciones_test.append(res)

    return evaluar_y_guardar(estacion, "SARIMAX", pd.concat(predicciones_val), pd.concat(predicciones_test))


def ejecutar() -> None:
    niveles, observados = cargar_datos()
    for estacion in ESTACIONES_OBJETIVO:
        ejecutar_sarimax(niveles, observados, estacion)


if __name__ == "__main__":
    ejecutar()
