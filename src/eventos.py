"""Arma un evento de pronóstico (emitido en un día t0) a partir de los resultados que guardó main.py.

No entrena nada: lee outputs/<rango>/predictions.csv, que ya trae cada día de la prueba y el pronóstico
operativo con todos los modelos y los horizontes 1 a HORIZONTE_MAXIMO. Sin dependencias de interfaz.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from src.configuracion import CARPETA_BASE_SALIDA, HORIZONTE_MAXIMO, TEMPORADAS_HIDROLOGICAS
from src.evaluate import leer_csv_con_fechas

DIAS_TRAMO_CORTO = 7


def ruta_predicciones(rango: str):
    return CARPETA_BASE_SALIDA / rango / "predictions.csv"


def cargar_predicciones_rango(rango: str) -> pd.DataFrame:
    """Predicciones de prueba y pronóstico operativo de un rango; vacío si ese rango aún no se entrenó."""
    ruta = ruta_predicciones(rango)
    if not ruta.exists():
        return pd.DataFrame()
    predicciones = leer_csv_con_fechas(ruta)
    predicciones["Emision"] = predicciones["Fecha"] - pd.to_timedelta(predicciones["Horizonte"], unit="D")
    return predicciones


def clasificar_temporada(fecha: pd.Timestamp) -> dict:
    """Temporada hidrológica del Orinoco a la que pertenece una fecha."""
    fecha = pd.Timestamp(fecha)
    for temporada in TEMPORADAS_HIDROLOGICAS:
        if fecha.month in temporada["meses"]:
            return {
                "nombre": temporada["nombre"],
                "codigo": temporada["codigo"],
                "mes": fecha.month,
                "descripcion": temporada["descripcion"],
                "color": temporada["color"],
                "dia_del_anio": int(fecha.day_of_year),
            }
    raise ValueError("Ninguna temporada incluye el mes " + str(fecha.month))


def calcular_metricas_evento(real: pd.Series, prediccion: pd.Series, observados: pd.Series, horizonte: pd.Series) -> dict:
    """MAE, RMSE y R² de un evento, solo sobre los días observados. Incluye el MAE de los días cortos y largos."""
    valido = real.notna().to_numpy() & prediccion.notna().to_numpy() & observados.astype(bool).to_numpy()
    y_real = real.to_numpy(dtype=float)[valido]
    y_pred = prediccion.to_numpy(dtype=float)[valido]
    dias = horizonte.to_numpy()[valido]
    vacio = {"MAE": np.nan, "RMSE": np.nan, "R2": np.nan, "MAE_corto": np.nan, "MAE_largo": np.nan,
             "dias_evaluados": int(valido.sum())}
    if valido.sum() == 0:
        return vacio

    errores = y_pred - y_real
    metricas = dict(vacio)
    metricas["MAE"] = float(np.mean(np.abs(errores)))
    metricas["RMSE"] = float(np.sqrt(np.mean(errores ** 2)))
    if valido.sum() >= 2 and np.var(y_real) > 1e-9:
        metricas["R2"] = float(r2_score(y_real, y_pred))
    if (dias <= DIAS_TRAMO_CORTO).any():
        metricas["MAE_corto"] = float(np.mean(np.abs(errores[dias <= DIAS_TRAMO_CORTO])))
    if (dias > DIAS_TRAMO_CORTO).any():
        metricas["MAE_largo"] = float(np.mean(np.abs(errores[dias > DIAS_TRAMO_CORTO])))
    return metricas


def armar_evento(predicciones: pd.DataFrame, niveles: pd.DataFrame, observados: pd.DataFrame, emision: pd.Timestamp,
                 dias: int, estaciones: list, modelos: list, dias_historia: int) -> dict:
    """Trayectoria de cada modelo desde `emision` hasta `dias` días, con la historia previa y el nivel real."""
    if not 1 <= dias <= HORIZONTE_MAXIMO:
        raise ValueError("Los días a mostrar deben estar entre 1 y " + str(HORIZONTE_MAXIMO))
    emision = pd.Timestamp(emision)
    del_evento = predicciones[(predicciones["Emision"] == emision) & (predicciones["Horizonte"] <= dias)
                              & predicciones["Estacion"].isin(estaciones) & predicciones["Modelo"].isin(modelos)]
    if del_evento.empty:
        raise ValueError("No hay predicciones emitidas el " + emision.strftime("%d/%m/%Y"))

    historia = []
    for estacion in estaciones:
        tramo = niveles.loc[emision - pd.Timedelta(days=dias_historia):emision, estacion]
        obs = observados.loc[tramo.index, estacion]
        historia.append(pd.DataFrame({"Fecha": tramo.index, "Estacion": estacion,
                                      "Nivel": tramo.where(obs).to_numpy(), "Observado": obs.to_numpy()}))

    referencia = del_evento.drop_duplicates(["Estacion", "Horizonte"])
    verdad = referencia[["Fecha", "Estacion", "Horizonte", "Real", "Observado"]].reset_index(drop=True)

    metricas = []
    for (estacion, modelo), grupo in del_evento.groupby(["Estacion", "Modelo"]):
        fila = calcular_metricas_evento(grupo["Real"], grupo["Prediccion"], grupo["Observado"], grupo["Horizonte"])
        fila.update({"Estacion": estacion, "Modelo": modelo})
        metricas.append(fila)

    return {
        "fecha_origen": emision,
        "temporada": clasificar_temporada(emision),
        "modelos": list(modelos),
        "predicciones": del_evento.sort_values(["Estacion", "Modelo", "Horizonte"]).reset_index(drop=True),
        "historia": pd.concat(historia, ignore_index=True),
        "ground_truth": verdad,
        "metricas": pd.DataFrame(metricas),
    }


def mae_de_prueba(rango: str, estacion: str, modelo: str, horizonte: int):
    """MAE (m) del modelo en la prueba a ese horizonte, o None si el rango aún no tiene métricas."""
    ruta = CARPETA_BASE_SALIDA / rango / "metrics.json"
    if not ruta.exists():
        return None
    with open(ruta, "r", encoding="utf-8") as archivo:
        metricas = json.load(archivo)
    return metricas.get(estacion, {}).get(modelo, {}).get(str(horizonte), {}).get("MAE")


def _metros(valor: float) -> str:
    return ("%.2f" % valor).replace(".", ",") + " m"


def redactar_boletin(nombre_estacion: str, modelo: str, emision: pd.Timestamp, nivel_actual: float,
                     trayectoria: pd.DataFrame, umbral=None, mae=None) -> str:
    """Boletín en texto del pronóstico de una estación, armado con una plantilla y las cifras del modelo.

    `trayectoria` trae las columnas Fecha y Prediccion (un día por fila). No usa ningún modelo de lenguaje.
    """
    trayectoria = trayectoria.sort_values("Fecha")
    dias = len(trayectoria)
    final = trayectoria.iloc[-1]
    cambio = float(final["Prediccion"]) - nivel_actual
    if abs(cambio) < 0.10:
        tendencia = "se mantendría **estable** (variación de " + str(round(abs(cambio) * 100)) + " cm)"
    elif cambio > 0:
        tendencia = "**subiría** unos " + _metros(cambio)
    else:
        tendencia = "**bajaría** unos " + _metros(-cambio)

    texto = ("**" + nombre_estacion + "** · pronóstico emitido el " + emision.strftime("%d/%m/%Y") + " (modelo " + modelo
             + ").  \nEl río está en " + _metros(nivel_actual) + ". En los próximos " + str(dias) + " días " + tendencia
             + ", hasta " + _metros(float(final["Prediccion"])) + " el " + final["Fecha"].strftime("%d/%m/%Y") + ".")

    pico = trayectoria.loc[trayectoria["Prediccion"].idxmax()]
    if pico["Fecha"] != final["Fecha"] and float(pico["Prediccion"]) > float(final["Prediccion"]) + 0.05:
        texto += " El máximo previsto es " + _metros(float(pico["Prediccion"])) + " el " + pico["Fecha"].strftime("%d/%m/%Y") + "."

    if umbral is not None:
        maximo = float(pico["Prediccion"])
        if maximo >= umbral:
            primero = trayectoria[trayectoria["Prediccion"] >= umbral].iloc[0]
            texto += ("  \n**Alerta:** el nivel superaría el umbral de " + _metros(umbral) + " desde el "
                      + primero["Fecha"].strftime("%d/%m/%Y") + ".")
        else:
            texto += "  \nUmbral de alerta (" + _metros(umbral) + "): no se alcanzaría; el máximo quedaría " + _metros(umbral - maximo) + " por debajo."

    if mae is not None:
        texto += "  \nIncertidumbre: error medio del modelo en la prueba a " + str(dias) + " días: ±" + str(round(100 * mae)) + " cm."
    texto += "  \n_Boletín generado con una plantilla a partir de las cifras del modelo; no usa un modelo de lenguaje._"
    return texto


def cargar_metricas_rango(rango: str) -> pd.DataFrame:
    """Métricas de prueba (MAE y RMSE en m, NSE) de todos los modelos de un rango, por estación y horizonte."""
    ruta = CARPETA_BASE_SALIDA / rango / "metrics.json"
    if not ruta.exists():
        return pd.DataFrame()
    with open(ruta, "r", encoding="utf-8") as archivo:
        todas = json.load(archivo)
    filas = []
    for estacion, modelos in todas.items():
        for modelo, horizontes in modelos.items():
            for horizonte, valores in horizontes.items():
                filas.append({"Estacion": estacion, "Modelo": modelo, "Horizonte": int(horizonte), **valores})
    tabla = pd.DataFrame(filas)
    persistencia = tabla[tabla["Modelo"] == "Persistencia"][["Estacion", "Horizonte", "MAE"]]
    tabla = tabla.merge(persistencia.rename(columns={"MAE": "MAE_persistencia"}), on=["Estacion", "Horizonte"])
    tabla["Mejora"] = 100.0 * (1.0 - tabla["MAE"] / tabla["MAE_persistencia"])
    return tabla


def armar_ranking(metricas: pd.DataFrame, estacion: str, horizonte=None) -> pd.DataFrame:
    """Ranking de modelos por MAE en una estación; `horizonte=None` promedia los horizontes 1 a HORIZONTE_MAXIMO."""
    de_la_estacion = metricas[metricas["Estacion"] == estacion]
    if horizonte is None:
        ranking = de_la_estacion.groupby("Modelo")[["MAE", "RMSE", "NSE", "Mejora"]].mean().reset_index()
    else:
        ranking = de_la_estacion[de_la_estacion["Horizonte"] == horizonte][["Modelo", "MAE", "RMSE", "NSE", "Mejora"]]
    ranking = ranking.sort_values("MAE").reset_index(drop=True)
    ranking.insert(0, "Posicion", ranking.index + 1)
    ranking["Brecha_cm"] = 100.0 * (ranking["MAE"] - ranking["MAE"].iloc[0])
    return ranking
