"""Lluvia diaria CHIRPS promediada por subcuenca con Google Earth Engine (alternativa rápida al IRI).

Requiere una cuenta de Google con un proyecto de Earth Engine registrado y haber iniciado sesión una vez:
    earthengine authenticate
Genera data/lluvia_subcuencas.csv (Fecha + una columna por subcuenca, mm/día).

Ejecutar:  python descargar_lluvia_gee.py --proyecto ID_DEL_PROYECTO
"""
import argparse

import ee
import pandas as pd

from src.configuracion import CAJAS_SUBCUENCAS, PRIMER_ANIO_LLUVIA, RUTA_LLUVIA, ULTIMO_ANIO_LLUVIA


def lluvia_media_anual(anio: int, caja: tuple) -> pd.Series:
    lat_min, lat_max, lon_min, lon_max = caja
    region = ee.Geometry.Rectangle([lon_min, lat_min, lon_max, lat_max])
    coleccion = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterDate(str(anio) + "-01-01", str(anio + 1) + "-01-01")

    def media_del_dia(imagen):
        media = imagen.reduceRegion(ee.Reducer.mean(), region, 5566)
        return ee.Feature(None, {"fecha": imagen.date().format("YYYY-MM-dd"), "lluvia": media.get("precipitation")})

    filas = coleccion.map(media_del_dia).getInfo()["features"]
    fechas = pd.to_datetime([fila["properties"]["fecha"] for fila in filas])
    valores = [fila["properties"]["lluvia"] for fila in filas]
    serie = pd.Series(valores, index=fechas, dtype=float)
    # El año en curso llega incompleto (CHIRPS publica con ~2 meses de retraso): basta con que no falten días hasta el último publicado.
    dias_del_anio = len(pd.date_range(str(anio) + "-01-01", min(pd.Timestamp(str(anio) + "-12-31"), serie.index.max())))
    if len(serie) != dias_del_anio:
        raise ValueError("%d: llegaron %d días y se esperaban %d" % (anio, len(serie), dias_del_anio))
    return serie


def main() -> None:
    lector = argparse.ArgumentParser(description="Descarga lluvia CHIRPS por subcuenca desde Earth Engine.")
    lector.add_argument("--proyecto", required=True, help="ID del proyecto de Google Cloud con Earth Engine")
    ee.Initialize(project=lector.parse_args().proyecto)

    columnas = {}
    for nombre, caja in CAJAS_SUBCUENCAS.items():
        anios = []
        for anio in range(PRIMER_ANIO_LLUVIA, ULTIMO_ANIO_LLUVIA + 1):
            anios.append(lluvia_media_anual(anio, caja))
            print(nombre, anio, "ok", flush=True)
        columnas[nombre] = pd.concat(anios)
    tabla = pd.DataFrame(columnas)
    tabla.index.name = "Fecha"
    tabla.round(3).to_csv(RUTA_LLUVIA)
    print("Guardado", RUTA_LLUVIA, tabla.shape, tabla.index.min().date(), tabla.index.max().date())


if __name__ == "__main__":
    main()
