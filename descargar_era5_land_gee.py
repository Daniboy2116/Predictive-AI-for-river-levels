"""Variables terrestres diarias de ERA5-Land promediadas por subcuenca con Google Earth Engine.

Requiere una cuenta de Google con un proyecto de Earth Engine registrado y haber iniciado sesión una vez:
    earthengine authenticate
Genera data/era5_land_subcuencas.csv (Fecha + columnas <subcuenca>_<variable>):
    - swvl1..swvl4: humedad volumétrica del suelo en las 4 capas (m3/m3).
    - escorrentia: escorrentía diaria acumulada (mm/día, convertida desde metros).
    - evaporacion: evaporación total diaria (mm/día, convertida desde metros).

Ejecutar:  python descargar_era5_land_gee.py --proyecto ID_DEL_PROYECTO
"""
import argparse
from pathlib import Path

import ee
import pandas as pd

from src.configuracion import CAJAS_SUBCUENCAS, CARPETA_PROYECTO

COLECCION_ERA5 = "ECMWF/ERA5_LAND/DAILY_AGGR"
PRIMER_ANIO_ERA5 = 1981
ESCALA_METROS = 11132
RUTA_ERA5 = CARPETA_PROYECTO / "data" / "era5_land_subcuencas.csv"

BANDAS_ERA5 = {
    "volumetric_soil_water_layer_1": "swvl1",
    "volumetric_soil_water_layer_2": "swvl2",
    "volumetric_soil_water_layer_3": "swvl3",
    "volumetric_soil_water_layer_4": "swvl4",
    "runoff_sum": "escorrentia",
    "total_evaporation_sum": "evaporacion",
}
VARIABLES_EN_METROS = {"escorrentia", "evaporacion"}


def obtener_ultima_fecha_disponible() -> pd.Timestamp:
    """Consulta en Earth Engine la fecha de la última imagen disponible en ERA5-Land."""
    coleccion = ee.ImageCollection(COLECCION_ERA5).limit(1, "system:time_start", False)
    ultima_imagen = ee.Image(coleccion.first())
    fecha_texto = ultima_imagen.date().format("YYYY-MM-dd").getInfo()
    return pd.Timestamp(fecha_texto)


def construir_region(caja: tuple[float, float, float, float]) -> ee.Geometry:
    """Convierte una caja (lat_min, lat_max, lon_min, lon_max) en un rectángulo de Earth Engine."""
    lat_min, lat_max, lon_min, lon_max = caja
    return ee.Geometry.Rectangle([lon_min, lat_min, lon_max, lat_max])


def era5_media_rango(
    fecha_inicio: pd.Timestamp,
    fecha_fin: pd.Timestamp,
    subcuenca: str,
    caja: tuple[float, float, float, float],
) -> pd.DataFrame:
    """Descarga la media espacial diaria de ERA5-Land para una subcuenca y un rango de fechas."""
    region = construir_region(caja)
    bandas = list(BANDAS_ERA5.keys())
    fin_exclusivo = (fecha_fin + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    coleccion = (
        ee.ImageCollection(COLECCION_ERA5)
        .select(bandas)
        .filterDate(fecha_inicio.strftime("%Y-%m-%d"), fin_exclusivo)
    )

    def media_del_dia(imagen: ee.Image) -> ee.Feature:
        media = imagen.reduceRegion(ee.Reducer.mean(), region, ESCALA_METROS)
        propiedades: dict[str, object] = {"fecha": imagen.date().format("YYYY-MM-dd")}
        for banda_ee, nombre_corto in BANDAS_ERA5.items():
            propiedades[nombre_corto] = media.get(banda_ee)
        return ee.Feature(None, propiedades)

    filas = coleccion.map(media_del_dia).getInfo()["features"]
    fechas = pd.to_datetime([fila["properties"]["fecha"] for fila in filas])

    datos: dict[str, list[float | None]] = {}
    for nombre_corto in BANDAS_ERA5.values():
        columna = f"{subcuenca}_{nombre_corto}"
        datos[columna] = [fila["properties"].get(nombre_corto) for fila in filas]

    tabla = pd.DataFrame(datos, index=fechas, dtype=float).sort_index()
    for nombre_corto in VARIABLES_EN_METROS:
        columna = f"{subcuenca}_{nombre_corto}"
        # ERA5-Land entrega escorrentía y evaporación en metros; se pasan a milímetros.
        tabla[columna] = tabla[columna] * 1000.0

    dias_esperados = len(pd.date_range(fecha_inicio, fecha_fin, freq="D"))
    if len(tabla) != dias_esperados:
        raise ValueError(
            f"{subcuenca} ({fecha_inicio.date()}..{fecha_fin.date()}): "
            f"llegaron {len(tabla)} días y se esperaban {dias_esperados}"
        )
    return tabla


def descargar_subcuenca(
    subcuenca: str,
    caja: tuple[float, float, float, float],
    anio_inicio: int,
    ultima_fecha: pd.Timestamp,
) -> pd.DataFrame:
    """Descarga todos los años de ERA5-Land para una subcuenca, año por año."""
    bloques: list[pd.DataFrame] = []
    for anio in range(anio_inicio, ultima_fecha.year + 1):
        fecha_inicio = pd.Timestamp(f"{anio}-01-01")
        fecha_fin = min(pd.Timestamp(f"{anio}-12-31"), ultima_fecha)
        bloques.append(era5_media_rango(fecha_inicio, fecha_fin, subcuenca, caja))
        print(subcuenca, anio, "ok", flush=True)
    return pd.concat(bloques)


def parsear_argumentos() -> argparse.Namespace:
    """Define y lee los argumentos de la línea de comandos."""
    lector = argparse.ArgumentParser(
        description="Descarga variables diarias de ERA5-Land por subcuenca desde Earth Engine."
    )
    lector.add_argument(
        "--proyecto",
        required=True,
        help="ID del proyecto de Google Cloud con Earth Engine",
    )
    lector.add_argument(
        "--salida",
        type=Path,
        default=RUTA_ERA5,
        help="Ruta del archivo CSV de salida",
    )
    return lector.parse_args()


def main() -> None:
    """Punto de entrada principal para descargar ERA5-Land por subcuenca."""
    args = parsear_argumentos()
    ee.Initialize(project=args.proyecto)

    ultima_fecha = obtener_ultima_fecha_disponible()
    print("Última fecha disponible en ERA5-Land:", ultima_fecha.date(), flush=True)

    tablas_subcuencas: list[pd.DataFrame] = []
    for subcuenca, caja in CAJAS_SUBCUENCAS.items():
        tablas_subcuencas.append(descargar_subcuenca(subcuenca, caja, PRIMER_ANIO_ERA5, ultima_fecha))

    tabla = pd.concat(tablas_subcuencas, axis=1)
    tabla.index.name = "Fecha"
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    tabla.round(4).to_csv(args.salida)
    print("Guardado", args.salida, tabla.shape, tabla.index.min().date(), tabla.index.max().date())


if __name__ == "__main__":
    main()
