"""Lluvia CHIRPS v3 preliminar por subcuenca para los días que CHIRPS definitivo todavía no publica.

CHIRPS definitivo (data/lluvia_subcuencas.csv, Earth Engine) llega con ~2 meses de retraso; el preliminar v3 sale a
los pocos días. Se lee solo la ventana de cada subcuenca de cada GeoTIFF diario (lectura parcial por HTTP, sin bajar
el archivo entero), se escala por subcuenca para que su total coincida con el definitivo en los días que comparten
(la diferencia es de pocos %), y se guardan en data/lluvia_subcuencas_prelim.csv solo los días posteriores al último
definitivo. src/preprocessing.leer_lluvia une ambos archivos.

Ejecutar:  python descargar_chirps_prelim.py
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds

from src.configuracion import CAJAS_SUBCUENCAS, RUTA_LLUVIA, RUTA_LLUVIA_PRELIM

URL_DIA = ("/vsicurl/https://data.chc.ucsb.edu/products/CHIRPS/v3.0/daily/prelim/sat/"
           "{anio}/chirps-v3.0.prelim.{anio}.{mes:02d}.{dia:02d}.tif")
DIAS_PARA_ESCALAR = 365  # días comunes con el definitivo usados para ajustar el total de cada subcuenca


def lluvia_del_dia(fecha: pd.Timestamp) -> dict:
    """Media de la lluvia (mm) de cada subcuenca en un día; vacía si el archivo aún no existe."""
    fila = {"Fecha": fecha}
    url = URL_DIA.format(anio=fecha.year, mes=fecha.month, dia=fecha.day)
    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(url) as imagen:
            for nombre, (lat_min, lat_max, lon_min, lon_max) in CAJAS_SUBCUENCAS.items():
                ventana = from_bounds(lon_min, lat_min, lon_max, lat_max, imagen.transform)
                valores = imagen.read(1, window=ventana).astype(float)
                valores[valores < 0] = np.nan  # -9999 = sin dato (mar)
                fila[nombre] = float(np.nanmean(valores))
    except rasterio.errors.RasterioIOError:
        pass  # día todavía no publicado
    return fila


def main() -> None:
    """Descarga el preliminar desde un año antes del último definitivo, escala y guarda lo que falta."""
    definitivo = pd.read_csv(RUTA_LLUVIA, index_col=0, parse_dates=True)
    ultimo_definitivo = definitivo.index.max()
    fechas = pd.date_range(ultimo_definitivo - pd.Timedelta(days=DIAS_PARA_ESCALAR - 1), pd.Timestamp.today().normalize())
    with ThreadPoolExecutor(max_workers=6) as ejecutor:
        filas = list(ejecutor.map(lluvia_del_dia, fechas))
    preliminar = pd.DataFrame(filas).set_index("Fecha")[list(CAJAS_SUBCUENCAS)]

    comunes = preliminar.index.intersection(definitivo.index)
    ambos = definitivo.loc[comunes].join(preliminar.loc[comunes].add_suffix("_prelim")).dropna()
    factores = {nombre: ambos[nombre].sum() / ambos[nombre + "_prelim"].sum() for nombre in CAJAS_SUBCUENCAS}
    print("Factores de escala (definitivo / preliminar):", {k: round(v, 3) for k, v in factores.items()})

    nuevos = preliminar.loc[preliminar.index > ultimo_definitivo].dropna()
    nuevos = nuevos * pd.Series(factores)
    nuevos.index.name = "Fecha"
    nuevos.round(3).to_csv(RUTA_LLUVIA_PRELIM)
    print("Guardado", RUTA_LLUVIA_PRELIM.name, nuevos.index.min().date(), "->", nuevos.index.max().date(), len(nuevos), "días")


if __name__ == "__main__":
    main()
