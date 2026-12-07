"""Fotos satelitales reales (Sentinel-2, color real) del Orinoco para la presentación.

Ejecutar: python presentacion/satelite.py --proyecto predictive-ai-for-river-levels
"""

import argparse
import io
import urllib.request

import ee
from PIL import Image

# nombre: (lon centro, lat centro, ancho en grados, (mes inicial, mes final), (año inicial, año final))
ESCENAS = {
    "sat_confluencia": (-62.66, 8.33, 0.42, (1, 4), (2020, 2025)),
    "sat_bolivar_seca": (-63.55, 8.12, 0.30, (2, 4), (2019, 2025)),
    "sat_bolivar_crecida": (-63.55, 8.12, 0.30, (8, 9), (2017, 2025)),
    "sat_atures": (-67.58, 5.62, 0.30, (1, 3), (2019, 2025)),
}
ANCHO_PX = 1920


def enmascarar_nubes(imagen):
    """Quita nubes y sombras con Cloud Score+ (se conservan los píxeles con puntaje de cielo claro >= 0,6)."""
    return imagen.updateMask(imagen.select("cs_cdf").gte(0.6))


def escena(lon, lat, ancho, meses, anios):
    """Arma la mediana sin nubes de una zona en una temporada (meses) de varios años."""
    alto = ancho * 9 / 16
    region = ee.Geometry.Rectangle([lon - ancho / 2, lat - alto / 2, lon + ancho / 2, lat + alto / 2], None, False)
    coleccion = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region)
                 .filterDate(f"{anios[0]}-01-01", f"{anios[1]}-01-01")
                 .filter(ee.Filter.calendarRange(meses[0], meses[1], "month"))
                 .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60)))
    # Solo las 12 escenas más despejadas: la mediana de muchas más agota la memoria de Earth Engine.
    coleccion = (coleccion.sort("CLOUDY_PIXEL_PERCENTAGE").limit(12)
                 .linkCollection(ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"), ["cs_cdf"]))
    mediana = coleccion.map(enmascarar_nubes).select(["B4", "B3", "B2"]).median()
    return mediana.visualize(min=150, max=2300, gamma=1.25), region


def main():
    """Descarga cada escena como JPG en presentacion/imagenes/."""
    lector = argparse.ArgumentParser()
    lector.add_argument("--proyecto", required=True)
    ee.Initialize(project=lector.parse_args().proyecto)
    for nombre, (lon, lat, ancho, meses, anios) in ESCENAS.items():
        imagen, region = escena(lon, lat, ancho, meses, anios)
        url = imagen.getThumbURL({"region": region, "dimensions": ANCHO_PX, "format": "png", "crs": "EPSG:4326"})
        with urllib.request.urlopen(url) as respuesta:
            foto = Image.open(io.BytesIO(respuesta.read())).convert("RGB")
        foto.save(f"presentacion/imagenes/{nombre}.jpg", quality=88)
        print(nombre, foto.size)


if __name__ == "__main__":
    main()
