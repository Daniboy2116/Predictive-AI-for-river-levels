"""Mapa real de la cuenca del Orinoco para la presentación.

Fondo: composición satelital MODIS (color real, temporada seca) y relieve SRTM, desde Google Earth Engine.
Ríos: HydroSHEDS Free Flowing Rivers. Límite de cuenca: HydroBASINS nivel 3.
Ejecutar: python presentacion/mapa_cuenca.py --proyecto predictive-ai-for-river-levels
"""

import argparse
import io
import urllib.request

import ee
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from PIL import Image

EXTENSION = [-75.6, -60.3, 0.9, 11.0]  # oeste, este, sur, norte
ANCHO_PX = 2400
SALIDA = "presentacion/imagenes/mapa_cuenca.png"
plt.rcParams["font.family"] = "Segoe UI"

ESTACIONES = [
    ("Puerto Ayacucho", -67.62, 5.66, (-0.25, -0.55), "right"),
    ("Caicara", -66.17, 7.64, (-0.25, 0.30), "right"),
    ("Ciudad Bolívar", -63.55, 8.13, (-0.20, 0.45), "right"),
    ("Palúa", -62.67, 8.36, (0.25, 0.45), "left"),
]
AFLUENTES = [
    ("Meta", -70.6, 5.35, -28),
    ("Guaviare", -71.2, 2.95, -5),
    ("Apure", -68.9, 7.95, -8),
    ("Ventuari", -65.9, 4.45, 20),
    ("Caroní", -62.9, 6.3, 75),
]


def descargar_fondo(region, ancho):
    """Devuelve el fondo satelital (MODIS color real + sombreado SRTM) como arreglo RGB."""
    modis = (ee.ImageCollection("MODIS/061/MOD09A1").filterDate("2023-12-01", "2024-03-31")
             .select(["sur_refl_b01", "sur_refl_b04", "sur_refl_b03"]).median())
    color = modis.visualize(min=0, max=3200, gamma=1.35)
    relieve = ee.Terrain.hillshade(ee.Image("USGS/SRTMGL1_003").multiply(3))
    sombra = relieve.visualize(min=60, max=255)
    mezcla = color.multiply(0.78).add(sombra.multiply(0.22)).uint8()
    url = mezcla.getThumbURL({"region": region, "dimensions": ancho, "format": "png", "crs": "EPSG:4326"})
    with urllib.request.urlopen(url) as respuesta:
        return np.array(Image.open(io.BytesIO(respuesta.read())).convert("RGB"))


def lineas_de(geometria):
    """Convierte una geometría GeoJSON (Line/MultiLine/Polygon/MultiPolygon) en listas de coordenadas."""
    tipo = geometria["type"]
    if tipo == "GeometryCollection":
        return [l for g in geometria["geometries"] for l in lineas_de(g)]
    coords = geometria["coordinates"]
    if tipo == "LineString":
        return [coords]
    if tipo == "MultiLineString":
        return coords
    if tipo == "Polygon":
        return coords[:1]
    if tipo == "MultiPolygon":
        return [p[0] for p in coords]
    return []


def main():
    """Descarga los datos de Earth Engine y dibuja el mapa."""
    lector = argparse.ArgumentParser()
    lector.add_argument("--proyecto", required=True)
    ee.Initialize(project=lector.parse_args().proyecto)

    oeste, este, sur, norte = EXTENSION
    region = ee.Geometry.Rectangle([oeste, sur, este, norte], None, False)
    cuenca = ee.Feature(ee.FeatureCollection("WWF/HydroSHEDS/v1/Basins/hybas_3")
                        .filterBounds(ee.Geometry.Point([-63.55, 8.13])).first())
    rios = ee.FeatureCollection("WWF/HydroSHEDS/v1/FreeFlowingRivers").filterBounds(cuenca.geometry())

    fondo = descargar_fondo(region, ANCHO_PX)
    borde = cuenca.geometry().simplify(2000).getInfo()
    # Se unen los tramos por tamaño de río (área drenada, km²) para no pasar el límite de 5000 elementos.
    tramos = []
    for minimo, maximo, grosor in [(4000, 30000, 0.8), (30000, 200000, 1.8), (200000, 2e7, 3.6)]:
        clase = rios.filter(ee.Filter.And(ee.Filter.gte("UPLAND_SKM", minimo), ee.Filter.lt("UPLAND_SKM", maximo)))
        tramos.append((grosor, clase.geometry().simplify(500).getInfo()))

    alto = 16 * (norte - sur) / (este - oeste)
    figura, eje = plt.subplots(figsize=(16, alto), dpi=150)
    figura.subplots_adjust(0, 0, 1, 1)
    eje.imshow(fondo, extent=EXTENSION, origin="upper", interpolation="lanczos")
    # Oscurece lo que queda fuera de la cuenca para que la cuenca resalte.
    eje.imshow(np.zeros((2, 2, 4)) + [0.04, 0.12, 0.12, 0.38], extent=EXTENSION, origin="upper")

    for linea in lineas_de(borde):
        xy = np.array(linea)
        eje.fill(xy[:, 0], xy[:, 1], color="#ffffff", alpha=0.10, zorder=2)
        eje.plot(xy[:, 0], xy[:, 1], color="#F6F3EA", lw=1.6, ls=(0, (5, 3)), alpha=0.9, zorder=3)

    for grosor, geometria in tramos:
        for linea in lineas_de(geometria):
            xy = np.array(linea)
            eje.plot(xy[:, 0], xy[:, 1], color="#7FD3F0", lw=grosor, alpha=0.95,
                     solid_capstyle="round", zorder=4)

    contorno = [pe.withStroke(linewidth=4, foreground="#12302F")]
    for nombre, x, y, angulo in AFLUENTES:
        eje.text(x, y, "Río " + nombre, color="#CDEFFA", fontsize=13, style="italic", rotation=angulo,
                 ha="center", va="center", path_effects=contorno, zorder=6)
    eje.text(-64.6, 7.35, "RÍO ORINOCO", color="#FFFFFF", fontsize=15, weight="bold", rotation=18,
             ha="center", path_effects=contorno, zorder=6)
    for nombre, x, y, desplazamiento, alineacion in ESTACIONES:
        eje.scatter([x], [y], s=190, color="#D9822B", edgecolor="white", linewidth=2.4, zorder=7)
        eje.annotate(nombre, (x, y), (x + desplazamiento[0], y + desplazamiento[1]), color="white",
                     fontsize=17, weight="bold", ha=alineacion, va="center", path_effects=contorno, zorder=8)
    eje.text(-61.2, 10.55, "Océano\nAtlántico", color="#BFD9E0", fontsize=13, style="italic",
             ha="center", path_effects=contorno, zorder=6)
    eje.text(-67.0, 10.75, "Mar Caribe", color="#BFD9E0", fontsize=13, style="italic", ha="center",
             path_effects=contorno, zorder=6)
    eje.text(-64.5, 1.6, "BRASIL", color="#E8E2D4", fontsize=14, weight="bold", alpha=0.85,
             path_effects=contorno, zorder=6)
    # Escala gráfica de 200 km (1° de longitud ≈ 111 km × cos(latitud)) y flecha del norte.
    km_por_grado = 111.32 * np.cos(np.radians(1.6))
    x0, y0 = este - 3.2, sur + 0.55
    eje.plot([x0, x0 + 200 / km_por_grado], [y0, y0], color="white", lw=4, solid_capstyle="butt", zorder=7)
    eje.text(x0 + 100 / km_por_grado, y0 + 0.18, "200 km", color="white", fontsize=12, ha="center",
             path_effects=contorno, zorder=7)
    eje.annotate("N", (este - 0.55, sur + 1.45), (este - 0.55, sur + 0.75), color="white", fontsize=15,
                 weight="bold", ha="center", va="top", path_effects=contorno, zorder=7,
                 arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 2.5})
    eje.text(-73.6, 8.6, "COLOMBIA", color="#E8E2D4", fontsize=14, weight="bold", alpha=0.85,
             path_effects=contorno, zorder=6)
    eje.text(-66.6, 9.9, "VENEZUELA", color="#E8E2D4", fontsize=14, weight="bold", alpha=0.85,
             path_effects=contorno, zorder=6)
    eje.text(oeste + 0.25, sur + 0.25, "Imagen: MODIS (NASA) · Ríos y cuenca: HydroSHEDS (WWF)",
             color="#E8E2D4", fontsize=9, alpha=0.85, path_effects=contorno, zorder=6)
    eje.set_xlim(oeste, este)
    eje.set_ylim(sur, norte)
    eje.axis("off")
    figura.savefig(SALIDA, dpi=150)
    print("Guardado", SALIDA, fondo.shape, "listo")


if __name__ == "__main__":
    main()
