"""Descarga y extracción de caudales diarios históricos de GloFAS v4 (Copernicus EWDS).

Descarga los archivos NetCDF anuales del conjunto de datos ``cems-glofas-historical``
(versión 4.0, modelo LISFLOOD, producto consolidado) mediante la biblioteca ``cdsapi``
y extrae la serie diaria de caudal (m3/s) en nueve puntos clave de la cuenca del Orinoco.

Autenticación:
    La clave de la API se lee automáticamente desde ``~/.cdsapirc`` con:
        url: https://ewds.climate.copernicus.eu/api
        key: <TU_CLAVE>
    Nunca se deben incluir credenciales en este código.

Dependencias externas necesarias (no agregadas a requirements.txt):
    - cdsapi
    - xarray
    - netCDF4
    - pandas
    - numpy

Ejemplos de uso:
    python descargar_glofas.py
    python descargar_glofas.py --inicio 2015 --fin 2024
    python descargar_glofas.py --solo-extraer
"""
import argparse
from datetime import date
from pathlib import Path

import cdsapi
import numpy as np
import pandas as pd
import xarray as xr

CARPETA_PROYECTO = Path(__file__).resolve().parent
CARPETA_GLOFAS = CARPETA_PROYECTO / "data" / "glofas"
RUTA_SALIDA_CAUDALES = CARPETA_PROYECTO / "data" / "glofas_caudales.csv"

DATASET_GLOFAS = "cems-glofas-historical"
AREA_ORINOCO = [9.0, -74.0, 2.0, -62.0]  # Norte, Oeste, Sur, Este
# Afluentes ubicados río arriba de su confluencia: con ventanas grandes la celda de mayor caudal era el Orinoco
VENTANA_GRADOS = 0.05
PRIMER_ANIO_DEFECTO = 1981

PUNTOS_GLOFAS: dict[str, tuple[float, float]] = {
    "Meta": (6.225, -67.925),
    "Guaviare": (3.925, -67.925),
    "Ventuari": (4.225, -66.375),
    "Apure_SanFernando": (7.825, -67.375),
    "Caroni_Guri": (7.76, -62.99),
    "Ayacucho": (5.66, -67.62),
    "Caicara": (7.65, -66.17),
    "Ciudad_Bolivar": (8.14, -63.55),
    "Palua": (8.36, -62.68),
}


def ultimo_anio_completo(hoy: date | None = None) -> int:
    """Devuelve el último año calendario completo disponible respecto a hoy."""
    fecha_ref = hoy if hoy is not None else date.today()
    return fecha_ref.year - 1


def construir_solicitud_anual(anio: int) -> dict[str, object]:
    """Construye el diccionario de solicitud EWDS para un año completo de GloFAS v4."""
    meses = [f"{mes:02d}" for mes in range(1, 13)]
    dias = [f"{dia:02d}" for dia in range(1, 32)]
    return {
        "system_version": "version_4_0",
        "hydrological_model": "lisflood",
        "product_type": "consolidated",
        # Nombres según el esquema actual de la API EWDS (year/month/day, caudal medio diario)
        "timespan": "time_mean",
        "variable": "average_river_discharge_in_the_last_24_hours",
        "year": str(anio),
        "month": meses,
        "day": dias,
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": list(AREA_ORINOCO),
    }


def descargar_anio_glofas(
    cliente: cdsapi.Client,
    anio: int,
    carpeta_destino: Path,
) -> Path:
    """Descarga el NetCDF anual de GloFAS si aún no existe en disco."""
    carpeta_destino.mkdir(parents=True, exist_ok=True)
    ruta_nc = carpeta_destino / f"glofas_{anio}.nc"
    if ruta_nc.exists():
        print(f"[Omitido] {ruta_nc.name} ya existe.", flush=True)
        return ruta_nc

    # El .lock deja que varios procesos recorran la misma lista sin pedir dos veces el mismo año
    ruta_lock = carpeta_destino / f"glofas_{anio}.nc.lock"
    try:
        ruta_lock.open("x").close()
    except FileExistsError:
        print(f"[Omitido] {anio} lo está descargando otro proceso.", flush=True)
        return ruta_nc

    ruta_tmp = carpeta_destino / f"glofas_{anio}.nc.tmp"
    solicitud = construir_solicitud_anual(anio)
    print(f"[Descargando] GloFAS {anio} -> {ruta_nc.name}...", flush=True)
    # El .lock se borra también si el servidor rechaza la solicitud, para que otro proceso pueda pedir ese año
    try:
        cliente.retrieve(DATASET_GLOFAS, solicitud).download(str(ruta_tmp))
        ruta_tmp.replace(ruta_nc)
    finally:
        ruta_lock.unlink()
    print(f"[OK] {ruta_nc.name} descargado.", flush=True)
    return ruta_nc


def detectar_nombres_dimensiones(da: xr.DataArray) -> tuple[str, str, str]:
    """Identifica los nombres de las dimensiones de tiempo, latitud y longitud."""
    dim_tiempo = ""
    for candidata in ("valid_time", "time"):
        if candidata in da.dims:
            dim_tiempo = candidata
            break

    dim_lat = ""
    for candidata in ("latitude", "lat"):
        if candidata in da.dims:
            dim_lat = candidata
            break

    dim_lon = ""
    for candidata in ("longitude", "lon"):
        if candidata in da.dims:
            dim_lon = candidata
            break

    if not dim_tiempo or not dim_lat or not dim_lon:
        raise ValueError(
            f"Faltan dimensiones esperadas en el DataArray: dims={tuple(da.dims)}"
        )
    return dim_tiempo, dim_lat, dim_lon


def _reducir_dimensiones_unitarias(
    da: xr.DataArray,
    dim_lat: str,
    dim_lon: str,
) -> xr.DataArray:
    """Elimina dimensiones auxiliares de tamaño 1 distintas de latitud y longitud."""
    resultado = da
    for dim in list(resultado.dims):
        if dim in (dim_lat, dim_lon):
            continue
        if resultado.sizes[dim] != 1:
            raise ValueError(
                f"Dimensión inesperada '{dim}' con tamaño {resultado.sizes[dim]}."
            )
        resultado = resultado.isel({dim: 0}, drop=True)
    return resultado.transpose(dim_lat, dim_lon)


def seleccionar_celda_mayor_caudal(
    da: xr.DataArray,
    lat_objetivo: float,
    lon_objetivo: float,
    ventana_grados: float = VENTANA_GRADOS,
) -> tuple[float, float]:
    """Selecciona la celda (lat, lon) con mayor caudal medio en una ventana alrededor del punto.

    Es una función pura sobre ``xr.DataArray`` para permitir pruebas unitarias sin archivos NetCDF.
    """
    dim_tiempo, dim_lat, dim_lon = detectar_nombres_dimensiones(da)
    vals_lat = np.asarray(da[dim_lat].values, dtype=float)
    vals_lon = np.asarray(da[dim_lon].values, dtype=float)

    tolerancia = ventana_grados + 1e-9
    mascara_lat = np.abs(vals_lat - lat_objetivo) <= tolerancia
    mascara_lon = np.abs(vals_lon - lon_objetivo) <= tolerancia

    if not np.any(mascara_lat) or not np.any(mascara_lon):
        raise ValueError(
            f"No hay celdas dentro de +-{ventana_grados} grados alrededor de "
            f"({lat_objetivo}, {lon_objetivo})."
        )

    subventana = da.isel({dim_lat: mascara_lat, dim_lon: mascara_lon})
    caudal_medio = subventana.mean(dim=dim_tiempo, skipna=True)
    caudal_2d = _reducir_dimensiones_unitarias(caudal_medio, dim_lat, dim_lon)
    matriz = caudal_2d.to_numpy()

    if bool(np.all(np.isnan(matriz))):
        raise ValueError(
            f"Todas las celdas alrededor de ({lat_objetivo}, {lon_objetivo}) tienen NaN."
        )

    indice_plano = int(np.nanargmax(matriz))
    idx_lat, idx_lon = np.unravel_index(indice_plano, matriz.shape)
    lat_elegida = float(caudal_2d[dim_lat].values[idx_lat])
    lon_elegida = float(caudal_2d[dim_lon].values[idx_lon])
    return lat_elegida, lon_elegida


def extraer_variable_caudal(ds: xr.Dataset) -> xr.DataArray:
    """Obtiene el DataArray de caudal del Dataset NetCDF de GloFAS."""
    variables = list(ds.data_vars)
    if len(variables) != 1:
        raise ValueError(f"No se pudo identificar la variable de caudal en {variables}.")
    da = ds[variables[0]]
    # EWDS entrega longitudes de 0 a 360; se pasan a -180..180 como las coordenadas de PUNTOS_GLOFAS
    if "longitude" in da.coords and float(da["longitude"].max()) > 180:
        longitudes = ((da["longitude"] + 180) % 360) - 180
        da = da.assign_coords(longitude=longitudes)
    return da


def elegir_celdas_puntos(
    ruta_primer_nc: Path,
    puntos: dict[str, tuple[float, float]],
    ventana_grados: float = VENTANA_GRADOS,
) -> dict[str, tuple[float, float]]:
    """Determina la celda óptima para cada punto usando el primer archivo anual."""
    celdas: dict[str, tuple[float, float]] = {}
    with xr.open_dataset(ruta_primer_nc, engine="netcdf4") as ds:
        da = extraer_variable_caudal(ds)
        for nombre, (lat_obj, lon_obj) in puntos.items():
            lat_sel, lon_sel = seleccionar_celda_mayor_caudal(
                da,
                lat_obj,
                lon_obj,
                ventana_grados=ventana_grados,
            )
            celdas[nombre] = (lat_sel, lon_sel)
            print(
                f"[Celda] {nombre}: objetivo=({lat_obj:.2f}, {lon_obj:.2f}) -> "
                f"elegida=({lat_sel:.4f}, {lon_sel:.4f})",
                flush=True,
            )
    return celdas


def extraer_serie_anual(
    ruta_nc: Path,
    celdas: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    """Extrae las series diarias de un archivo NetCDF anual para las celdas elegidas."""
    with xr.open_dataset(ruta_nc, engine="netcdf4") as ds:
        da = extraer_variable_caudal(ds)
        dim_tiempo, dim_lat, dim_lon = detectar_nombres_dimensiones(da)
        # valid_time marca el final de las 24 h acumuladas: el caudal de las 00:00 del día D es la media del día D-1
        fechas = pd.to_datetime(da[dim_tiempo].values).normalize() - pd.Timedelta(days=1)

        series: dict[str, np.ndarray] = {}
        for nombre, (lat_sel, lon_sel) in celdas.items():
            punto = da.sel(
                {dim_lat: lat_sel, dim_lon: lon_sel},
                method="nearest",
                tolerance=1e-4,
            )
            for dim in list(punto.dims):
                if dim != dim_tiempo:
                    punto = punto.isel({dim: 0}, drop=True)
            series[nombre] = np.asarray(punto.to_numpy(), dtype=float)

    tabla = pd.DataFrame(series, index=fechas)
    tabla.index.name = "Fecha"
    return tabla


def listar_archivos_anuales(
    carpeta_glofas: Path,
    inicio: int,
    fin: int,
) -> list[Path]:
    """Lista en orden los archivos NetCDF anuales existentes entre inicio y fin."""
    archivos: list[Path] = []
    for anio in range(inicio, fin + 1):
        ruta = carpeta_glofas / f"glofas_{anio}.nc"
        if ruta.exists():
            archivos.append(ruta)
    return archivos


def extraer_todos_los_anios(
    carpeta_glofas: Path,
    inicio: int,
    fin: int,
    ruta_salida: Path,
) -> pd.DataFrame:
    """Extrae todos los NetCDF disponibles en el rango y guarda el CSV consolidado."""
    archivos = listar_archivos_anuales(carpeta_glofas, inicio, fin)
    if not archivos:
        raise FileNotFoundError(
            f"No se encontraron archivos glofas_<año>.nc en {carpeta_glofas} "
            f"para el rango {inicio}-{fin}."
        )

    celdas = elegir_celdas_puntos(archivos[0], PUNTOS_GLOFAS, VENTANA_GRADOS)
    tablas_anuales: list[pd.DataFrame] = []
    for ruta in archivos:
        tabla_anio = extraer_serie_anual(ruta, celdas)
        tablas_anuales.append(tabla_anio)
        print(f"[Extraído] {ruta.name}: {len(tabla_anio)} días.", flush=True)

    consolidado = pd.concat(tablas_anuales)
    consolidado = consolidado.sort_index()
    consolidado = consolidado.loc[~consolidado.index.duplicated(keep="first")]
    consolidado.index.name = "Fecha"

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    consolidado.round(3).to_csv(ruta_salida, date_format="%Y-%m-%d")
    print(
        f"[Guardado] {ruta_salida} con forma {consolidado.shape} "
        f"({consolidado.index.min().date()} a {consolidado.index.max().date()}).",
        flush=True,
    )
    return consolidado


def parsear_argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    """Configura y analiza los argumentos de línea de comandos."""
    fin_defecto = ultimo_anio_completo()
    analizador = argparse.ArgumentParser(
        description="Descarga caudales GloFAS v4 (EWDS) y extrae series diarias para el Orinoco."
    )
    analizador.add_argument(
        "--inicio",
        type=int,
        default=PRIMER_ANIO_DEFECTO,
        help=f"Año inicial a descargar/extraer (por defecto: {PRIMER_ANIO_DEFECTO}).",
    )
    analizador.add_argument(
        "--fin",
        type=int,
        default=fin_defecto,
        help=f"Año final a descargar/extraer (por defecto: {fin_defecto}).",
    )
    analizador.add_argument(
        "--del-mas-reciente",
        action="store_true",
        help="Descarga del año más reciente al más antiguo.",
    )
    analizador.add_argument(
        "--solo-extraer",
        action="store_true",
        help="Omite la descarga EWDS y solo extrae los archivos .nc ya presentes.",
    )
    return analizador.parse_args(argv)


def main() -> None:
    """Punto de entrada principal para descarga y extracción de GloFAS v4."""
    args = parsear_argumentos()
    if args.inicio > args.fin:
        raise ValueError(f"--inicio ({args.inicio}) no puede ser mayor que --fin ({args.fin}).")

    if not args.solo_extraer:
        cliente = cdsapi.Client()
        anios = list(range(args.inicio, args.fin + 1))
        if args.del_mas_reciente:
            anios.reverse()
        for anio in anios:
            descargar_anio_glofas(cliente, anio, CARPETA_GLOFAS)

    extraer_todos_los_anios(CARPETA_GLOFAS, args.inicio, args.fin, RUTA_SALIDA_CAUDALES)


if __name__ == "__main__":
    main()
