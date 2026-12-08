"""Descarga y extracción de lluvia pronosticada diaria del NOAA GEFSv12 Reforecast.

Descarga los archivos GRIB2 del miembro de control (``c00``) desde el bucket público
de AWS S3 (``noaa-gefs-retrospective``, años 2000-2019, inicialización diaria 00 UTC)
para los dos tramos del pronóstico:
    - ``Days:1-10`` (resolución 0.25°, horas 0 a 240)
    - ``Days:10-16`` (resolución 0.50°, horas 240 a 384)

Para evitar descargar los acumulados solapados de 3 horas ni todo el archivo GRIB2,
se consulta primero el índice ``.idx``, se filtran únicamente los mensajes acumulados
de 6 horas que comienzan en múltiplo de 6 (``0-6``, ``6-12``, ..., ``378-384``) sin
duplicar el límite de las 240 horas, y se descargan solo sus rangos de bytes mediante
peticiones HTTP ``Range``.

Los mensajes se decodifican con ``xarray`` + ``cfgrib`` (``eccodes``), se convierten
las longitudes de ``0..360`` a ``-180..180``, se calcula la media espacial simple dentro
de cada caja de ``CAJAS_SUBCUENCAS`` (``src/configuracion.py``) y se acumulan los
intervalos de 6 horas en días de plazo ``k = 1..16``, donde el día ``k`` agrupa las
horas ``(24*(k-1), 24*k]``.

Ejemplos de uso:
    python descargar_gefs_reforecast.py --inicio 2015-06-01 --fin 2015-06-03
    python descargar_gefs_reforecast.py --inicio 2000-01-01 --fin 2019-12-31 --hilos 6
    python descargar_gefs_reforecast.py --salida data/gefs_lluvia_pronosticada.csv
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import re
import tempfile
import threading
import time

import numpy as np
import pandas as pd
import requests
import xarray as xr

from src.configuracion import CAJAS_SUBCUENCAS

CARPETA_PROYECTO = Path(__file__).resolve().parent
RUTA_SALIDA_DEFECTO = CARPETA_PROYECTO / "data" / "gefs_lluvia_pronosticada.csv"

URL_BASE_GEFS = "https://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast"
INICIO_REFORECAST = date(2000, 1, 1)
FIN_REFORECAST = date(2019, 12, 31)

HORAS_POR_DIA = 24
DIAS_PRONOSTICO = 16
HORA_CORTE_ARCHIVOS = 240  # Límite entre Days:1-10 (0-240 h) y Days:10-16 (240-384 h)
HILOS_DEFECTO = 4
LOTE_GUARDADO = 10
TIMEOUT_HTTP = 60
REINTENTOS_HTTP = 3

PATRON_INTERVALO_IDX = re.compile(r":(\d+)-(\d+)\s+hour\s+acc\b")

_SESION_HILO = threading.local()
_CANDADO_CFGRIB = threading.Lock()


class ArchivoNoDisponibleError(Exception):
    """Se lanza cuando un archivo .idx o .grib2 no existe en el bucket (HTTP 404)."""


@dataclass(frozen=True)
class MensajeGrib:
    """Representa un mensaje APCP en un archivo ``.idx`` y su rango de bytes."""

    numero: int
    hora_inicio: int
    hora_fin: int
    byte_inicio: int
    byte_fin: int | None


def construir_urls_tramo(fecha: date, tramo: str) -> tuple[str, str]:
    """Construye las URLs del ``.grib2`` y su ``.idx`` para una fecha y tramo dados."""
    fecha_iso = fecha.strftime("%Y%m%d")
    url_grib = (
        f"{URL_BASE_GEFS}/{fecha.year:04d}/{fecha_iso}00/c00/"
        f"{tramo}/apcp_sfc_{fecha_iso}00_c00.grib2"
    )
    return url_grib, f"{url_grib}.idx"


def parsear_idx(texto_idx: str) -> list[MensajeGrib]:
    """Analiza el texto de un archivo ``.idx`` y calcula el rango de bytes de cada mensaje.

    El fin de cada mensaje es el offset del mensaje siguiente menos 1; para el último
    mensaje del archivo ``byte_fin`` queda como ``None`` (hasta el final del archivo).
    """
    entradas_crudas: list[tuple[int, int, int, int]] = []
    for numero_linea, linea in enumerate(texto_idx.splitlines(), start=1):
        linea_limpia = linea.strip()
        if not linea_limpia:
            continue

        partes = linea_limpia.split(":")
        if len(partes) < 6:
            raise ValueError(f"Línea .idx con formato inesperado ({numero_linea}): {linea_limpia}")

        coincidencia = PATRON_INTERVALO_IDX.search(linea_limpia)
        if coincidencia is None:
            raise ValueError(
                f"No se encontró el intervalo de acumulación en línea {numero_linea}: {linea_limpia}"
            )

        numero_msg = int(partes[0])
        byte_inicio = int(partes[1])
        hora_inicio = int(coincidencia.group(1))
        hora_fin = int(coincidencia.group(2))
        entradas_crudas.append((numero_msg, hora_inicio, hora_fin, byte_inicio))

    mensajes: list[MensajeGrib] = []
    for indice, (numero_msg, hora_inicio, hora_fin, byte_inicio) in enumerate(entradas_crudas):
        if indice + 1 < len(entradas_crudas):
            byte_fin: int | None = entradas_crudas[indice + 1][3] - 1
        else:
            byte_fin = None
        mensajes.append(
            MensajeGrib(
                numero=numero_msg,
                hora_inicio=hora_inicio,
                hora_fin=hora_fin,
                byte_inicio=byte_inicio,
                byte_fin=byte_fin,
            )
        )
    return mensajes


def seleccionar_mensajes_6h(
    mensajes: list[MensajeGrib],
    hora_min: int | None = None,
    hora_max: int | None = None,
) -> list[MensajeGrib]:
    """Filtra únicamente los acumulados de 6 horas que inician en múltiplo de 6.

    Descarta los acumulados de 3 h solapados (p. ej. ``0-3``, ``6-9``) y evita duplicar
    el límite de las 240 horas al restringir cada archivo a su ventana ``[hora_min, hora_max]``.
    """
    seleccionados: list[MensajeGrib] = []
    intervalos_vistos: set[tuple[int, int]] = set()

    for mensaje in mensajes:
        duracion = mensaje.hora_fin - mensaje.hora_inicio
        if duracion != 6 or mensaje.hora_inicio % 6 != 0:
            continue
        if hora_min is not None and mensaje.hora_inicio < hora_min:
            continue
        if hora_max is not None and mensaje.hora_fin > hora_max:
            continue

        clave = (mensaje.hora_inicio, mensaje.hora_fin)
        if clave in intervalos_vistos:
            continue
        intervalos_vistos.add(clave)
        seleccionados.append(mensaje)

    return seleccionados


def compactar_rangos_bytes(mensajes: list[MensajeGrib]) -> list[tuple[int, int | None]]:
    """Agrupa mensajes contiguos en un solo rango HTTP para reducir peticiones.

    En ``Days:1-10`` los mensajes de 6 h están intercalados con los de 3 h, por lo que
    permanecen separados; en ``Days:10-16`` todos los mensajes de 6 h son contiguos y se
    descargan en una única petición ``Range``.
    """
    if not mensajes:
        return []

    ordenados = sorted(mensajes, key=lambda m: m.byte_inicio)
    rangos: list[tuple[int, int | None]] = []
    inicio_actual = ordenados[0].byte_inicio
    fin_actual = ordenados[0].byte_fin

    for mensaje in ordenados[1:]:
        if fin_actual is not None and mensaje.byte_inicio == fin_actual + 1:
            fin_actual = mensaje.byte_fin
        else:
            rangos.append((inicio_actual, fin_actual))
            inicio_actual = mensaje.byte_inicio
            fin_actual = mensaje.byte_fin

    rangos.append((inicio_actual, fin_actual))
    return rangos


def _obtener_sesion_http() -> requests.Session:
    """Devuelve una sesión ``requests`` reutilizable por hilo para aprovechar keep-alive."""
    sesion = getattr(_SESION_HILO, "sesion", None)
    if sesion is None:
        sesion = requests.Session()
        _SESION_HILO.sesion = sesion
    return sesion


def _peticion_http_get(
    url: str,
    headers: dict[str, str] | None = None,
) -> requests.Response:
    """Ejecuta GET con reintentos ante fallos transitorios y excepción dedicada en 404."""
    sesion = _obtener_sesion_http()
    ultimo_error: Exception | None = None

    for intento in range(REINTENTOS_HTTP):
        try:
            respuesta = sesion.get(url, headers=headers, timeout=TIMEOUT_HTTP)
        except (requests.Timeout, requests.ConnectionError) as exc:
            ultimo_error = exc
        else:
            if respuesta.status_code == 404:
                raise ArchivoNoDisponibleError(url)
            if respuesta.status_code in (500, 502, 503, 504):
                ultimo_error = requests.HTTPError(
                    f"HTTP {respuesta.status_code} al consultar {url}",
                    response=respuesta,
                )
            else:
                respuesta.raise_for_status()
                return respuesta

        if intento + 1 < REINTENTOS_HTTP:
            time.sleep(2**intento)

    raise RuntimeError(f"Error tras {REINTENTOS_HTTP} intentos al descargar {url}: {ultimo_error}")


def descargar_mensajes_grib(url_grib: str, mensajes: list[MensajeGrib]) -> bytes:
    """Descarga únicamente los bytes de los mensajes seleccionados mediante HTTP ``Range``."""
    rangos = compactar_rangos_bytes(mensajes)
    buffer = bytearray()

    for byte_inicio, byte_fin in rangos:
        valor_range = (
            f"bytes={byte_inicio}-{byte_fin}"
            if byte_fin is not None
            else f"bytes={byte_inicio}-"
        )
        respuesta = _peticion_http_get(url_grib, headers={"Range": valor_range})
        buffer.extend(respuesta.content)

    return bytes(buffer)


def convertir_longitudes_180(da: xr.DataArray) -> xr.DataArray:
    """Convierte la coordenada ``longitude`` de ``0..360`` a ``-180..180``."""
    if "longitude" in da.coords and float(da["longitude"].max()) > 180.0:
        longitudes = ((da["longitude"] + 180.0) % 360.0) - 180.0
        da = da.assign_coords(longitude=longitudes)
    return da


def extraer_variable_precipitacion(ds: xr.Dataset) -> xr.DataArray:
    """Extrae el DataArray de precipitación total y normaliza sus coordenadas."""
    if "tp" in ds.data_vars:
        da = ds["tp"]
    elif len(ds.data_vars) == 1:
        da = ds[list(ds.data_vars)[0]]
    else:
        raise ValueError(f"No se pudo identificar la variable de precipitación en {list(ds.data_vars)}.")

    da = convertir_longitudes_180(da)
    if "step" not in da.dims and "step" in da.coords:
        da = da.expand_dims("step")
    return da


def calcular_medias_subcuencas_por_paso(
    da: xr.DataArray,
    cajas: dict[str, tuple[float, float, float, float]] = CAJAS_SUBCUENCAS,
) -> pd.DataFrame:
    """Calcula la media espacial simple (mm) dentro de cada caja para cada paso de 6 h."""
    if "step" not in da.dims:
        raise ValueError(f"El DataArray debe tener dimensión 'step'; dims={tuple(da.dims)}")

    lats = np.asarray(da["latitude"].values, dtype=float)
    lons = np.asarray(da["longitude"].values, dtype=float)
    horas_fin = np.rint(da["step"].values / np.timedelta64(1, "h")).astype(int)

    medias: dict[str, np.ndarray] = {}
    for nombre, (lat_min, lat_max, lon_min, lon_max) in cajas.items():
        # Usamos máscaras booleanas porque GEFS trae latitudes descendentes y longitudes envueltas tras pasar a -180..180
        mascara_lat = (lats >= lat_min - 1e-9) & (lats <= lat_max + 1e-9)
        mascara_lon = (lons >= lon_min - 1e-9) & (lons <= lon_max + 1e-9)

        if not np.any(mascara_lat) or not np.any(mascara_lon):
            raise ValueError(
                f"La caja de '{nombre}' ({lat_min}, {lat_max}, {lon_min}, {lon_max}) "
                "no cubre ninguna celda de la grilla."
            )

        subcaja = da.isel(latitude=mascara_lat, longitude=mascara_lon)
        serie = subcaja.mean(dim=("latitude", "longitude"), skipna=True)
        medias[nombre] = np.asarray(serie.to_numpy(), dtype=float)

    tabla = pd.DataFrame(medias, index=pd.Index(horas_fin, name="hora_fin"))
    return tabla.sort_index()


def decodificar_y_promediar_tramo(
    contenido_grib: bytes,
    cajas: dict[str, tuple[float, float, float, float]] = CAJAS_SUBCUENCAS,
) -> pd.DataFrame:
    """Decodifica un buffer GRIB2 en archivo temporal con ``cfgrib`` y promedia cada subcuenca."""
    with tempfile.TemporaryDirectory() as carpeta_tmp:
        ruta_grib = Path(carpeta_tmp) / "tramo.grib2"
        ruta_grib.write_bytes(contenido_grib)

        # eccodes no garantiza seguridad entre hilos al abrir archivos GRIB2 en paralelo
        with _CANDADO_CFGRIB:
            with xr.open_dataset(
                ruta_grib,
                engine="cfgrib",
                backend_kwargs={"indexpath": ""},
            ) as ds:
                da = extraer_variable_precipitacion(ds)
                return calcular_medias_subcuencas_por_paso(da, cajas)


def agregar_a_dias_de_plazo(
    medias_6h: pd.DataFrame,
    dias: int = DIAS_PRONOSTICO,
) -> dict[str, float]:
    """Suma los acumulados de 6 horas en días de plazo ``k = 1..dias``.

    El día ``k`` agrupa las horas ``(24*(k-1), 24*k]`` (por ejemplo, el día 1 suma
    los intervalos con fin en las horas 6, 12, 18 y 24). Devuelve un diccionario plano
    con claves ``<Subcuenca>_d<kk>``.
    """
    if medias_6h.index.duplicated().any():
        duplicadas = sorted(set(medias_6h.index[medias_6h.index.duplicated()].tolist()))
        raise ValueError(f"Se encontraron horas de plazo duplicadas: {duplicadas}")

    horas = np.asarray(medias_6h.index, dtype=int)
    if np.any(horas <= 0) or np.any(horas > dias * HORAS_POR_DIA):
        fuera_rango = horas[(horas <= 0) | (horas > dias * HORAS_POR_DIA)].tolist()
        raise ValueError(f"Hay horas fuera del rango (0, {dias * HORAS_POR_DIA}]: {fuera_rango}")

    fila: dict[str, float] = {}
    for subcuenca in medias_6h.columns:
        for dia in range(1, dias + 1):
            limite_inf = HORAS_POR_DIA * (dia - 1)
            limite_sup = HORAS_POR_DIA * dia
            mascara = (horas > limite_inf) & (horas <= limite_sup)
            columna = f"{subcuenca}_d{dia:02d}"
            if not np.any(mascara):
                fila[columna] = float("nan")
            else:
                fila[columna] = float(medias_6h.loc[mascara, subcuenca].sum())
    return fila


def tramo_extendido_para_fecha(fecha: date) -> str:
    """Devuelve la carpeta del segundo tramo según el calendario oficial de GEFSv12.

    Los miércoles (``weekday() == 2``) GEFSv12 emite pronósticos a 35 días bajo
    ``Days:10-35`` en lugar de ``Days:10-16``; el filtro hasta 384 h en el ``.idx``
    descarga únicamente los bytes correspondientes a los días 11 a 16.
    """
    return "Days:10-35" if fecha.weekday() == 2 else "Days:10-16"


def descargar_y_procesar_fecha(
    fecha: date,
    cajas: dict[str, tuple[float, float, float, float]] = CAJAS_SUBCUENCAS,
) -> dict[str, object]:
    """Descarga el tramo 1-10 y el tramo extendido (10-16 o 10-35) para una fecha y devuelve su fila."""
    tramos = [
        ("Days:1-10", 0, HORA_CORTE_ARCHIVOS),
        (tramo_extendido_para_fecha(fecha), HORA_CORTE_ARCHIVOS, DIAS_PRONOSTICO * HORAS_POR_DIA),
    ]

    tablas_tramos: list[pd.DataFrame] = []
    for tramo, hora_min, hora_max in tramos:
        url_grib, url_idx = construir_urls_tramo(fecha, tramo)
        respuesta_idx = _peticion_http_get(url_idx)
        todos_los_mensajes = parsear_idx(respuesta_idx.text)
        mensajes_6h = seleccionar_mensajes_6h(
            todos_los_mensajes,
            hora_min=hora_min,
            hora_max=hora_max,
        )
        if not mensajes_6h:
            raise ValueError(f"Sin mensajes de 6 h válidos en {url_idx}")

        contenido_grib = descargar_mensajes_grib(url_grib, mensajes_6h)
        tabla_tramo = decodificar_y_promediar_tramo(contenido_grib, cajas)
        tablas_tramos.append(tabla_tramo)

    medias_completas = pd.concat(tablas_tramos).sort_index()
    horas_esperadas = set(range(6, DIAS_PRONOSTICO * HORAS_POR_DIA + 1, 6))
    horas_obtenidas = set(int(h) for h in medias_completas.index)
    if horas_obtenidas != horas_esperadas:
        faltantes = sorted(horas_esperadas - horas_obtenidas)
        sobrantes = sorted(horas_obtenidas - horas_esperadas)
        raise ValueError(
            f"Pasos incompletos para {fecha.isoformat()}: faltantes={faltantes}, sobrantes={sobrantes}"
        )

    fila: dict[str, object] = {"Fecha_emision": fecha.isoformat()}
    fila.update(agregar_a_dias_de_plazo(medias_completas, dias=DIAS_PRONOSTICO))
    return fila


def columnas_salida(
    subcuencas: list[str] | tuple[str, ...] | dict[str, object] = CAJAS_SUBCUENCAS,
    dias: int = DIAS_PRONOSTICO,
) -> list[str]:
    """Devuelve la lista ordenada de columnas del CSV de salida en formato ancho."""
    nombres = list(subcuencas.keys()) if isinstance(subcuencas, dict) else list(subcuencas)
    return ["Fecha_emision"] + [
        f"{subcuenca}_d{dia:02d}" for subcuenca in nombres for dia in range(1, dias + 1)
    ]


def generar_rango_fechas(inicio: date, fin: date) -> list[date]:
    """Genera la lista diaria inclusiva de fechas entre ``inicio`` y ``fin``."""
    total_dias = (fin - inicio).days + 1
    return [inicio + timedelta(days=desplazamiento) for desplazamiento in range(total_dias)]


def leer_fechas_existentes(ruta_salida: Path) -> set[str]:
    """Lee las fechas de emisión ya presentes en un CSV existente para reanudar sin repetir."""
    if not ruta_salida.exists() or ruta_salida.stat().st_size == 0:
        return set()
    df_fechas = pd.read_csv(ruta_salida, usecols=["Fecha_emision"], dtype={"Fecha_emision": str})
    return set(df_fechas["Fecha_emision"].dropna().astype(str))


def guardar_lote_csv(
    ruta_salida: Path,
    filas: list[dict[str, object]],
    columnas: list[str],
) -> None:
    """Añade un lote de filas al CSV de salida sin perder lo ya escrito si se interrumpe."""
    if not filas:
        return

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    df_lote = pd.DataFrame(filas, columns=columnas)
    cols_numericas = [col for col in columnas if col != "Fecha_emision"]
    df_lote[cols_numericas] = df_lote[cols_numericas].round(3)

    escribir_cabecera = not ruta_salida.exists() or ruta_salida.stat().st_size == 0
    df_lote.to_csv(ruta_salida, mode="a", header=escribir_cabecera, index=False)


def ordenar_y_deduplicar_csv(ruta_salida: Path, columnas: list[str]) -> pd.DataFrame:
    """Ordena el CSV final por ``Fecha_emision``, elimina duplicados y guarda de forma atómica."""
    df = pd.read_csv(ruta_salida, dtype={"Fecha_emision": str})
    df = df.drop_duplicates(subset=["Fecha_emision"], keep="last")
    df = df.sort_values("Fecha_emision").reset_index(drop=True)
    df = df[columnas]

    cols_numericas = [col for col in columnas if col != "Fecha_emision"]
    df[cols_numericas] = df[cols_numericas].round(3)

    ruta_tmp = ruta_salida.with_suffix(".csv.tmp")
    df.to_csv(ruta_tmp, index=False)
    ruta_tmp.replace(ruta_salida)
    return df


def ejecutar_descarga(
    inicio: date,
    fin: date,
    hilos: int,
    ruta_salida: Path,
    lote_guardado: int = LOTE_GUARDADO,
    procesar_fecha=None,
) -> tuple[pd.DataFrame | None, list[str]]:
    """Ejecuta la descarga paralela reanudable y devuelve el DataFrame final y las fechas 404."""
    if inicio > fin:
        raise ValueError(f"--inicio ({inicio}) no puede ser mayor que --fin ({fin}).")
    if hilos < 1:
        raise ValueError(f"--hilos debe ser >= 1, se recibió {hilos}.")

    columnas = columnas_salida(CAJAS_SUBCUENCAS, DIAS_PRONOSTICO)
    fechas_objetivo = generar_rango_fechas(inicio, fin)
    fechas_existentes = leer_fechas_existentes(ruta_salida)
    fechas_pendientes = [f for f in fechas_objetivo if f.isoformat() not in fechas_existentes]

    print(
        f"[Inicio] Rango {inicio.isoformat()}..{fin.isoformat()} "
        f"({len(fechas_objetivo)} fechas, {len(fechas_pendientes)} pendientes, {hilos} hilos).",
        flush=True,
    )

    if procesar_fecha is None:
        procesar_fecha = descargar_y_procesar_fecha  # descargar_gefs_operativo.py pasa su propia función
    fechas_404: list[str] = []
    lote_filas: list[dict[str, object]] = []
    completadas = 0

    if fechas_pendientes:
        with ThreadPoolExecutor(max_workers=hilos) as ejecutor:
            futuros = {
                ejecutor.submit(procesar_fecha, fecha): fecha
                for fecha in fechas_pendientes
            }
            try:
                for futuro in as_completed(futuros):
                    fecha = futuros[futuro]
                    fecha_str = fecha.isoformat()
                    try:
                        fila = futuro.result()
                    except ArchivoNoDisponibleError as exc:
                        fechas_404.append(fecha_str)
                        print(f"[404] {fecha_str}: no existe en el bucket ({exc}).", flush=True)
                        continue
                    except (RuntimeError, ValueError, OSError) as exc:
                        # Un fallo puntual (red, GRIB corrupto) no debe tumbar una descarga de años: se reintenta al relanzar.
                        print(f"[Error] {fecha_str}: {exc}", flush=True)
                        continue

                    lote_filas.append(fila)
                    completadas += 1
                    print(
                        f"[OK] {fecha_str} ({completadas}/{len(fechas_pendientes)}).",
                        flush=True,
                    )

                    if len(lote_filas) >= lote_guardado:
                        guardar_lote_csv(ruta_salida, lote_filas, columnas)
                        print(
                            f"[Guardado parcial] +{len(lote_filas)} filas en {ruta_salida}.",
                            flush=True,
                        )
                        lote_filas.clear()
            finally:
                if lote_filas:
                    guardar_lote_csv(ruta_salida, lote_filas, columnas)
                    print(
                        f"[Guardado parcial] +{len(lote_filas)} filas en {ruta_salida}.",
                        flush=True,
                    )
                    lote_filas.clear()

    df_final: pd.DataFrame | None = None
    if ruta_salida.exists() and ruta_salida.stat().st_size > 0:
        df_final = ordenar_y_deduplicar_csv(ruta_salida, columnas)
        print(
            f"[Completado] {ruta_salida} con forma {df_final.shape} "
            f"({df_final['Fecha_emision'].min()} a {df_final['Fecha_emision'].max()}).",
            flush=True,
        )
    else:
        print("[Aviso] No se generaron filas nuevas.", flush=True)

    if fechas_404:
        fechas_404.sort()
        print(
            f"[Resumen 404] {len(fechas_404)} fechas no disponibles: {', '.join(fechas_404)}",
            flush=True,
        )

    return df_final, fechas_404


def parsear_argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    """Configura y analiza los argumentos de línea de comandos."""
    analizador = argparse.ArgumentParser(
        description=(
            "Descarga lluvia pronosticada de NOAA GEFSv12 Reforecast (c00) "
            "para las subcuencas del Orinoco."
        )
    )
    analizador.add_argument(
        "--inicio",
        type=date.fromisoformat,
        default=INICIO_REFORECAST,
        help=f"Fecha inicial AAAA-MM-DD (por defecto: {INICIO_REFORECAST.isoformat()}).",
    )
    analizador.add_argument(
        "--fin",
        type=date.fromisoformat,
        default=FIN_REFORECAST,
        help=f"Fecha final AAAA-MM-DD (por defecto: {FIN_REFORECAST.isoformat()}).",
    )
    analizador.add_argument(
        "--hilos",
        type=int,
        default=HILOS_DEFECTO,
        help=f"Número de descargas en paralelo con ThreadPoolExecutor (por defecto: {HILOS_DEFECTO}).",
    )
    analizador.add_argument(
        "--salida",
        type=Path,
        default=RUTA_SALIDA_DEFECTO,
        help=f"Ruta del CSV de salida (por defecto: {RUTA_SALIDA_DEFECTO}).",
    )
    return analizador.parse_args(argv)


def main() -> None:
    """Punto de entrada principal del descargador de GEFSv12 Reforecast."""
    args = parsear_argumentos()
    ejecutar_descarga(
        inicio=args.inicio,
        fin=args.fin,
        hilos=args.hilos,
        ruta_salida=args.salida,
    )


if __name__ == "__main__":
    main()
