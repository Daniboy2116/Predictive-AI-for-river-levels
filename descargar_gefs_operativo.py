"""Lluvia pronosticada por el GEFS OPERATIVO (miembro de control c00) por subcuenca, 2020 en adelante.

Completa a data/gefs_lluvia_pronosticada.csv (reforecast 2000-2019, descargar_gefs_reforecast.py) con el mismo formato:
una fila por fecha de emisión (00 UTC) y columnas <Subcuenca>_d01..d16 (d01 = el propio día t).
Fuente: bucket público noaa-gefs-pds (AWS). Hasta el 2020-09-22 corre GEFS v11 (rejilla 1°); desde el 2020-09-23,
GEFS v12 (0,5°), el mismo modelo del reforecast. Cada plazo está en su propio archivo; con el .idx se baja solo el
mensaje APCP de 6 h que termina en ese plazo (unos cientos de KB por archivo).

Ejecutar:  python descargar_gefs_operativo.py --inicio 2020-01-01 --fin 2026-12-07 --salida data/gefs_operativo.csv
"""
import argparse
from datetime import date
from pathlib import Path

import pandas as pd

import descargar_gefs_reforecast as reforecast
from src.configuracion import CAJAS_SUBCUENCAS

URL_BUCKET = "https://noaa-gefs-pds.s3.amazonaws.com"
INICIO_V12 = date(2020, 9, 23)
HORAS_PLAZO = range(6, reforecast.DIAS_PRONOSTICO * reforecast.HORAS_POR_DIA + 1, 6)
RUTA_SALIDA_DEFECTO = reforecast.CARPETA_PROYECTO / "data" / "gefs_operativo.csv"


def url_plazo(fecha: date, hora: int) -> str:
    """URL del archivo GRIB2 del miembro de control para una fecha de emisión y un plazo en horas."""
    dia = fecha.strftime("%Y%m%d")
    if fecha < INICIO_V12:
        return f"{URL_BUCKET}/gefs.{dia}/00/pgrb2a/gec00.t00z.pgrb2af{hora:02d}"
    return f"{URL_BUCKET}/gefs.{dia}/00/atmos/pgrb2ap5/gec00.t00z.pgrb2a.0p50.f{hora:03d}"


def rango_apcp(texto_idx: str, hora: int) -> tuple[int, int | None]:
    """Bytes del mensaje APCP acumulado en las 6 h que terminan en `hora` (fin = inicio del mensaje siguiente - 1)."""
    lineas = [linea for linea in texto_idx.splitlines() if linea.strip()]
    buscado = f":APCP:surface:{hora - 6}-{hora} hour acc"
    for posicion, linea in enumerate(lineas):
        if buscado in linea:
            inicio = int(linea.split(":")[1])
            if posicion + 1 < len(lineas):
                return inicio, int(lineas[posicion + 1].split(":")[1]) - 1
            return inicio, None
    raise ValueError(f"No hay APCP {hora - 6}-{hora} h en el índice")


def descargar_y_procesar_fecha(fecha: date) -> dict[str, object]:
    """Baja los 64 mensajes APCP de 6 h (plazos 6..384 h), los promedia por subcuenca y los agrega por día de plazo."""
    contenido = bytearray()
    for hora in HORAS_PLAZO:
        url = url_plazo(fecha, hora)
        inicio, fin = rango_apcp(reforecast._peticion_http_get(url + ".idx").text, hora)
        rango = f"bytes={inicio}-{fin}" if fin is not None else f"bytes={inicio}-"
        contenido.extend(reforecast._peticion_http_get(url, headers={"Range": rango}).content)
    medias_6h = reforecast.decodificar_y_promediar_tramo(bytes(contenido), CAJAS_SUBCUENCAS)
    if sorted(int(h) for h in medias_6h.index) != list(HORAS_PLAZO):
        raise ValueError(f"Pasos incompletos para {fecha.isoformat()}")
    fila: dict[str, object] = {"Fecha_emision": fecha.isoformat()}
    fila.update(reforecast.agregar_a_dias_de_plazo(medias_6h))
    return fila


def main() -> None:
    """Descarga reanudable en paralelo, reutilizando el motor del descargador del reforecast."""
    analizador = argparse.ArgumentParser(description="Lluvia pronosticada por el GEFS operativo (c00) por subcuenca.")
    analizador.add_argument("--inicio", type=date.fromisoformat, default=date(2020, 1, 1))
    analizador.add_argument("--fin", type=date.fromisoformat, default=date.today())
    analizador.add_argument("--hilos", type=int, default=reforecast.HILOS_DEFECTO)
    analizador.add_argument("--salida", type=Path, default=RUTA_SALIDA_DEFECTO)
    argumentos = analizador.parse_args()
    reforecast.ejecutar_descarga(argumentos.inicio, argumentos.fin, argumentos.hilos, argumentos.salida,
                                 procesar_fecha=descargar_y_procesar_fecha)


if __name__ == "__main__":
    main()
