"""Descarga y análisis de la serie temporal del nivel del embalse de Guri (NASA GWM / ex USDA G-REALM).

Nota sobre la fuente:
    El sitio original de USDA G-REALM (https://ipad.fas.usda.gov/cropexplorer/global_reservoir/)
    fue retirado y redirige oficialmente al portal NASA GWM (Global Water Measurements):
    https://earth.gsfc.nasa.gov/gwm/lake/Index, donde el embalse de Guri (ID 000432)
    mantiene la serie pública decadal en formato texto.

Genera ``data/guri_nivel.csv`` con columnas ``Fecha,guri_nivel_m`` manteniendo el paso
temporal nativo (~10 días) sin interpolación.

Dependencias externas necesarias (no agregadas a requirements.txt):
    - requests
    - pandas

Ejemplo de uso:
    python descargar_guri.py
    python descargar_guri.py --salida data/guri_nivel.csv
"""
import argparse
from pathlib import Path

import pandas as pd
import requests

CARPETA_PROYECTO = Path(__file__).resolve().parent
RUTA_SALIDA_GURI = CARPETA_PROYECTO / "data" / "guri_nivel.csv"
URL_GURI = "https://earth.gsfc.nasa.gov/gwm/timeseries/lake000432.10d.2.txt"

INDICE_COLUMNA_FECHA = 2
INDICE_COLUMNA_NIVEL_EGM2008 = 14
CENTINELA_FECHA_FALTANTE = "99999999"
UMBRAL_NIVEL_FALTANTE = 9000.0


def _es_linea_encabezado(linea: str) -> bool:
    """Indica si una línea pertenece al encabezado o comentarios del archivo GWM."""
    if not linea:
        return True
    if linea == "c" or linea.startswith("c "):
        return True
    if linea.startswith("Column "):
        return True
    if ":" in linea:
        return True
    return False


def parsear_serie_guri(texto: str) -> pd.DataFrame:
    """Analiza el contenido texto de GWM/G-REALM y devuelve un DataFrame limpio.

    Extrae la fecha calendario (columna 3) y la elevación en datum EGM2008 en metros
    sobre el nivel medio del mar (columna 15), descartando registros faltantes y
    promediando únicamente coincidencias exactas de fecha durante solapamientos entre
    satélites. No realiza interpolación temporal.
    """
    registros: list[dict[str, object]] = []
    for linea_bruta in texto.splitlines():
        linea = linea_bruta.strip()
        if _es_linea_encabezado(linea):
            continue

        partes = linea.split()
        if len(partes) <= INDICE_COLUMNA_NIVEL_EGM2008:
            continue

        fecha_txt = partes[INDICE_COLUMNA_FECHA]
        if fecha_txt == CENTINELA_FECHA_FALTANTE:
            continue
        if len(fecha_txt) != 8 or not fecha_txt.isdigit():
            continue

        nivel_m = float(partes[INDICE_COLUMNA_NIVEL_EGM2008])
        if nivel_m >= UMBRAL_NIVEL_FALTANTE:
            continue

        registros.append({"Fecha": fecha_txt, "guri_nivel_m": nivel_m})

    if not registros:
        raise ValueError("No se encontraron observaciones válidas en el archivo de Guri.")

    tabla = pd.DataFrame(registros)
    tabla["Fecha"] = pd.to_datetime(tabla["Fecha"], format="%Y%m%d")
    tabla = tabla.groupby("Fecha", as_index=False)["guri_nivel_m"].mean()
    tabla = tabla.sort_values("Fecha").reset_index(drop=True)
    tabla["guri_nivel_m"] = tabla["guri_nivel_m"].round(3)
    return tabla


def descargar_texto_guri(url: str, timeout: int = 30) -> str:
    """Descarga el archivo de serie temporal en texto plano desde NASA GWM."""
    respuesta = requests.get(url, timeout=timeout)
    respuesta.raise_for_status()
    return respuesta.text


def guardar_serie_guri(tabla: pd.DataFrame, ruta_salida: Path) -> None:
    """Guarda el DataFrame de niveles de Guri en formato CSV con fechas ISO."""
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(ruta_salida, index=False, date_format="%Y-%m-%d")


def parsear_argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    """Configura y analiza los argumentos de línea de comandos."""
    analizador = argparse.ArgumentParser(
        description="Descarga y procesa el nivel del embalse de Guri (NASA GWM / ex USDA G-REALM)."
    )
    analizador.add_argument(
        "--url",
        default=URL_GURI,
        help=f"URL pública del archivo de texto de Guri (por defecto: {URL_GURI}).",
    )
    analizador.add_argument(
        "--salida",
        type=Path,
        default=RUTA_SALIDA_GURI,
        help=f"Ruta del CSV de salida (por defecto: {RUTA_SALIDA_GURI}).",
    )
    analizador.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Tiempo máximo de espera HTTP en segundos (por defecto: 30).",
    )
    return analizador.parse_args(argv)


def main() -> None:
    """Punto de entrada principal para descargar y guardar el nivel de Guri."""
    args = parsear_argumentos()
    texto = descargar_texto_guri(args.url, timeout=args.timeout)
    tabla = parsear_serie_guri(texto)
    guardar_serie_guri(tabla, args.salida)
    print(
        f"[Guardado] {args.salida}: {len(tabla)} observaciones "
        f"({tabla['Fecha'].min().date()} a {tabla['Fecha'].max().date()}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
