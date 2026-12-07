"""Descarga índices climáticos mensuales (NOAA PSL) y diarios (MJO del BOM) sin cuenta.

Genera data/indices_climaticos.csv con frecuencia diaria desde 1981-01-01 hasta hoy y columnas:
    Fecha, nino34, soi, tna, amo, pdo, mjo_rmm1, mjo_rmm2, mjo_amplitud

Regla anti-fuga de información:
    - Los índices mensuales del mes M solo se conocen al cerrar el mes, por lo que se asignan
      a todos los días del mes M+1 (desplazamiento de un mes hacia adelante).
    - El índice diario MJO se conserva en su mismo día y se rellena hacia adelante como máximo 5 días.

Ejecutar:  python descargar_indices_climaticos.py
"""
import argparse
from pathlib import Path

import pandas as pd
import requests

from src.configuracion import CARPETA_PROYECTO

FECHA_INICIO_DEFECTO = "1981-01-01"
RUTA_INDICES = CARPETA_PROYECTO / "data" / "indices_climaticos.csv"
TIEMPO_ESPERA_DEFECTO = 30
MAX_DIAS_RELLENO_MJO = 5
UMBRAL_FALTANTE_MJO = 999.0

ENCABEZADOS_HTTP = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

URLS_MENSUALES_PSL = {
    "nino34": "https://psl.noaa.gov/data/correlation/nina34.data",
    "soi": "https://psl.noaa.gov/data/correlation/soi.data",
    "tna": "https://psl.noaa.gov/data/correlation/tna.data",
    "amo": "https://psl.noaa.gov/data/correlation/amon.us.data",
    "pdo": "https://psl.noaa.gov/data/correlation/pdo.data",
}

URL_MJO_BOM = "http://www.bom.gov.au/climate/mjo/graphics/rmm.74toRealtime.txt"
COLUMNAS_MJO = ["mjo_rmm1", "mjo_rmm2", "mjo_amplitud"]


def descargar_texto(url: str, tiempo_espera: int = TIEMPO_ESPERA_DEFECTO) -> str:
    """Descarga el contenido de texto de una URL usando cabeceras de navegador y tiempo de espera."""
    respuesta = requests.get(url, headers=ENCABEZADOS_HTTP, timeout=tiempo_espera)
    respuesta.raise_for_status()
    return respuesta.text


def es_numero(texto: str) -> bool:
    """Indica si una cadena puede convertirse a número flotante."""
    try:
        float(texto)
    except ValueError:
        return False
    return True


def parsear_serie_psl(texto: str) -> pd.Series:
    """Convierte el texto en formato NOAA PSL (.data) en una serie mensual con NaN en faltantes."""
    lineas = [linea.strip() for linea in texto.splitlines() if linea.strip()]
    if not lineas:
        raise ValueError("El texto PSL está vacío.")

    encabezado = lineas[0].split()
    if len(encabezado) < 2:
        raise ValueError("La primera línea del archivo PSL no contiene el rango de años.")
    anio_inicio = int(encabezado[0])
    anio_fin = int(encabezado[1])

    filas_anuales: list[tuple[int, list[float]]] = []
    codigo_faltante: float | None = None
    indice_linea = 1

    while indice_linea < len(lineas):
        partes = lineas[indice_linea].split()
        if len(partes) == 13 and partes[0].lstrip("-").isdigit():
            anio = int(partes[0])
            if anio_inicio <= anio <= anio_fin:
                valores_meses = [float(valor) for valor in partes[1:13]]
                filas_anuales.append((anio, valores_meses))
                indice_linea += 1
                continue
        break

    # El código de valor faltante aparece en las líneas posteriores a la tabla anual.
    while indice_linea < len(lineas):
        partes = lineas[indice_linea].split()
        if len(partes) == 1 and es_numero(partes[0]):
            codigo_faltante = float(partes[0])
            break
        indice_linea += 1

    fechas: list[pd.Timestamp] = []
    valores: list[float] = []
    for anio, valores_meses in filas_anuales:
        for mes, valor in enumerate(valores_meses, start=1):
            fechas.append(pd.Timestamp(year=anio, month=mes, day=1))
            if codigo_faltante is not None and abs(valor - codigo_faltante) <= 1e-6:
                valores.append(float("nan"))
            else:
                valores.append(valor)

    return pd.Series(valores, index=pd.DatetimeIndex(fechas), dtype=float).sort_index()


def parsear_mjo_bom(texto: str) -> pd.DataFrame:
    """Convierte el archivo diario RMM del BOM en un DataFrame indexado por fecha."""
    fechas: list[pd.Timestamp] = []
    registros: list[list[float]] = []

    for linea in texto.splitlines():
        partes = linea.split()
        if len(partes) < 7:
            continue
        if not (partes[0].isdigit() and partes[1].isdigit() and partes[2].isdigit()):
            continue

        anio = int(partes[0])
        mes = int(partes[1])
        dia = int(partes[2])
        brutos = [float(partes[3]), float(partes[4]), float(partes[6])]

        limpios: list[float] = []
        for valor in brutos:
            if abs(valor) >= UMBRAL_FALTANTE_MJO:
                limpios.append(float("nan"))
            else:
                limpios.append(valor)

        fechas.append(pd.Timestamp(year=anio, month=mes, day=dia))
        registros.append(limpios)

    tabla = pd.DataFrame(registros, index=pd.DatetimeIndex(fechas), columns=COLUMNAS_MJO, dtype=float)
    tabla = tabla.sort_index()
    return tabla[~tabla.index.duplicated(keep="last")]


def expandir_mensual_a_diario(
    serie_mensual: pd.Series,
    fechas_diarias: pd.DatetimeIndex,
) -> pd.Series:
    """Asigna el valor del mes M a todos los días del mes M+1 para evitar fuga de datos."""
    indice_mes_siguiente = serie_mensual.index + pd.DateOffset(months=1)
    serie_desplazada = pd.Series(
        serie_mensual.to_numpy(dtype=float),
        index=indice_mes_siguiente.to_period("M"),
    )
    periodos_diarios = fechas_diarias.to_period("M")
    valores = serie_desplazada.reindex(periodos_diarios).to_numpy(dtype=float)
    return pd.Series(valores, index=fechas_diarias, dtype=float)


def preparar_mjo_diario(
    mjo: pd.DataFrame,
    fechas_diarias: pd.DatetimeIndex,
    max_hueco_dias: int = MAX_DIAS_RELLENO_MJO,
) -> pd.DataFrame:
    """Reindexa el MJO diario y rellena huecos hacia adelante hasta un máximo de días."""
    if mjo.empty:
        return pd.DataFrame(index=fechas_diarias, columns=COLUMNAS_MJO, dtype=float)

    inicio_continuo = min(mjo.index.min(), fechas_diarias.min())
    fin_continuo = max(mjo.index.max(), fechas_diarias.max())
    rango_continuo = pd.date_range(inicio_continuo, fin_continuo, freq="D")

    mjo_relleno = mjo.reindex(rango_continuo).ffill(limit=max_hueco_dias)
    return mjo_relleno.reindex(fechas_diarias)


def construir_tabla_indices(
    series_mensuales: dict[str, pd.Series],
    mjo_diario: pd.DataFrame,
    fecha_inicio: str,
    fecha_fin: str,
) -> pd.DataFrame:
    """Combina los índices mensuales desplazados y el MJO diario en una tabla diaria."""
    fechas_diarias = pd.date_range(fecha_inicio, fecha_fin, freq="D")
    columnas: dict[str, pd.Series] = {}

    for nombre in URLS_MENSUALES_PSL:
        columnas[nombre] = expandir_mensual_a_diario(series_mensuales[nombre], fechas_diarias)

    mjo_preparado = preparar_mjo_diario(mjo_diario, fechas_diarias)
    for columna in COLUMNAS_MJO:
        columnas[columna] = mjo_preparado[columna]

    tabla = pd.DataFrame(columnas, index=fechas_diarias)
    tabla.index.name = "Fecha"
    return tabla


def parsear_argumentos() -> argparse.Namespace:
    """Define y lee los argumentos de la línea de comandos."""
    lector = argparse.ArgumentParser(
        description="Descarga índices climáticos mensuales y diarios sin fuga de información."
    )
    lector.add_argument(
        "--inicio",
        default=FECHA_INICIO_DEFECTO,
        help="Fecha inicial en formato YYYY-MM-DD (por defecto 1981-01-01)",
    )
    lector.add_argument(
        "--fin",
        default=None,
        help="Fecha final en formato YYYY-MM-DD (por defecto hoy)",
    )
    lector.add_argument(
        "--salida",
        type=Path,
        default=RUTA_INDICES,
        help="Ruta del archivo CSV de salida",
    )
    lector.add_argument(
        "--tiempo-espera",
        type=int,
        default=TIEMPO_ESPERA_DEFECTO,
        help="Tiempo máximo de espera HTTP en segundos",
    )
    return lector.parse_args()


def main() -> None:
    """Descarga todas las fuentes climáticas y guarda la tabla diaria consolidada."""
    args = parsear_argumentos()
    fecha_fin = args.fin or pd.Timestamp.today().normalize().strftime("%Y-%m-%d")

    series_mensuales: dict[str, pd.Series] = {}
    for nombre, url in URLS_MENSUALES_PSL.items():
        texto = descargar_texto(url, tiempo_espera=args.tiempo_espera)
        series_mensuales[nombre] = parsear_serie_psl(texto)
        print(nombre, "ok", len(series_mensuales[nombre]), "meses", flush=True)

    texto_mjo = descargar_texto(URL_MJO_BOM, tiempo_espera=args.tiempo_espera)
    mjo_diario = parsear_mjo_bom(texto_mjo)
    print("mjo ok", len(mjo_diario), "días", flush=True)

    tabla = construir_tabla_indices(series_mensuales, mjo_diario, args.inicio, fecha_fin)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    tabla.round(6).to_csv(args.salida)
    print("Guardado", args.salida, tabla.shape, tabla.index.min().date(), tabla.index.max().date())


if __name__ == "__main__":
    main()
