"""Corrige y extiende la serie diaria hasta el último día con dato de las cuatro estaciones y con lluvia publicada.

Parte de data/niveles_reales_1981_2025.csv (script 08) y de lo extraído de INAMEH (script 09) y del Telegram de
Protección Civil (script 10). Guarda data/niveles_reales_1981_2026.csv. Tres correcciones, todas contrastadas con
las tablas y gráficos oficiales de INAMEH (data/auditoria/inameh_validacion.md):

1. Días corridos por el 29 de febrero: en estos tramos (1-mar a 31-dic) nuestro valor de cada día era el del día
   siguiente. Se corre un día atrás; el 1 de marzo queda vacío salvo que INAMEH lo tenga.
2. Palúa 2020-2022 estaba en la referencia antigua: INAMEH bajó su cero ~0,43 m el 2020-01-01 y nuestra serie lo
   aplicó recién en 2023 (salto de 0,5 m en un día). Se pasa 2020-2022 a la referencia actual; lo anterior a 2020 lo
   alinea CAMBIOS_DE_REFERENCIA en src/configuracion.py.
3. Huecos y días posteriores al 2025-02-24: se llenan solo con datos observados (tablas de INAMEH, luego sus gráficos,
   luego el Telegram). No se interpola ni se reconstruye nada: lo que no tiene dato queda vacío.

Ejecutar:  python data/auditoria/scripts/11_serie_extendida.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATOS = Path(__file__).resolve().parents[2]
RUTA_BASE = DATOS / "niveles_reales_1981_2025.csv"
RUTA_INAMEH = DATOS / "auditoria" / "inameh_extraido.csv"
RUTA_TELEGRAM = DATOS / "auditoria" / "telegram_pcivil.csv"
RUTA_SALIDA = DATOS / "niveles_reales_1981_2026.csv"
RUTAS_LLUVIA = [DATOS / "lluvia_subcuencas.csv", DATOS / "lluvia_subcuencas_prelim.csv"]

FIN_BASE = pd.Timestamp("2025-02-24")
TRAMOS_CORRIDOS = [
    ("Ayacucho", "2021-03-01", "2021-12-31"),
    ("Ayacucho", "2022-03-01", "2022-12-31"),
    ("Caicara", "2021-03-01", "2021-12-31"),
    ("Palua", "2023-03-01", "2023-12-31"),
    ("Palua", "2024-03-01", "2024-12-31"),
]
PALUA_REFERENCIA_ANTIGUA = ("2020-01-01", "2022-12-31")
# Los boletines mensuales de 2021-2022 cambian el orden de columnas y el lector toma San Fernando por Ayacucho.
FUENTES_EXCLUIDAS = [("Ayacucho", "tabla_boletin")]


def serie_inameh(extraido: pd.DataFrame, telegram: pd.DataFrame) -> pd.DataFrame:
    """Un valor por día y estación: tablas oficiales, si no el gráfico, si no el Telegram (mediana entre copias)."""
    for estacion, fuente in FUENTES_EXCLUIDAS:
        extraido = extraido[~((extraido["estacion"] == estacion) & (extraido["tipo_fuente"] == fuente))]
    es_tabla = extraido["tipo_fuente"].str.startswith("tabla")
    tablas = extraido[es_tabla].pivot_table(index="fecha", columns="estacion", values="nivel", aggfunc="median")
    graficos = extraido[~es_tabla].pivot_table(index="fecha", columns="estacion", values="nivel", aggfunc="median")
    mensajes = telegram.pivot_table(index="fecha", columns="estacion", values="nivel", aggfunc="median")
    return tablas.combine_first(graficos).combine_first(mensajes)


def corregir_dias_corridos(niveles: pd.DataFrame) -> pd.DataFrame:
    """Corre un día atrás los tramos donde cada fecha traía el valor del día siguiente."""
    corregidos = niveles.copy()
    for estacion, inicio, fin in TRAMOS_CORRIDOS:
        tramo = slice(inicio, fin)
        corregidos.loc[tramo, estacion] = niveles[estacion].shift(1).loc[tramo]
        corregidos.loc[pd.Timestamp(inicio), estacion] = np.nan  # su valor real se perdió en la fila del 29-feb
    return corregidos


def comparar(niveles: pd.DataFrame, oficial: pd.DataFrame, titulo: str) -> None:
    """Imprime el error contra INAMEH por estación (cm) en 2016-2025."""
    diferencia = (niveles - oficial).loc["2016":str(FIN_BASE.date())]
    resumen = (diferencia.abs().median() * 100).round(1).to_dict()
    print(titulo, "mediana |nuestro - INAMEH| (cm):", resumen, "| % > 5 cm:",
          (diferencia.abs() > 0.05).sum().div(diferencia.notna().sum()).mul(100).round(1).to_dict())


def main() -> None:
    """Arma, valida e imprime la serie corregida y extendida."""
    base = pd.read_csv(RUTA_BASE, index_col=0, parse_dates=True).asfreq("D")
    oficial = serie_inameh(pd.read_csv(RUTA_INAMEH, parse_dates=["fecha"]),
                           pd.read_csv(RUTA_TELEGRAM, parse_dates=["fecha"]))[base.columns]
    comparar(base, oficial, "Antes:")

    corregida = corregir_dias_corridos(base)
    inicio, fin = PALUA_REFERENCIA_ANTIGUA
    salto = float((oficial["Palua"] - corregida["Palua"]).loc[inicio:fin].median().round(2))
    corregida.loc[inicio:fin, "Palua"] += salto
    print("Palúa 2020-2022 pasada a la referencia actual de INAMEH:", salto, "m")
    comparar(corregida, oficial, "Después:")

    # Último día con las cuatro estaciones y con lluvia publicada (sin lluvia de t no se puede emitir el pronóstico)
    ultima_lluvia = max(pd.read_csv(ruta, index_col=0, parse_dates=True).dropna().index.max() for ruta in RUTAS_LLUVIA)
    ultimo_comun = min(oficial.dropna().index.max(), ultima_lluvia)
    fechas = pd.date_range(corregida.index.min(), ultimo_comun, freq="D")
    serie = corregida.reindex(fechas)
    huecos_antes = int(serie.loc[:FIN_BASE].isna().sum().sum())
    serie.loc[:FIN_BASE] = serie.loc[:FIN_BASE].fillna(oficial.reindex(fechas).loc[:FIN_BASE])
    print("Huecos hasta 2025-02-24 llenados con INAMEH:", huecos_antes - int(serie.loc[:FIN_BASE].isna().sum().sum()))
    nuevos = fechas > FIN_BASE
    serie.loc[nuevos] = oficial.reindex(fechas).loc[nuevos]

    serie.index.name = "Fecha"
    serie.round(4).to_csv(RUTA_SALIDA)
    print("Guardado", RUTA_SALIDA.name, serie.index.min().date(), "->", serie.index.max().date())
    print("Días con dato después del 2025-02-24:", serie.loc[nuevos].notna().sum().to_dict(), "de", int(nuevos.sum()))


if __name__ == "__main__":
    main()
