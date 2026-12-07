"""Pruebas unitarias sin conexión para el analizador de texto de descargar_guri."""
import numpy as np
import pandas as pd
import pytest

from descargar_guri import parsear_serie_guri

MUESTRA_GURI = """\
TPJOJS.2.5                 : Data Processing Version ID
000432 Guri                : Target database id number and name
c
c   !! CONVERSION FACTORS !!
c     EGM2008   = 249.68 m  std  = 0.77 m
c
Column 1: Satellite mission name
Column 3: Calendar year/month/day of along track observations traversing target
Column 15: Target height variation in EGM2008 datum (meters above mean sea level, default=9999.99)
Column 16: Flag for data source (GDR=0, IGDR=1)
TOPEX   1 19920929   1 32   16.24  0.173  20.13 ERA DOR ERA 4 1 0   265.92   0
TOPEX   2 19921008  23 30   16.67  0.168  26.78 ERA DOR ERA 4 1 0   266.35   0
POSDN  20 19930405  11  4  999.99 99.999 999.99 N/A N/A N/A 4 9 0  9999.99   0
TOPEX  31 99999999  99 99  999.99 99.999 999.99 N/A N/A N/A 9 9 0  9999.99   0
TOPEX 344 20020121   3  6    8.35  0.080  17.38 ERA GIM ERA 4 1 0   258.03   0
JASN1   1 20020121   3  4    8.55  0.055  15.23 JMR GIM ERA 9 9 0   258.23   0
SEN6A 223 20261203  20 38   14.73  0.050  20.90 AMR GIM ECM 1 2 0   264.41   1
"""


def test_parsear_serie_guri_extrae_fechas_y_niveles_validos() -> None:
    """Descarta faltantes, promedia solapamientos de fecha y conserva el paso nativo."""
    tabla = parsear_serie_guri(MUESTRA_GURI)

    assert list(tabla.columns) == ["Fecha", "guri_nivel_m"]
    assert len(tabla) == 4
    assert list(tabla["Fecha"]) == [
        pd.Timestamp("1992-09-29"),
        pd.Timestamp("1992-10-08"),
        pd.Timestamp("2002-01-21"),
        pd.Timestamp("2026-12-03"),
    ]
    assert np.allclose(
        tabla["guri_nivel_m"].to_numpy(),
        [265.92, 266.35, 258.13, 264.41],
    )


def test_parsear_serie_guri_falla_sin_datos_validos() -> None:
    """Lanza ValueError si el texto no contiene observaciones válidas."""
    solo_encabezado = "TPJOJS.2.5 : Data Processing Version ID\nc comentario\n"
    with pytest.raises(ValueError):
        parsear_serie_guri(solo_encabezado)
