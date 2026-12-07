"""Pruebas sin conexión del lector de índices climáticos y la regla anti-fuga."""
import numpy as np
import pandas as pd

from descargar_indices_climaticos import (
    construir_tabla_indices,
    expandir_mensual_a_diario,
    parsear_mjo_bom,
    parsear_serie_psl,
)


def test_parsear_psl_reemplaza_codigo_faltante_por_nan() -> None:
    """Los valores iguales al código de faltante del archivo PSL pasan a NaN."""
    texto_psl = (
        "  1981  1982\n"
        " 1981   0.10   0.20   0.30   0.40   0.50   0.60   0.70   0.80   0.90   1.00   1.10  -99.99\n"
        " 1982  -99.990  1.20  1.30   1.40   1.50   1.60   1.70   1.80   1.90   2.00   2.10   2.20\n"
        "  -99.99\n"
        "  INDICE DE PRUEBA\n"
    )
    serie = parsear_serie_psl(texto_psl)

    assert len(serie) == 24
    assert np.isclose(serie.loc[pd.Timestamp("1981-01-01")], 0.10)
    assert np.isnan(serie.loc[pd.Timestamp("1981-12-01")])
    assert np.isnan(serie.loc[pd.Timestamp("1982-01-01")])
    assert np.isclose(serie.loc[pd.Timestamp("1982-12-01")], 2.20)


def test_parsear_psl_lee_codigo_faltante_dinamico() -> None:
    """El código de faltante se lee del propio archivo (por ejemplo -9.9 en PDO)."""
    texto_pdo = (
        "  1981  1981\n"
        " 1981  -1.50  -9.90  -9.50   0.40   0.50   0.60   0.70   0.80   0.90   1.00   1.10   1.20\n"
        "-9.90\n"
        "PDO: pacific decadal oscillation\n"
    )
    serie = parsear_serie_psl(texto_pdo)

    assert np.isclose(serie.loc[pd.Timestamp("1981-01-01")], -1.50)
    assert np.isnan(serie.loc[pd.Timestamp("1981-02-01")])
    assert np.isclose(serie.loc[pd.Timestamp("1981-03-01")], -9.50)


def test_desplazamiento_un_mes_enero_aparece_en_febrero() -> None:
    """El valor de enero solo aparece en los días de febrero y no en enero."""
    texto_psl = (
        "  1981  1981\n"
        " 1981   1.25   2.50   3.75   4.00   5.00   6.00   7.00   8.00   9.00  10.00  11.00  12.00\n"
        "  -99.99\n"
    )
    serie_mensual = parsear_serie_psl(texto_psl)
    fechas_diarias = pd.date_range("1981-01-01", "1981-03-31", freq="D")

    serie_diaria = expandir_mensual_a_diario(serie_mensual, fechas_diarias)

    dias_enero = serie_diaria.loc["1981-01-01":"1981-01-31"]
    dias_febrero = serie_diaria.loc["1981-02-01":"1981-02-28"]
    dias_marzo = serie_diaria.loc["1981-03-01":"1981-03-31"]

    assert dias_enero.isna().all()
    assert np.allclose(dias_febrero.to_numpy(), 1.25)
    assert np.allclose(dias_marzo.to_numpy(), 2.50)


def test_desplazamiento_cruce_diciembre_a_enero() -> None:
    """El valor de diciembre del año anterior se asigna a enero del año siguiente."""
    texto_psl = (
        "  1980  1981\n"
        " 1980   0.10   0.20   0.30   0.40   0.50   0.60   0.70   0.80   0.90   1.00   1.10  -0.75\n"
        " 1981   1.50   2.00   3.00   4.00   5.00   6.00   7.00   8.00   9.00  10.00  11.00  12.00\n"
        "  -99.99\n"
    )
    serie_mensual = parsear_serie_psl(texto_psl)
    fechas_diarias = pd.date_range("1981-01-01", "1981-02-28", freq="D")

    serie_diaria = expandir_mensual_a_diario(serie_mensual, fechas_diarias)

    assert np.allclose(serie_diaria.loc["1981-01-01":"1981-01-31"].to_numpy(), -0.75)
    assert np.allclose(serie_diaria.loc["1981-02-01":"1981-02-28"].to_numpy(), 1.50)


def test_mjo_y_tabla_con_limite_de_relleno() -> None:
    """El MJO reemplaza faltantes por NaN y rellena hacia adelante hasta 5 días."""
    texto_mjo = (
        " Encabezado MJO\n"
        " year, month, day, RMM1, RMM2, phase, amplitude. Missing Value= 1.E36 or 999\n"
        " 1981 1 1 0.50 -0.25 4 0.56 metodo\n"
        " 1981 1 2 9.99999962E+35 1.E36 999 999 metodo\n"
        " 1981 1 8 1.20 0.80 5 1.44 metodo\n"
    )
    mjo = parsear_mjo_bom(texto_mjo)
    assert np.isnan(mjo.loc[pd.Timestamp("1981-01-02"), "mjo_rmm1"])

    texto_mensual = (
        "  1980  1981\n"
        " 1980   0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 1.0\n"
        " 1981   2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0 10.0 11.0 12.0 13.0\n"
        "  -99.99\n"
    )
    serie = parsear_serie_psl(texto_mensual)
    series = {"nino34": serie, "soi": serie, "tna": serie, "amo": serie, "pdo": serie}

    tabla = construir_tabla_indices(series, mjo, "1981-01-01", "1981-01-08")
    assert tabla.index.name == "Fecha"
    assert list(tabla.columns) == [
        "nino34",
        "soi",
        "tna",
        "amo",
        "pdo",
        "mjo_rmm1",
        "mjo_rmm2",
        "mjo_amplitud",
    ]
    # El día 2 al 6 (5 días desde el día 1) se rellenan; el día 7 queda en NaN.
    assert np.isclose(tabla.loc[pd.Timestamp("1981-01-06"), "mjo_rmm1"], 0.50)
    assert np.isnan(tabla.loc[pd.Timestamp("1981-01-07"), "mjo_rmm1"])
    assert np.isclose(tabla.loc[pd.Timestamp("1981-01-08"), "mjo_rmm1"], 1.20)
