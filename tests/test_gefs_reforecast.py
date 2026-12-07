"""Pruebas unitarias sin red para descargar_gefs_reforecast."""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from descargar_gefs_reforecast import (
    agregar_a_dias_de_plazo,
    calcular_medias_subcuencas_por_paso,
    columnas_salida,
    compactar_rangos_bytes,
    convertir_longitudes_180,
    guardar_lote_csv,
    leer_fechas_existentes,
    ordenar_y_deduplicar_csv,
    parsear_argumentos,
    parsear_idx,
    seleccionar_mensajes_6h,
    tramo_extendido_para_fecha,
)

EJEMPLO_IDX_DIAS_1_10 = """\
1:0:d=2015060100:APCP:surface:0-3 hour acc fcst:ENS=low-res ctl
2:248162:d=2015060100:APCP:surface:0-6 hour acc fcst:ENS=low-res ctl
3:580994:d=2015060100:APCP:surface:6-9 hour acc fcst:ENS=low-res ctl
4:822706:d=2015060100:APCP:surface:6-12 hour acc fcst:ENS=low-res ctl
5:1117078:d=2015060100:APCP:surface:3-9 hour acc fcst:ENS=low-res ctl
6:1400000:d=2015060100:APCP:surface:0-12 hour acc fcst:ENS=low-res ctl
7:24219334:d=2015060100:APCP:surface:234-237 hour acc fcst:ENS=low-res ctl
8:24473508:d=2015060100:APCP:surface:234-240 hour acc fcst:ENS=low-res ctl
"""

EJEMPLO_IDX_DIAS_10_16 = """\
1:0:d=2015060100:APCP:surface:234-240 hour acc fcst:ENS=low-res ctl
2:101000:d=2015060100:APCP:surface:240-246 hour acc fcst:ENS=low-res ctl
3:204000:d=2015060100:APCP:surface:246-252 hour acc fcst:ENS=low-res ctl
4:310000:d=2015060100:APCP:surface:252-258 hour acc fcst:ENS=low-res ctl
5:2477990:d=2015060100:APCP:surface:378-384 hour acc fcst:ENS=low-res ctl
6:2583496:d=2015060100:APCP:surface:384-390 hour acc fcst:ENS=low-res ctl
"""


def test_seleccion_mensajes_6h_y_calculo_rangos_bytes() -> None:
    """Descarta acumulados de 3 h o no múltiplos de 6 y calcula fin = offset_siguiente - 1."""
    todos = parsear_idx(EJEMPLO_IDX_DIAS_1_10)
    assert len(todos) == 8

    seleccionados = seleccionar_mensajes_6h(todos, hora_min=0, hora_max=240)
    assert [(m.hora_inicio, m.hora_fin) for m in seleccionados] == [
        (0, 6),
        (6, 12),
        (234, 240),
    ]

    # El fin de cada mensaje debe tomar el offset del mensaje siguiente en el .idx completo (los de 3 h)
    assert [(m.byte_inicio, m.byte_fin) for m in seleccionados] == [
        (248162, 580993),
        (822706, 1117077),
        (24473508, None),
    ]

    # Al no ser contiguos (hay mensajes de 3 h entre ellos), se conservan 3 rangos separados
    assert compactar_rangos_bytes(seleccionados) == [
        (248162, 580993),
        (822706, 1117077),
        (24473508, None),
    ]


def test_no_duplica_limite_240h_y_compacta_contiguos() -> None:
    """Excluye <=240 h y >384 h en el segundo tramo y compacta rangos contiguos."""
    mensajes_10_16 = parsear_idx(EJEMPLO_IDX_DIAS_10_16)
    seleccionados = seleccionar_mensajes_6h(mensajes_10_16, hora_min=240, hora_max=384)

    assert [(m.hora_inicio, m.hora_fin) for m in seleccionados] == [
        (240, 246),
        (246, 252),
        (252, 258),
        (378, 384),
    ]
    assert compactar_rangos_bytes(seleccionados) == [(101000, 2583495)]
    assert tramo_extendido_para_fecha(date(2015, 6, 1)) == "Days:10-16"
    assert tramo_extendido_para_fecha(date(2015, 6, 3)) == "Days:10-35"


def test_medias_espaciales_con_longitudes_0_360_y_agregacion_diaria() -> None:
    """Convierte longitudes 0..360, promedia cajas y suma intervalos de 6 h en días 1..16."""
    horas = list(range(6, 385, 6))  # 64 pasos: 6, 12, ..., 384
    steps = pd.to_timedelta(horas, unit="h")
    # Latitudes descendentes como en GRIB2 y longitudes en convención 0..360
    lats = np.array([7.0, 6.0, 5.0, 4.0, 3.0, 2.0])
    lons_360 = np.array([285.0, 286.0, 290.0, 297.0, 300.0])  # -75, -74, -70, -63, -60

    datos = np.zeros((len(horas), len(lats), len(lons_360)), dtype=float)
    # Para cada paso h, asignamos valor igual al número de día k = ((h - 1) // 24) + 1
    # excepto fuera de las cajas (lon=-75 y lon=-60), donde ponemos 999 para verificar el recorte.
    for idx_h, h in enumerate(horas):
        dia_k = ((h - 1) // 24) + 1
        datos[idx_h, :, :] = float(dia_k)
        datos[idx_h, :, 0] = 999.0
        datos[idx_h, :, -1] = 999.0

    da = xr.DataArray(
        datos,
        dims=("step", "latitude", "longitude"),
        coords={"step": steps, "latitude": lats, "longitude": lons_360},
        name="tp",
    )
    da = convertir_longitudes_180(da)
    assert float(da["longitude"].min()) == pytest.approx(-75.0)
    assert float(da["longitude"].max()) == pytest.approx(-60.0)

    cajas_prueba = {
        "Meta": (3.0, 6.5, -74.5, -67.5),
        "Caroni": (4.5, 8.5, -64.5, -60.5),
    }
    medias_6h = calcular_medias_subcuencas_por_paso(da, cajas_prueba)
    assert list(medias_6h.index) == horas
    # En cada paso de 6 h del día k el promedio es k; al sumar 4 pasos da 4 * k mm/día
    fila_dias = agregar_a_dias_de_plazo(medias_6h, dias=16)
    for k in range(1, 17):
        assert fila_dias[f"Meta_d{k:02d}"] == pytest.approx(4.0 * k)
        assert fila_dias[f"Caroni_d{k:02d}"] == pytest.approx(4.0 * k)


def test_agregar_a_dias_de_plazo_rechaza_horas_duplicadas() -> None:
    """Lanza ValueError si el límite de 240 h aparece duplicado."""
    df_dup = pd.DataFrame(
        {"Meta": [1.0, 2.0, 3.0]},
        index=pd.Index([234, 240, 240], name="hora_fin"),
    )
    with pytest.raises(ValueError, match="duplicadas"):
        agregar_a_dias_de_plazo(df_dup, dias=16)


def test_escritura_incremental_y_reanudacion(tmp_path: Path) -> None:
    """Verifica formato ancho, escritura incremental, omisión de existentes y orden cronológico."""
    ruta_csv = tmp_path / "gefs_test.csv"
    cols = columnas_salida(["Meta", "Guaviare"], dias=2)
    assert cols == ["Fecha_emision", "Meta_d01", "Meta_d02", "Guaviare_d01", "Guaviare_d02"]

    fila_2 = {
        "Fecha_emision": "2015-06-02",
        "Meta_d01": 10.1234,
        "Meta_d02": 5.0,
        "Guaviare_d01": 3.5,
        "Guaviare_d02": 4.25,
    }
    fila_1 = {
        "Fecha_emision": "2015-06-01",
        "Meta_d01": 1.0,
        "Meta_d02": 2.0,
        "Guaviare_d01": 3.0,
        "Guaviare_d02": 4.0,
    }

    guardar_lote_csv(ruta_csv, [fila_2], cols)
    assert leer_fechas_existentes(ruta_csv) == {"2015-06-02"}

    guardar_lote_csv(ruta_csv, [fila_1], cols)
    df = ordenar_y_deduplicar_csv(ruta_csv, cols)
    assert list(df["Fecha_emision"]) == ["2015-06-01", "2015-06-02"]
    assert df.loc[1, "Meta_d01"] == pytest.approx(10.123)


def test_cli_argumentos_por_defecto() -> None:
    """Comprueba los valores por defecto y parseo de argumentos CLI."""
    args = parsear_argumentos(["--inicio", "2015-06-01", "--fin", "2015-06-03", "--hilos", "2"])
    assert args.inicio == date(2015, 6, 1)
    assert args.fin == date(2015, 6, 3)
    assert args.hilos == 2
    assert args.salida.name == "gefs_lluvia_pronosticada.csv"
