"""Pruebas unitarias sin conexión para la selección de celdas en descargar_glofas."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from descargar_glofas import (
    construir_solicitud_anual,
    seleccionar_celda_mayor_caudal,
)


def _crear_dataarray_sintetico(
    lats: list[float],
    lons: list[float],
    nombre_tiempo: str = "time",
    nombre_lat: str = "latitude",
    nombre_lon: str = "longitude",
) -> xr.DataArray:
    """Construye un DataArray sintético pequeño de caudal diario para pruebas."""
    fechas = pd.date_range("2020-01-01", periods=3, freq="D")
    datos = np.zeros((len(fechas), len(lats), len(lons)), dtype=float)
    return xr.DataArray(
        datos,
        dims=(nombre_tiempo, nombre_lat, nombre_lon),
        coords={
            nombre_tiempo: fechas,
            nombre_lat: lats,
            nombre_lon: lons,
        },
        name="dis24",
    )


def test_selecciona_celda_con_mayor_caudal_dentro_de_ventana() -> None:
    """Elige la celda con mayor media temporal dentro de +-0.15 grados e ignora celdas fuera."""
    lats = [8.00, 8.05, 8.10, 8.15, 8.20, 8.40]
    lons = [-63.70, -63.60, -63.55, -63.50, -63.40, -63.20]
    da = _crear_dataarray_sintetico(lats, lons)

    # Celda exacta del punto (8.15, -63.55) tiene caudal bajo.
    da.loc[{"latitude": 8.15, "longitude": -63.55}] = [100.0, 120.0, 110.0]
    # Celda vecina dentro de +-0.15 grados (8.10, -63.50) representa el cauce principal.
    da.loc[{"latitude": 8.10, "longitude": -63.50}] = [28000.0, 30000.0, 29000.0]
    # Celda muy caudalosa pero fuera de la ventana +-0.15 grados (8.40, -63.20).
    da.loc[{"latitude": 8.40, "longitude": -63.20}] = [99999.0, 99999.0, 99999.0]

    lat_sel, lon_sel = seleccionar_celda_mayor_caudal(da, lat_objetivo=8.14, lon_objetivo=-63.55)
    assert np.isclose(lat_sel, 8.10)
    assert np.isclose(lon_sel, -63.50)


def test_selecciona_celda_con_latitud_descendente_y_nans() -> None:
    """Funciona con latitud descendente, dimensión valid_time y celdas vecinas en NaN."""
    lats = [6.35, 6.30, 6.25, 6.20, 6.15, 6.10, 6.05]
    lons = [-67.60, -67.55, -67.50, -67.45, -67.40]
    da = _crear_dataarray_sintetico(
        lats,
        lons,
        nombre_tiempo="valid_time",
        nombre_lat="lat",
        nombre_lon="lon",
    )

    # Asignamos NaN a toda la grilla y activamos solo dos celdas en la ventana.
    da.values[:] = np.nan
    da.loc[{"lat": 6.20, "lon": -67.50}] = [4000.0, 4200.0, 4100.0]
    da.loc[{"lat": 6.15, "lon": -67.45}] = [12000.0, np.nan, 14000.0]

    lat_sel, lon_sel = seleccionar_celda_mayor_caudal(da, lat_objetivo=6.19, lon_objetivo=-67.48)
    assert np.isclose(lat_sel, 6.15)
    assert np.isclose(lon_sel, -67.45)


def test_error_si_todas_las_celdas_de_la_ventana_son_nan() -> None:
    """Lanza ValueError si todas las celdas dentro de la ventana tienen NaN."""
    da = _crear_dataarray_sintetico([5.60, 5.65, 5.70], [-67.65, -67.60, -67.55])
    da.values[:] = np.nan
    with pytest.raises(ValueError):
        seleccionar_celda_mayor_caudal(da, lat_objetivo=5.66, lon_objetivo=-67.62)


def test_solicitud_anual_cumple_parametros_ewds() -> None:
    """Verifica que la solicitud EWDS tenga los parámetros GloFAS v4 exigidos."""
    solicitud = construir_solicitud_anual(2024)
    assert solicitud["system_version"] == "version_4_0"
    assert solicitud["hydrological_model"] == "lisflood"
    assert solicitud["product_type"] == "consolidated"
    assert solicitud["variable"] == "average_river_discharge_in_the_last_24_hours"
    assert solicitud["year"] == "2024"
    assert len(solicitud["month"]) == 12
    assert solicitud["month"][0] == "01"
    assert solicitud["month"][-1] == "12"
    assert len(solicitud["day"]) == 31
    assert solicitud["day"][0] == "01"
    assert solicitud["day"][-1] == "31"
    assert solicitud["data_format"] == "netcdf"
    assert solicitud["download_format"] == "unarchived"
    assert solicitud["area"] == [9.0, -74.0, 2.0, -62.0]
