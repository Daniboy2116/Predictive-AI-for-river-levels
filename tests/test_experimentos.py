"""Pruebas del banco rápido de experimentos y de los cortes temporales sin fuga.

Ejecutar: python -m pytest
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import experimentos
import src.preprocessing as preprocessing
from experimentos import (
    ANIOS_BLOQUES, EXPERIMENTOS, alinear_a_tabla, calcular_mae_cm,
    construir_variables_glofas, ejecutar_experimentos, leer_csv_diario,
    preparar_pliegue_bloques, preparar_split_validacion,
)
from src.configuracion import ESTACIONES, FECHA_FIN_TRAIN, FECHA_FIN_VAL, SEMILLA, SUBCUENCAS_LLUVIA
from src.preprocessing import ajustar_climatologias, construir_tabla, leer_era5, nombres_variables


def _crear_datos_sinteticos(inicio: str = "2006-01-01", fin: str = "2022-12-31") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Genera niveles y máscara de observaciones sintéticos diarios para todas las estaciones."""
    fechas = pd.date_range(inicio, fin, freq="D")
    rng = np.random.default_rng(SEMILLA)
    dias = fechas.day_of_year.to_numpy(dtype=float)
    ciclo = 4.0 * np.sin(2.0 * np.pi * dias / 365.25)

    datos = {}
    for indice, estacion in enumerate(ESTACIONES):
        ruido = rng.normal(0.0, 0.25, size=len(fechas))
        datos[estacion] = 8.0 + indice * 0.5 + ciclo + ruido

    niveles = pd.DataFrame(datos, index=fechas)
    observados = pd.DataFrame(True, index=fechas, columns=ESTACIONES)
    return niveles, observados


def test_ajustar_climatologia_respeta_fin_train() -> None:
    """El parámetro fin_train limita los datos usados y conserva el comportamiento por defecto."""
    niveles, observados = _crear_datos_sinteticos("2008-01-01", "2020-12-31")
    por_defecto = ajustar_climatologias(niveles, observados)
    explicito = ajustar_climatologias(niveles, observados, fin_train=FECHA_FIN_TRAIN)
    for estacion in ESTACIONES:
        assert np.allclose(por_defecto[estacion], explicito[estacion])

    corte = pd.Timestamp("2012-12-31")
    niveles_alterados = niveles.copy()
    niveles_alterados.loc[niveles_alterados.index > corte] += 50.0

    coef_original = ajustar_climatologias(niveles, observados, fin_train=corte)
    coef_alterado = ajustar_climatologias(niveles_alterados, observados, fin_train=corte)
    for estacion in ESTACIONES:
        assert np.allclose(coef_original[estacion], coef_alterado[estacion])


def test_bloques_fechas_por_pliegue_y_sin_periodo_prueba() -> None:
    """Cada pliegue entrena con fecha_objetivo < Y-01-01, evalúa en Y y nunca toca > 2019-12-31."""
    niveles, observados = _crear_datos_sinteticos("2006-01-01", "2022-12-31")
    fin_val = pd.Timestamp(FECHA_FIN_VAL)

    for nombre_exp in ["base", "lluvia_anomalia"]:
        funcion_exp = EXPERIMENTOS[nombre_exp]
        for anio in ANIOS_BLOQUES:
            tabla_train, tabla_eval, _ = preparar_pliegue_bloques(
                niveles=niveles,
                observados=observados,
                estacion="Ciudad_Bolivar",
                horizonte=14,
                anio=anio,
                funcion_exp=funcion_exp,
            )
            inicio_anio = pd.Timestamp(f"{anio}-01-01")
            fin_anio = pd.Timestamp(f"{anio}-12-31")

            assert not tabla_train.empty
            assert not tabla_eval.empty
            assert (tabla_train["fecha_objetivo"] < inicio_anio).all()
            assert (tabla_eval["fecha_objetivo"] >= inicio_anio).all()
            assert (tabla_eval["fecha_objetivo"] <= fin_anio).all()
            assert (tabla_train["fecha_objetivo"] <= fin_val).all()
            assert (tabla_eval["fecha_objetivo"] <= fin_val).all()


def test_experimentos_nunca_usan_datos_despues_de_2019() -> None:
    """Alterar los datos posteriores a 2019-12-31 no cambia ningún resultado ni tabla."""
    niveles, observados = _crear_datos_sinteticos("2006-01-01", "2022-12-31")
    fin_val = pd.Timestamp(FECHA_FIN_VAL)

    niveles_corruptos = niveles.copy()
    niveles_corruptos.loc[niveles_corruptos.index > fin_val] += 1000.0

    climatologias = ajustar_climatologias(niveles, observados)
    tabla_base = construir_tabla(niveles, observados, climatologias, "Palua", 7)
    tabla_train_val, tabla_eval_val, _ = preparar_split_validacion(
        tabla_base, niveles.loc[:fin_val], EXPERIMENTOS["base"]
    )
    assert (tabla_train_val["fecha_objetivo"] <= pd.Timestamp(FECHA_FIN_TRAIN)).all()
    assert (tabla_eval_val["fecha_objetivo"] > pd.Timestamp(FECHA_FIN_TRAIN)).all()
    assert (tabla_eval_val["fecha_objetivo"] <= fin_val).all()

    res_original = ejecutar_experimentos(niveles, observados, ["base"], [14], "ambos")
    res_corrupto = ejecutar_experimentos(niveles_corruptos, observados, ["base"], [14], "ambos")

    for fila_orig, fila_corr in zip(res_original, res_corrupto):
        assert fila_orig["mae_validacion_cm"] == fila_corr["mae_validacion_cm"]
        assert fila_orig["mae_bloques_cm"] == fila_corr["mae_bloques_cm"]
        assert fila_orig["bloques_por_anio_cm"] == fila_corr["bloques_por_anio_cm"]


def test_transformaciones_experimentos_y_anomalia_sin_fuga() -> None:
    """Verifica columnas de cada experimento y que lluvia_anomalia use solo filas <= fin_train."""
    niveles, observados = _crear_datos_sinteticos("2006-01-01", "2019-12-31")
    fin_train = pd.Timestamp("2015-12-31")
    climatologias = ajustar_climatologias(niveles, observados, fin_train=fin_train)
    tabla = construir_tabla(niveles, observados, climatologias, "Ciudad_Bolivar", 7)

    tabla_base = EXPERIMENTOS["base"](tabla, niveles, fin_train)
    pd.testing.assert_frame_equal(tabla_base, tabla)

    tabla_era5 = EXPERIMENTOS["era5"](tabla, niveles, fin_train)
    pd.testing.assert_frame_equal(tabla_era5, tabla)

    tabla_sin_era5 = EXPERIMENTOS["sin_era5"](tabla, niveles, fin_train)
    assert not any(col.startswith("era5_") for col in tabla_sin_era5.columns)

    tabla_sin = EXPERIMENTOS["sin_lluvia"](tabla, niveles, fin_train)
    assert not any(col.startswith("lluvia_") for col in tabla_sin.columns)

    tabla_larga = EXPERIMENTOS["lluvia_larga"](tabla, niveles, fin_train)
    for subcuenca in SUBCUENCAS_LLUVIA:
        for ventana in [90, 120, 180]:
            col = f"lluvia_{subcuenca}_suma_{ventana}"
            assert col in tabla_larga.columns
            assert not tabla_larga[col].isna().any()

    tabla_anom = EXPERIMENTOS["lluvia_anomalia"](tabla, niveles, fin_train)
    for subcuenca in SUBCUENCAS_LLUVIA:
        assert f"lluvia_{subcuenca}_suma_180" not in tabla_anom.columns
        for ventana in [3, 7, 15, 30, 60, 90, 120]:
            assert f"lluvia_{subcuenca}_suma_{ventana}" in tabla_anom.columns

    tabla_alterada = tabla.copy()
    despues = tabla_alterada.index > fin_train
    for col in tabla_alterada.columns:
        if col.startswith("lluvia_"):
            tabla_alterada.loc[despues, col] += 500.0

    anom_alterada = EXPERIMENTOS["lluvia_anomalia"](tabla_alterada, niveles, fin_train)
    hasta = tabla_anom.index <= fin_train
    columnas_lluvia = [col for col in tabla_anom.columns if col.startswith("lluvia_")]
    pd.testing.assert_frame_equal(tabla_anom.loc[hasta, columnas_lluvia], anom_alterada.loc[hasta, columnas_lluvia])


def test_calcular_mae_cm_solo_usa_observados() -> None:
    """Las filas con observado=False no afectan el MAE y el resultado está en centímetros."""
    tabla_eval = pd.DataFrame({
        "nivel_actual": [10.0, 10.0, 10.0],
        "nivel_objetivo": [10.5, 11.0, 99.0],
        "observado": [True, True, False],
    })
    cambio_predicho = np.array([0.4, 1.2, -50.0])
    mae_cm = calcular_mae_cm(tabla_eval, cambio_predicho)
    # Errores observados: |10.5 - 10.4| = 0.10 m y |11.0 - 11.2| = 0.20 m -> media 0.15 m = 15.0 cm
    assert np.isclose(mae_cm, 15.0)


def _crear_tabla_sintetica(inicio: str, fin: str) -> pd.DataFrame:
    """Construye una tabla sintética mínima con columnas de meta y una variable base."""
    fechas = pd.date_range(inicio, fin, freq="D")
    valores = np.arange(len(fechas), dtype=float)
    return pd.DataFrame(
        {
            "var_base": valores,
            "fecha_objetivo": fechas + pd.Timedelta(days=7),
            "nivel_actual": 10.0 + 0.01 * valores,
            "nivel_objetivo": 10.2 + 0.01 * valores,
            "cambio": 0.2,
            "observado": True,
        },
        index=fechas,
    )


def _escribir_csv_indices(ruta: Path, fechas: pd.DatetimeIndex, extra_post_corte: float = 0.0,
                          fecha_corte: str | None = None) -> pd.DataFrame:
    """Escribe un CSV sintético de índices climáticos con rezagos mensuales al final y MJO faltante."""
    meses = fechas.month.to_numpy(dtype=float)
    nino34 = 26.0 + 0.5 * meses
    if fecha_corte is not None and extra_post_corte != 0.0:
        despues = fechas > pd.Timestamp(fecha_corte)
        nino34 = np.where(despues, nino34 + extra_post_corte, nino34)

    datos = pd.DataFrame(
        {
            "Fecha": fechas,
            "nino34": nino34,
            "soi": 0.1 * meses,
            "tna": 0.2 * meses,
            "amo": 0.3 * meses,
            "pdo": -0.1 * meses,
            "mjo_rmm1": np.linspace(-1.0, 1.0, len(fechas)),
            "mjo_rmm2": np.linspace(1.0, -1.0, len(fechas)),
            "mjo_amplitud": np.full(len(fechas), 1.25),
        }
    )
    datos.loc[datos.index[-5:], ["tna", "pdo"]] = np.nan
    datos.loc[datos.index[-3:], ["mjo_rmm1", "mjo_rmm2", "mjo_amplitud"]] = np.nan
    datos.to_csv(ruta, index=False)
    return datos


def _escribir_csv_era5(ruta: Path, fechas: pd.DatetimeIndex) -> pd.DataFrame:
    """Escribe un CSV sintético de ERA5-Land para todas las subcuencas configuradas."""
    columnas = {"Fecha": fechas}
    paso = np.arange(len(fechas), dtype=float)
    for indice, subcuenca in enumerate(SUBCUENCAS_LLUVIA):
        base = float(indice + 1)
        columnas[f"{subcuenca}_swvl1"] = 0.20 + 0.001 * paso
        columnas[f"{subcuenca}_swvl2"] = 0.25 + 0.001 * paso * base
        columnas[f"{subcuenca}_swvl3"] = 0.30 + 0.002 * paso * base
        columnas[f"{subcuenca}_swvl4"] = 0.35 + 0.001 * paso
        columnas[f"{subcuenca}_escorrentia"] = 1.0 * base + 0.01 * paso
        columnas[f"{subcuenca}_evaporacion"] = -0.5 * base - 0.005 * paso

    datos = pd.DataFrame(columnas)
    datos.to_csv(ruta, index=False)
    return datos


def _escribir_csv_glofas(ruta: Path, fechas: pd.DatetimeIndex, extra_post_corte: float = 0.0,
                         fecha_corte: str | None = None) -> pd.DataFrame:
    """Escribe un CSV sintético de caudales GloFAS para dos puntos de control."""
    paso = np.arange(len(fechas), dtype=float)
    caudal_a = 1000.0 + 10.0 * paso
    caudal_b = 2000.0 + 5.0 * paso
    if fecha_corte is not None and extra_post_corte != 0.0:
        despues = fechas > pd.Timestamp(fecha_corte)
        caudal_a = np.where(despues, caudal_a + extra_post_corte, caudal_a)
        caudal_b = np.where(despues, caudal_b + extra_post_corte, caudal_b)

    datos = pd.DataFrame({"Fecha": fechas, "punto_a": caudal_a, "punto_b": caudal_b})
    datos.to_csv(ruta, index=False)
    return datos


def test_leer_csv_diario_y_alinear_a_tabla(tmp_path: Path) -> None:
    """El lector diario falla sin archivo, ordena por fecha y alinea solo por día t."""
    with pytest.raises(FileNotFoundError):
        leer_csv_diario(tmp_path / "inexistente.csv")

    ruta_csv = tmp_path / "diario.csv"
    df_desordenado = pd.DataFrame({
        "Fecha": ["2018-01-03", "2018-01-01", "2018-01-02"],
        "valor": [30.0, 10.0, 20.0],
    })
    df_desordenado.to_csv(ruta_csv, index=False)

    leido = leer_csv_diario(ruta_csv)
    assert leido.index.freqstr == "D"
    assert list(leido["valor"]) == [10.0, 20.0, 30.0]

    indice_tabla = pd.DatetimeIndex(["2018-01-01", "2018-01-02"])
    alineado = alinear_a_tabla(leido, indice_tabla)
    leido_alterado = leido.copy()
    leido_alterado.loc[pd.Timestamp("2018-01-03"), "valor"] = 9999.0
    alineado_alterado = alinear_a_tabla(leido_alterado, indice_tabla)
    pd.testing.assert_frame_equal(alineado, alineado_alterado)


def test_experimento_indices_anomalia_nino34_sin_fuga(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """nino34 usa solo filas <= fin_train, amo se descarta, mensuales hacen ffill y MJO rellena 0."""
    fechas = pd.date_range("2015-01-01", "2017-12-31", freq="D")
    fin_train = "2016-12-31"
    tabla = _crear_tabla_sintetica("2015-01-01", "2017-12-31")
    niveles = pd.DataFrame({"Ayacucho": np.ones(len(fechas))}, index=fechas)

    ruta_orig = tmp_path / "indices_orig.csv"
    ruta_alt = tmp_path / "indices_alt.csv"
    _escribir_csv_indices(ruta_orig, fechas)
    _escribir_csv_indices(ruta_alt, fechas, extra_post_corte=50.0, fecha_corte=fin_train)

    monkeypatch.setattr(experimentos, "RUTA_INDICES", ruta_orig)
    res_orig = EXPERIMENTOS["indices"](tabla, niveles, fin_train)

    assert "indice_amo" not in res_orig.columns
    for nombre in ["nino34", "soi", "tna", "pdo", "mjo_rmm1", "mjo_rmm2", "mjo_amplitud"]:
        assert f"indice_{nombre}" in res_orig.columns
        assert not res_orig[f"indice_{nombre}"].isna().any()

    # MJO faltante al final debe quedar en 0 y mensuales propagados sin NaN
    assert np.isclose(res_orig.loc[pd.Timestamp("2017-12-31"), "indice_mjo_rmm1"], 0.0)
    assert np.isclose(res_orig.loc[pd.Timestamp("2017-12-31"), "indice_tna"], 0.2 * 12)
    # Como nino34 es constante por mes en train, su anomalía en train es exactamente 0
    assert np.allclose(res_orig.loc[:fin_train, "indice_nino34"].to_numpy(), 0.0)

    monkeypatch.setattr(experimentos, "RUTA_INDICES", ruta_alt)
    res_alt = EXPERIMENTOS["indices"](tabla, niveles, fin_train)

    # Cambiar nino34 después de fin_train no altera ninguna anomalía previa ni la media mensual usada después
    pd.testing.assert_series_equal(
        res_orig.loc[:fin_train, "indice_nino34"],
        res_alt.loc[:fin_train, "indice_nino34"],
    )
    diferencia_post = res_alt.loc["2017-01-01":, "indice_nino34"] - res_orig.loc["2017-01-01":, "indice_nino34"]
    assert np.allclose(diferencia_post.to_numpy(), 50.0)


def test_experimento_era5_columnas_y_archivo_faltante(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """La tabla base exige ERA5-Land, sin_era5 las quita y era5 es alias de base sin duplicar."""
    fechas = pd.date_range("2016-01-01", "2016-06-30", freq="D")
    niveles, observados = _crear_datos_sinteticos("2016-01-01", "2016-06-30")
    climatologias = ajustar_climatologias(niveles, observados, fin_train="2016-05-31")

    monkeypatch.setattr(preprocessing, "RUTA_ERA5", tmp_path / "no_existe_era5.csv")
    with pytest.raises(FileNotFoundError):
        construir_tabla(niveles, observados, climatologias, "Ciudad_Bolivar", 7)

    ruta_era5 = tmp_path / "era5.csv"
    _escribir_csv_era5(ruta_era5, fechas)
    monkeypatch.setattr(preprocessing, "RUTA_ERA5", ruta_era5)

    tabla_base = construir_tabla(niveles, observados, climatologias, "Ciudad_Bolivar", 7)
    res_era5 = EXPERIMENTOS["era5"](tabla_base, niveles, "2016-05-31")
    pd.testing.assert_frame_equal(res_era5, tabla_base)
    for subcuenca in SUBCUENCAS_LLUVIA:
        assert f"era5_{subcuenca}_swvl1" not in res_era5.columns
        esperadas = [
            f"era5_{subcuenca}_swvl2",
            f"era5_{subcuenca}_swvl3",
            f"era5_{subcuenca}_swvl4",
            f"era5_{subcuenca}_swvl3_cambio_7",
            f"era5_{subcuenca}_escorrentia_suma_7",
            f"era5_{subcuenca}_escorrentia_suma_30",
            f"era5_{subcuenca}_escorrentia_suma_90",
            f"era5_{subcuenca}_evaporacion_suma_30",
        ]
        for col in esperadas:
            assert col in res_era5.columns
            assert not res_era5[col].isna().any()

    res_sin_era5 = EXPERIMENTOS["sin_era5"](tabla_base, niveles, "2016-05-31")
    assert not any(col.startswith("era5_") for col in res_sin_era5.columns)


def test_experimento_glofas_sin_fuga_futura_y_archivo_faltante(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """glofas falla si falta el archivo y sus variables hasta t no cambian al alterar > t."""
    fechas = pd.date_range("2016-01-01", "2016-04-30", freq="D")
    tabla = _crear_tabla_sintetica("2016-01-01", "2016-04-30")
    niveles = pd.DataFrame({"Ayacucho": np.ones(len(fechas))}, index=fechas)

    monkeypatch.setattr(experimentos, "RUTA_GLOFAS", tmp_path / "no_existe_glofas.csv")
    with pytest.raises(FileNotFoundError):
        EXPERIMENTOS["glofas"](tabla, niveles, "2016-03-31")

    fecha_corte = "2016-03-15"
    ruta_orig = tmp_path / "glofas_orig.csv"
    ruta_alt = tmp_path / "glofas_alt.csv"
    _escribir_csv_glofas(ruta_orig, fechas)
    _escribir_csv_glofas(ruta_alt, fechas, extra_post_corte=9999.0, fecha_corte=fecha_corte)

    datos_orig = leer_csv_diario(ruta_orig)
    datos_alt = leer_csv_diario(ruta_alt)
    vars_orig = construir_variables_glofas(datos_orig)
    vars_alt = construir_variables_glofas(datos_alt)
    pd.testing.assert_frame_equal(vars_orig.loc[:fecha_corte], vars_alt.loc[:fecha_corte])

    monkeypatch.setattr(experimentos, "RUTA_GLOFAS", ruta_orig)
    res_orig = EXPERIMENTOS["glofas"](tabla, niveles, "2016-03-31")
    monkeypatch.setattr(experimentos, "RUTA_GLOFAS", ruta_alt)
    res_alt = EXPERIMENTOS["glofas"](tabla, niveles, "2016-03-31")

    cols_glofas = [col for col in res_orig.columns if col.startswith("glofas_")]
    assert len(cols_glofas) == 12
    assert not res_orig[nombres_variables(res_orig)].isna().any().any()
    pd.testing.assert_frame_equal(
        res_orig.loc[:fecha_corte, cols_glofas],
        res_alt.loc[:fecha_corte, cols_glofas],
    )


def test_experimentos_combinados_indices_era5_glofas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """base_indices_era5 y todo componen las fuentes nuevas dejando filas sin NaN."""
    fechas = pd.date_range("2016-01-01", "2016-06-30", freq="D")
    niveles, observados = _crear_datos_sinteticos("2016-01-01", "2016-06-30")
    climatologias = ajustar_climatologias(niveles, observados, fin_train="2016-05-31")

    ruta_indices = tmp_path / "indices.csv"
    ruta_era5 = tmp_path / "era5.csv"
    ruta_glofas = tmp_path / "glofas.csv"
    _escribir_csv_indices(ruta_indices, fechas)
    _escribir_csv_era5(ruta_era5, fechas)
    _escribir_csv_glofas(ruta_glofas, fechas)

    monkeypatch.setattr(experimentos, "RUTA_INDICES", ruta_indices)
    monkeypatch.setattr(preprocessing, "RUTA_ERA5", ruta_era5)
    monkeypatch.setattr(experimentos, "RUTA_GLOFAS", ruta_glofas)

    tabla = construir_tabla(niveles, observados, climatologias, "Ciudad_Bolivar", 7)
    res_combo = EXPERIMENTOS["base_indices_era5"](tabla, niveles, "2016-05-31")
    assert any(col.startswith("indice_") for col in res_combo.columns)
    assert any(col.startswith("era5_") for col in res_combo.columns)
    assert not any(col.startswith("glofas_") for col in res_combo.columns)
    assert not res_combo[nombres_variables(res_combo)].isna().any().any()

    res_todo = EXPERIMENTOS["todo"](tabla, niveles, "2016-05-31")
    assert any(col.startswith("indice_") for col in res_todo.columns)
    assert any(col.startswith("era5_") for col in res_todo.columns)
    assert any(col.startswith("glofas_") for col in res_todo.columns)
    assert not res_todo[nombres_variables(res_todo)].isna().any().any()
