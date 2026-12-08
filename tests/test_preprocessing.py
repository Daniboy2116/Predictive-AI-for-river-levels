"""Pruebas del preprocesamiento: control de calidad, fugas de información y split.

Ejecutar:  python -m pytest
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.preprocessing as preprocessing
from src.configuracion import (
    ESTACIONES, FECHA_FIN_TRAIN, FECHA_FIN_VAL, HOJA_DATOS_SIMULADOS, HORIZONTE_PRINCIPAL, RUTA_DATOS_SIMULADOS,
    SUBCUENCAS_LLUVIA,
)
from src.preprocessing import (
    ajustar_climatologias, cambio_a_nivel, cargar_datos, construir_tabla, corregir_cambios_de_referencia,
    grupos_de_variables, imputar_huecos, inicio_bloque_continuo, leer_era5, leer_excel, leer_serie,
    nombres_variables, preparar_datos, preparar_ventanas, revisar_calidad,
)
from src.models.arima_model import calcular_anomalias, preparar_exogenas

# Los datos reales (data/niveles_reales.xlsx) se cargan una sola vez para todas las pruebas
CRUDOS = leer_serie()
NIVELES, OBSERVADOS = cargar_datos()

# El control de calidad se prueba con el dataset simulado, cuyos saltos conocemos
COLUMNAS_SIMULADAS = {estacion: estacion for estacion in ESTACIONES}
SIMULADOS = leer_excel(RUTA_DATOS_SIMULADOS, HOJA_DATOS_SIMULADOS, COLUMNAS_SIMULADAS)
# Saltos que create_dummy_data.py mete en Ciudad Bolívar (en los datos reales no hay ninguno confirmado)
CAMBIOS_SIMULADOS = [("Ciudad_Bolivar", "1987-05-15", -2.20), ("Ciudad_Bolivar", "2019-01-01", 1.00)]


def test_indice_diario_continuo():
    """Tras leer el Excel no faltan fechas: las ausentes aparecen como filas con NaN."""
    diferencias = CRUDOS.index.to_series().diff().dropna()
    assert (diferencias == pd.Timedelta(days=1)).all()
    assert list(CRUDOS.columns) == ESTACIONES


def test_no_se_imputan_dias_vacios_del_final():
    """El Excel lista fechas posteriores al último dato: se descartan, el último día tiene dato."""
    assert CRUDOS.iloc[-1].notna().all()
    assert NIVELES.index.max() == CRUDOS.index.max()


def test_control_de_calidad_detecta_los_saltos_simulados():
    """Solo se confirman los dos cambios de referencia de Ciudad Bolívar."""
    revision = revisar_calidad(SIMULADOS)
    confirmados = revision[revision["Confirmado"]]
    assert set(confirmados["Estacion"]) == {"Ciudad_Bolivar"}

    fechas = set(confirmados["Fecha"].dt.strftime("%Y-%m-%d"))
    assert fechas == {"1987-05-15", "2019-01-01"}

    salto_1987 = confirmados[confirmados["Fecha"] == "1987-05-15"]["Salto"].mean()
    salto_2019 = confirmados[confirmados["Fecha"] == "2019-01-01"]["Salto"].mean()
    assert abs(salto_1987 - (-2.20)) < 0.3
    assert abs(salto_2019 - 1.00) < 0.3


def test_correccion_elimina_los_saltos():
    """Después de corregir no queda ningún salto confirmado."""
    corregidos_sin_imputar = corregir_cambios_de_referencia(SIMULADOS, CAMBIOS_SIMULADOS)
    revision = revisar_calidad(corregidos_sin_imputar)
    assert not revision["Confirmado"].any()


def test_imputacion_deja_solo_el_hueco_largo_y_mascara_correcta():
    """Hasta 2025-02-24 solo queda en NaN el hueco largo de Ayacucho (700 días); después, Ciudad Bolívar tiene
    huecos reales sin publicar (no se rellenan). La máscara marca como no observados los NaN originales."""
    pendientes = NIVELES.isna().loc[:"2025-02-24"]
    assert pendientes.drop(columns="Ayacucho").sum().sum() == 0
    assert not pendientes["Ayacucho"].loc[:"2006-12-31"].any()
    assert not pendientes["Ayacucho"].loc["2008-12-01":].any()
    assert (OBSERVADOS == CRUDOS.notna()).all().all()


def test_imputar_huecos_respeta_el_maximo():
    """Un hueco corto se interpola y uno largo se deja en NaN."""
    fechas = pd.date_range("2020-01-01", periods=60, freq="D")
    serie = pd.Series(np.arange(60, dtype=float), index=fechas)
    serie.iloc[10:13] = np.nan   # 3 días
    serie.iloc[20:55] = np.nan   # 35 días
    imputados, observados = imputar_huecos(serie.to_frame("A"))
    assert imputados["A"].iloc[10:13].notna().all()
    assert imputados["A"].iloc[20:55].isna().all()
    assert not observados["A"].iloc[10:13].any()


def test_muestras_no_tocan_el_hueco_de_ayacucho():
    """En el rango completo ninguna muestra de entrenamiento usa un día del hueco 2007-2008 de Ayacucho."""
    niveles, observados = cargar_datos(inicio="1981-01-01")
    assert inicio_bloque_continuo(niveles) == pd.Timestamp("2008-12-01")
    datos = preparar_datos(niveles, observados, "Ciudad_Bolivar", HORIZONTE_PRINCIPAL)
    origenes = datos["tabla_train"].index
    # Un origen dentro del hueco, o hasta 30 días después (rezagos y medias), usaría datos inexistentes
    # (el objetivo es Ciudad Bolívar, que sí tiene datos: solo los orígenes con entradas faltantes se descartan)
    assert not ((origenes >= "2007-01-01") & (origenes < "2008-12-31")).any()
    assert (origenes == "2006-12-31").any() and (origenes == "2008-12-31").any()
    assert origenes.min() == pd.Timestamp("2000-01-01")  # la lluvia pronosticada GEFS empieza en 2000
    assert datos["tabla_futuro"].index.min() > pd.Timestamp("2025-01-01")


def test_sin_fuga_de_informacion_futura():
    """Cambiar los datos posteriores a t0 no debe alterar ninguna variable de días <= t0."""
    t0 = pd.Timestamp("2021-06-30")
    rng = np.random.default_rng(0)
    alterados = NIVELES.copy()
    posteriores = alterados.index > t0
    alterados.loc[posteriores] = alterados.loc[posteriores] + rng.normal(0, 3, size=alterados.loc[posteriores].shape)

    climatologias_originales = ajustar_climatologias(NIVELES, OBSERVADOS)
    climatologias_alteradas = ajustar_climatologias(alterados, OBSERVADOS)
    for estacion in ESTACIONES:
        assert np.allclose(climatologias_originales[estacion], climatologias_alteradas[estacion])
    tabla_original = construir_tabla(NIVELES, OBSERVADOS, climatologias_originales, "Ciudad_Bolivar", HORIZONTE_PRINCIPAL)
    tabla_alterada = construir_tabla(alterados, OBSERVADOS, climatologias_alteradas, "Ciudad_Bolivar", HORIZONTE_PRINCIPAL)
    variables = nombres_variables(tabla_original)
    hasta_t0 = tabla_original.index <= t0
    pd.testing.assert_frame_equal(tabla_original.loc[hasta_t0, variables], tabla_alterada.loc[hasta_t0, variables])


def test_exogenas_arima_y_objetivo_comparten_fechas():
    """Las exógenas con rezago deben quedar alineadas con el objetivo."""
    climatologias = ajustar_climatologias(NIVELES, OBSERVADOS)
    anomalias = calcular_anomalias(NIVELES, climatologias)

    for estacion in ESTACIONES:
        exogenas, _ = preparar_exogenas(anomalias, estacion, rezago=14)
        objetivo = anomalias[estacion].reindex(exogenas.index)
        assert len(objetivo) == len(exogenas)
        assert objetivo.index.equals(exogenas.index)


def test_split_por_fecha_objetivo():
    """Train termina en 2016, validación cubre 2017-2019 y prueba empieza en 2020."""
    datos = preparar_datos(NIVELES, OBSERVADOS, "Palua", HORIZONTE_PRINCIPAL)
    fin_train = pd.Timestamp(FECHA_FIN_TRAIN)
    fin_val = pd.Timestamp(FECHA_FIN_VAL)

    assert datos["tabla_train"]["fecha_objetivo"].max() <= fin_train
    assert datos["tabla_val"]["fecha_objetivo"].min() > fin_train
    assert datos["tabla_val"]["fecha_objetivo"].max() <= fin_val
    assert datos["tabla_test"]["fecha_objetivo"].min() > fin_val
    # El objetivo de train nunca usa un día de validación
    ultimo_origen_train = datos["tabla_train"].index.max()
    assert ultimo_origen_train + pd.Timedelta(days=HORIZONTE_PRINCIPAL) <= fin_train


def test_escalador_ajustado_solo_con_train():
    """El Z-Score deja train con media 0 y desviación 1 (validación y prueba no se usan para ajustar)."""
    datos = preparar_datos(NIVELES, OBSERVADOS, "Ciudad_Bolivar", HORIZONTE_PRINCIPAL)
    medias = datos["x_train"].mean()
    desviaciones = datos["x_train"].std(ddof=0)
    assert np.allclose(medias, 0, atol=1e-8)
    assert np.allclose(desviaciones, 1, atol=1e-6)
    assert np.allclose(datos["escalador"].mean_, datos["tabla_train"][datos["variables"]].mean())


def test_154_variables_en_seis_grupos():
    """7 cíclicas + 18 propias + 54 de otras estaciones + 25 de lluvia + 40 de suelo + 10 de lluvia GEFS = 154."""
    datos = preparar_datos(NIVELES, OBSERVADOS, "Ciudad_Bolivar", HORIZONTE_PRINCIPAL)
    variables = datos["variables"]
    assert len(variables) == 154
    grupos = grupos_de_variables(variables, "Ciudad_Bolivar")
    assert len(grupos["ciclicas"]) == 7
    assert len(grupos["propias"]) == 18
    assert len(grupos["otras_estaciones"]) == 54
    assert len(grupos["lluvia"]) == 25
    assert len(grupos["suelo"]) == 40
    assert len(grupos["lluvia_pronosticada"]) == 10
    indices_lluvia = [i for i, col in enumerate(variables) if col.startswith("lluvia_") and not col.startswith("lluvia_gefs_")]
    indices_era5 = [i for i, col in enumerate(variables) if col.startswith("era5_")]
    assert min(indices_era5) == max(indices_lluvia) + 1


def test_reconstruccion_del_nivel():
    """Nivel actual + cambio real = nivel objetivo."""
    datos = preparar_datos(NIVELES, OBSERVADOS, "Palua", 7)
    tabla = datos["tabla_test"]
    reconstruido = cambio_a_nivel(tabla["nivel_actual"], datos["y_test"])
    assert np.allclose(reconstruido, tabla["nivel_objetivo"])


def test_ventanas_terminan_en_el_dia_de_emision():
    """La última fila de cada ventana es el día t y los objetivos de train no pasan de 2016."""
    datos = preparar_ventanas(NIVELES, OBSERVADOS, "Ciudad_Bolivar", 60, HORIZONTE_PRINCIPAL)
    assert datos["ventanas"].shape[1:] == (60, 10)

    posicion = 5000
    origen = datos["origenes"][posicion]
    columna = datos["canales"].index("Ciudad_Bolivar_nivel")
    escalador = datos["escalador_canales"]
    nivel_recuperado = datos["ventanas"][posicion, -1, columna] * escalador.scale_[columna] + escalador.mean_[columna]
    assert np.isclose(nivel_recuperado, NIVELES.loc[origen, "Ciudad_Bolivar"], atol=1e-4)

    ultimo_origen_train = datos["origenes"][datos["en_train"]].max()
    assert ultimo_origen_train + pd.Timedelta(days=HORIZONTE_PRINCIPAL) <= pd.Timestamp(FECHA_FIN_TRAIN)
    assert not (datos["en_train"] & datos["en_val"]).any()


def test_pronostico_operativo_futuro():
    """Los últimos h días de emisión quedan en 'futuro': variables completas y objetivo desconocido."""
    ultimo_dia = NIVELES.index.max()
    for horizonte in [1, 7, HORIZONTE_PRINCIPAL]:
        datos = preparar_datos(NIVELES, OBSERVADOS, "Ciudad_Bolivar", horizonte)
        futuro = datos["tabla_futuro"]
        assert len(futuro) == horizonte
        assert futuro.index.max() == ultimo_dia
        assert (futuro["fecha_objetivo"] > ultimo_dia).all()
        assert futuro["nivel_objetivo"].isna().all()
        assert not futuro["observado"].any()
        assert not datos["x_futuro"].isna().any().any()
        # Prueba sigue teniendo objetivo real en todas sus filas
        assert datos["tabla_test"]["nivel_objetivo"].notna().all()
        assert datos["tabla_test"]["fecha_objetivo"].max() == ultimo_dia


def _escribir_era5_sintetico(ruta: Path, fechas: pd.DatetimeIndex, extra_post_corte: float = 0.0,
                             fecha_corte: pd.Timestamp | None = None) -> None:
    """Escribe un CSV ERA5-Land sintético y opcionalmente altera valores posteriores a `fecha_corte`."""
    paso = np.arange(len(fechas), dtype=float)
    columnas: dict[str, object] = {"Fecha": fechas}
    despues = np.zeros(len(fechas), dtype=bool)
    if fecha_corte is not None and extra_post_corte != 0.0:
        despues = fechas > fecha_corte

    for idx, subcuenca in enumerate(SUBCUENCAS_LLUVIA):
        base = float(idx + 1)
        swvl2 = 0.25 + 0.001 * paso * base
        swvl3 = 0.30 + 0.002 * paso * base
        swvl4 = 0.35 + 0.001 * paso
        escorrentia = 1.0 * base + 0.01 * paso
        evaporacion = -0.5 * base - 0.005 * paso

        if despues.any():
            swvl2 = np.where(despues, swvl2 + extra_post_corte, swvl2)
            swvl3 = np.where(despues, swvl3 + extra_post_corte, swvl3)
            swvl4 = np.where(despues, swvl4 + extra_post_corte, swvl4)
            escorrentia = np.where(despues, escorrentia + extra_post_corte, escorrentia)
            evaporacion = np.where(despues, evaporacion - extra_post_corte, evaporacion)

        columnas[f"{subcuenca}_swvl1"] = 0.20 + 0.001 * paso
        columnas[f"{subcuenca}_swvl2"] = swvl2
        columnas[f"{subcuenca}_swvl3"] = swvl3
        columnas[f"{subcuenca}_swvl4"] = swvl4
        columnas[f"{subcuenca}_escorrentia"] = escorrentia
        columnas[f"{subcuenca}_evaporacion"] = evaporacion

    pd.DataFrame(columnas).to_csv(ruta, index=False)


def test_construir_tabla_era5_sin_fuga_futura(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Modificar ERA5-Land después de t0 no altera ninguna fila de construir_tabla hasta t0."""
    fechas = pd.date_range("2021-01-01", "2021-08-31", freq="D")
    niveles_sub = NIVELES.loc[fechas].copy()
    observados_sub = OBSERVADOS.loc[fechas].copy()
    climatologias = ajustar_climatologias(NIVELES, OBSERVADOS)
    t0 = pd.Timestamp("2021-06-30")

    ruta_orig = tmp_path / "era5_orig.csv"
    ruta_alt = tmp_path / "era5_alt.csv"
    _escribir_era5_sintetico(ruta_orig, fechas)
    _escribir_era5_sintetico(ruta_alt, fechas, extra_post_corte=50.0, fecha_corte=t0)

    monkeypatch.setattr(preprocessing, "RUTA_ERA5", ruta_orig)
    tabla_orig = construir_tabla(niveles_sub, observados_sub, climatologias, "Ciudad_Bolivar", HORIZONTE_PRINCIPAL)

    monkeypatch.setattr(preprocessing, "RUTA_ERA5", ruta_alt)
    tabla_alt = construir_tabla(niveles_sub, observados_sub, climatologias, "Ciudad_Bolivar", HORIZONTE_PRINCIPAL)

    cols_era5 = [col for col in tabla_orig.columns if col.startswith("era5_")]
    assert len(cols_era5) == 40
    hasta_t0 = tabla_orig.index <= t0
    pd.testing.assert_frame_equal(tabla_orig.loc[hasta_t0], tabla_alt.loc[hasta_t0])
    assert not tabla_orig.loc[~hasta_t0, cols_era5].equals(tabla_alt.loc[~hasta_t0, cols_era5])


def test_era5_propaga_hasta_10_dias_despues_del_ultimo_dato(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Si los niveles exceden ERA5-Land, se propaga hasta 10 días y los posteriores se descartan."""
    fechas_niveles = pd.date_range("2021-01-01", "2021-06-20", freq="D")
    ultima_era5 = pd.Timestamp("2021-06-05")
    fechas_era5 = pd.date_range("2021-01-01", ultima_era5, freq="D")

    ruta_era5 = tmp_path / "era5_corta.csv"
    _escribir_era5_sintetico(ruta_era5, fechas_era5)
    monkeypatch.setattr(preprocessing, "RUTA_ERA5", ruta_era5)

    climatologias = ajustar_climatologias(NIVELES, OBSERVADOS)
    tabla = construir_tabla(
        NIVELES.loc[fechas_niveles],
        OBSERVADOS.loc[fechas_niveles],
        climatologias,
        "Palua",
        HORIZONTE_PRINCIPAL,
    )
    assert tabla.index.max() == ultima_era5 + pd.Timedelta(days=10)
    cols_era5 = [col for col in tabla.columns if col.startswith("era5_")]
    pd.testing.assert_series_equal(
        tabla.loc[ultima_era5 + pd.Timedelta(days=10), cols_era5],
        tabla.loc[ultima_era5, cols_era5],
        check_names=False,
    )


def test_leer_era5_falla_si_falta_archivo(tmp_path: Path) -> None:
    """leer_era5 lanza FileNotFoundError cuando el archivo no existe."""
    with pytest.raises(FileNotFoundError):
        leer_era5(tmp_path / "inexistente.csv")
