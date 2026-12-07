"""Pruebas del preprocesamiento: control de calidad, fugas de información y split.

Ejecutar:  python -m pytest
"""
import numpy as np
import pandas as pd

from src.configuracion import (
    ESTACIONES, FECHA_FIN_TRAIN, FECHA_FIN_VAL, HOJA_DATOS_SIMULADOS, HORIZONTE_PRINCIPAL, RUTA_DATOS_SIMULADOS,
)
from src.preprocessing import (
    ajustar_climatologias, cambio_a_nivel, cargar_datos, construir_tabla, corregir_cambios_de_referencia,
    grupos_de_variables, imputar_huecos, inicio_bloque_continuo, leer_excel, leer_serie, nombres_variables, preparar_datos, preparar_ventanas, revisar_calidad,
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
    """Solo queda en NaN el hueco largo de Ayacucho (700 días); la máscara marca como no observados los NaN originales."""
    pendientes = NIVELES.isna()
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
    assert origenes.min() == pd.Timestamp("1981-03-01")  # los 60 días de lluvia acumulada dejan fuera enero y febrero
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


def test_104_variables_en_cuatro_grupos():
    """7 cíclicas + 18 propias + 54 de las otras estaciones + 25 de lluvia = 104."""
    datos = preparar_datos(NIVELES, OBSERVADOS, "Ciudad_Bolivar", HORIZONTE_PRINCIPAL)
    assert len(datos["variables"]) == 104
    grupos = grupos_de_variables(datos["variables"], "Ciudad_Bolivar")
    assert len(grupos["ciclicas"]) == 7
    assert len(grupos["propias"]) == 18
    assert len(grupos["otras_estaciones"]) == 54
    assert len(grupos["lluvia"]) == 25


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
