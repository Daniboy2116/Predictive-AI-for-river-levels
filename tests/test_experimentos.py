"""Pruebas del banco rápido de experimentos y de los cortes temporales sin fuga.

Ejecutar: python -m pytest
"""
import numpy as np
import pandas as pd

from experimentos import (
    ANIOS_BLOQUES, EXPERIMENTOS, calcular_mae_cm, ejecutar_experimentos,
    preparar_pliegue_bloques, preparar_split_validacion,
)
from src.configuracion import ESTACIONES, FECHA_FIN_TRAIN, FECHA_FIN_VAL, SEMILLA, SUBCUENCAS_LLUVIA
from src.preprocessing import ajustar_climatologias, construir_tabla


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
