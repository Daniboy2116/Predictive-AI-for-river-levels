"""Pruebas de src/eventos.py: armado de un evento de pronóstico a partir de predictions.csv.

Ejecutar:  python -m pytest tests/test_eventos.py
"""
import numpy as np
import pandas as pd
import pytest

from src.configuracion import HORIZONTE_MAXIMO
from src.eventos import armar_evento, calcular_metricas_evento, clasificar_temporada

EMISION = pd.Timestamp("2021-06-10")


def _predicciones() -> pd.DataFrame:
    filas = []
    for modelo, sesgo in [("Persistencia", 0.5), ("Ridge", 0.1)]:
        for horizonte in range(1, HORIZONTE_MAXIMO + 1):
            real = 10.0 + 0.1 * horizonte
            filas.append({"Fecha": EMISION + pd.Timedelta(days=horizonte), "Estacion": "Ciudad_Bolivar", "Modelo": modelo,
                          "Horizonte": horizonte, "Real": real, "Prediccion": real + sesgo, "Observado": True})
    tabla = pd.DataFrame(filas)
    tabla["Emision"] = tabla["Fecha"] - pd.to_timedelta(tabla["Horizonte"], unit="D")
    return tabla


def _niveles() -> tuple:
    fechas = pd.date_range("2021-01-01", "2021-12-31", freq="D")
    niveles = pd.DataFrame({"Ciudad_Bolivar": np.full(len(fechas), 10.0)}, index=fechas)
    return niveles, niveles.notna()


def test_evento_respeta_los_dias_pedidos():
    niveles, observados = _niveles()
    for dias in [1, 5, HORIZONTE_MAXIMO]:
        evento = armar_evento(_predicciones(), niveles, observados, EMISION, dias, ["Ciudad_Bolivar"],
                              ["Persistencia", "Ridge"], 30)
        assert evento["predicciones"]["Horizonte"].max() == dias
        assert len(evento["ground_truth"]) == dias
        assert evento["historia"]["Fecha"].max() == EMISION


def test_metricas_del_evento():
    niveles, observados = _niveles()
    evento = armar_evento(_predicciones(), niveles, observados, EMISION, HORIZONTE_MAXIMO, ["Ciudad_Bolivar"],
                          ["Persistencia", "Ridge"], 30)
    mae = evento["metricas"].set_index("Modelo")["MAE"]
    assert mae["Persistencia"] == pytest.approx(0.5)
    assert mae["Ridge"] == pytest.approx(0.1)


def test_dias_fuera_de_rango_fallan():
    niveles, observados = _niveles()
    for dias in [0, HORIZONTE_MAXIMO + 1]:
        with pytest.raises(ValueError):
            armar_evento(_predicciones(), niveles, observados, EMISION, dias, ["Ciudad_Bolivar"], ["Ridge"], 30)


def test_pronostico_operativo_sin_real_no_da_metricas():
    real = pd.Series([np.nan, np.nan])
    metricas = calcular_metricas_evento(real, pd.Series([1.0, 2.0]), pd.Series([False, False]), pd.Series([1, 2]))
    assert metricas["dias_evaluados"] == 0
    assert np.isnan(metricas["MAE"])


def test_temporada_por_mes():
    assert clasificar_temporada(pd.Timestamp("2023-03-15"))["codigo"] == "estiaje"
    assert clasificar_temporada(pd.Timestamp("2023-08-15"))["codigo"] == "crecida"
    assert clasificar_temporada(pd.Timestamp("2023-12-15"))["codigo"] == "descenso"


def test_boletin_con_alerta_y_sin_alerta():
    from src.eventos import redactar_boletin
    fechas = pd.date_range("2025-03-01", periods=5, freq="D")
    sube = pd.DataFrame({"Fecha": fechas, "Prediccion": [15.0, 15.8, 16.6, 16.9, 16.7]})
    texto = redactar_boletin("Ciudad Bolívar", "Ensamble", pd.Timestamp("2025-02-28"), 14.5, sube, umbral=16.5, mae=0.34)
    assert "subiría" in texto and "Alerta" in texto and "03/03/2025" in texto and "±34 cm" in texto

    baja = pd.DataFrame({"Fecha": fechas, "Prediccion": [4.9, 4.8, 4.6, 4.4, 4.2]})
    texto = redactar_boletin("Palúa", "Ridge", pd.Timestamp("2025-02-28"), 5.0, baja, umbral=None, mae=None)
    assert "bajaría" in texto and "Alerta" not in texto and "±" not in texto

    estable = pd.DataFrame({"Fecha": fechas, "Prediccion": [5.0, 5.02, 5.03, 5.01, 5.04]})
    assert "estable" in redactar_boletin("Palúa", "Ridge", pd.Timestamp("2025-02-28"), 5.0, estable)


def test_ranking_ordena_por_mae_y_calcula_la_brecha():
    from src.eventos import armar_ranking
    metricas = pd.DataFrame({
        "Estacion": ["Palua"] * 6,
        "Modelo": ["A", "B", "C"] * 2,
        "Horizonte": [1, 1, 1, 2, 2, 2],
        "MAE": [0.30, 0.10, 0.20, 0.10, 0.50, 0.30],
        "RMSE": [0.4, 0.2, 0.3, 0.2, 0.6, 0.4],
        "NSE": [0.9, 0.99, 0.95, 0.99, 0.8, 0.9],
        "Mejora": [10.0, 60.0, 40.0, 70.0, 10.0, 30.0],
    })
    h1 = armar_ranking(metricas, "Palua", 1)
    assert list(h1["Modelo"]) == ["B", "C", "A"]
    assert h1["Brecha_cm"].iloc[0] == 0 and h1["Brecha_cm"].iloc[2] == pytest.approx(20.0)
    promedio = armar_ranking(metricas, "Palua")
    assert list(promedio["Modelo"]) == ["A", "C", "B"]  # medias 0,20 · 0,25 · 0,30
    assert promedio["MAE"].iloc[0] == pytest.approx(0.20)
