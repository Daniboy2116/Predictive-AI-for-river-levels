"""Pruebas unitarias para la búsqueda de hiperparámetros con Optuna."""
import json
import math
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pytest
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

import ajustar_hiperparametros
from ajustar_hiperparametros import (
    crear_funcion_objetivo,
    ejecutar_busqueda,
    parametros_produccion_iniciales,
)
from src.configuracion import SEMILLA


def _crear_pliegues_falsos(
    anios: list[int],
    n_train: int = 120,
    n_eval: int = 30,
    n_features: int = 4,
) -> dict[tuple[int, str, int], dict[str, pd.DataFrame | pd.Series]]:
    """Genera un diccionario sintético mínimo de pliegues escalados sin leer datos reales."""
    rng = np.random.default_rng(SEMILLA)
    columnas = [f"var_{indice}" for indice in range(n_features)]
    pliegues: dict[tuple[int, str, int], dict[str, pd.DataFrame | pd.Series]] = {}

    for anio in anios:
        fechas_train = pd.date_range(f"{anio - 1}-01-01", periods=n_train, freq="D")
        fechas_eval = pd.date_range(f"{anio}-01-01", periods=n_eval, freq="D")

        x_train_vals = rng.normal(0.0, 1.0, size=(n_train, n_features))
        y_train_vals = 0.3 * x_train_vals[:, 0] - 0.1 * x_train_vals[:, 1]
        x_eval_vals = rng.normal(0.0, 1.0, size=(n_eval, n_features))
        cambio_real = 0.3 * x_eval_vals[:, 0] - 0.1 * x_eval_vals[:, 1]

        x_train = pd.DataFrame(x_train_vals, index=fechas_train, columns=columnas)
        y_train = pd.Series(y_train_vals, index=fechas_train, name="cambio")
        x_eval = pd.DataFrame(x_eval_vals, index=fechas_eval, columns=columnas)

        nivel_actual = np.full(n_eval, 10.0, dtype=float)
        tabla_eval = pd.DataFrame(
            {
                "nivel_actual": nivel_actual,
                "nivel_objetivo": nivel_actual + cambio_real,
                "observado": np.ones(n_eval, dtype=bool),
            },
            index=fechas_eval,
        )

        pliegues[(anio, "Ciudad_Bolivar", 14)] = {
            "x_train": x_train,
            "y_train": y_train,
            "x_eval": x_eval,
            "tabla_eval": tabla_eval,
        }

    return pliegues


def test_objetivo_sintetico_dos_trials_devuelve_float_finito(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ejecuta 2 trials sobre pliegues falsos con mock de construcción y verifica MAE finito."""
    pliegues_falsos = _crear_pliegues_falsos([2018, 2019])

    def _construir_mock(
        horizontes: list[int],
    ) -> dict[tuple[int, str, int], dict[str, pd.DataFrame | pd.Series]]:
        return pliegues_falsos

    monkeypatch.setattr(ajustar_hiperparametros, "construir_pliegues_base", _construir_mock)
    pliegues = ajustar_hiperparametros.construir_pliegues_base([14])

    for nombre_modelo in ["lightgbm", "xgboost", "randomforest"]:
        study = optuna.create_study(
            direction="minimize",
            sampler=TPESampler(seed=SEMILLA),
            pruner=MedianPruner(),
        )
        study.enqueue_trial(parametros_produccion_iniciales(nombre_modelo))
        objetivo = crear_funcion_objetivo(nombre_modelo, pliegues)
        study.optimize(objetivo, n_trials=2)

        assert len(study.trials) == 2
        assert isinstance(study.best_value, float)
        assert math.isfinite(study.best_value)


def test_ejecutar_busqueda_guarda_artefactos_y_reanuda(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifica persistencia en SQLite, JSON, CSV y reanudación sin cargar datos reales."""
    pliegues_falsos = _crear_pliegues_falsos([2018, 2019])

    def _construir_mock(
        horizontes: list[int],
    ) -> dict[tuple[int, str, int], dict[str, pd.DataFrame | pd.Series]]:
        return pliegues_falsos

    monkeypatch.setattr(ajustar_hiperparametros, "construir_pliegues_base", _construir_mock)

    study_inicial, ruta_json, ruta_csv = ejecutar_busqueda(
        nombre_modelo="lightgbm",
        trials=2,
        horizontes=[14],
        carpeta_salida=tmp_path,
    )

    assert (tmp_path / "optuna.db").exists()
    assert ruta_json.exists()
    assert ruta_csv.exists()
    assert len(study_inicial.trials) == 2

    with open(ruta_json, encoding="utf-8") as archivo:
        resumen = json.load(archivo)

    assert resumen["modelo"] == "lightgbm"
    assert resumen["horizontes"] == [14]
    assert resumen["numero_trials"] == 2
    assert math.isfinite(resumen["mejor_valor_mae_cm"])
    assert math.isfinite(resumen["valor_configuracion_actual_mae_cm"])
    assert isinstance(resumen["mejores_parametros"], dict)
    assert "fecha_ejecucion" in resumen

    df_trials = pd.read_csv(ruta_csv)
    assert len(df_trials) == 2

    study_reanudado, _, _ = ejecutar_busqueda(
        nombre_modelo="lightgbm",
        trials=1,
        horizontes=[14],
        carpeta_salida=tmp_path,
    )
    assert len(study_reanudado.trials) == 3
