"""Pruebas unitarias del reentrenamiento con train + validación para modelos lineales, árboles y redes."""
import numpy as np
import pandas as pd
import pytest
import torch
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

import src.models.lineal_model as lineal_model
import src.models.neural_models as neural_models
import src.models.tree_models as tree_models
from src.configuracion import REENTRENAR_CON_VALIDACION, SEMILLA


def _crear_datos_sinteticos_tabulares(
    n_train: int = 80,
    n_val: int = 30,
    n_test: int = 20,
    n_caracteristicas: int = 5,
) -> dict:
    """Construye un diccionario tipo preparar_datos con datos sintéticos lineales y no lineales."""
    rng = np.random.default_rng(SEMILLA)
    total = n_train + n_val + n_test
    fechas = pd.date_range("2010-01-01", periods=total, freq="D")
    columnas = [f"x_{i}" for i in range(n_caracteristicas)]
    matriz = rng.normal(0.0, 1.0, size=(total, n_caracteristicas))
    objetivo = 2.0 * matriz[:, 0] - 1.5 * matriz[:, 1] + 0.5 * (matriz[:, 2] ** 2) + rng.normal(0.0, 0.1, size=total)

    x_df = pd.DataFrame(matriz, index=fechas, columns=columnas)
    y_ser = pd.Series(objetivo, index=fechas, name="cambio")

    corte_val = n_train
    corte_test = n_train + n_val
    return {
        "x_train": x_df.iloc[:corte_val],
        "y_train": y_ser.iloc[:corte_val],
        "x_val": x_df.iloc[corte_val:corte_test],
        "y_val": y_ser.iloc[corte_val:corte_test],
        "x_test": x_df.iloc[corte_test:],
        "y_test": y_ser.iloc[corte_test:],
    }


def _crear_ventanas_sinteticas(
    n_train: int = 48,
    n_val: int = 24,
    numero_canales: int = 4,
    numero_salidas: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construye tensores sintéticos de ventanas compatibles con LSTM, CNN1D y Transformer."""
    rng = np.random.default_rng(SEMILLA)
    x_train_np = rng.normal(0.0, 1.0, size=(n_train, neural_models.LONGITUD_VENTANA, numero_canales)).astype(np.float32)
    x_val_np = rng.normal(0.0, 1.0, size=(n_val, neural_models.LONGITUD_VENTANA, numero_canales)).astype(np.float32)

    y_train_np = np.column_stack([
        0.5 * x_train_np[:, -1, 0] - 0.3 * x_train_np[:, -2, 1],
        0.2 * x_train_np[:, -1, 2] + 0.1 * x_train_np[:, -1, 0],
    ]).astype(np.float32)[:, :numero_salidas]
    y_val_np = np.column_stack([
        0.5 * x_val_np[:, -1, 0] - 0.3 * x_val_np[:, -2, 1],
        0.2 * x_val_np[:, -1, 2] + 0.1 * x_val_np[:, -1, 0],
    ]).astype(np.float32)[:, :numero_salidas]

    return (
        torch.tensor(x_train_np),
        torch.tensor(y_train_np),
        torch.tensor(x_val_np),
        torch.tensor(y_val_np),
    )


def test_bandera_reentrenar_activa_por_defecto() -> None:
    """REENTRENAR_CON_VALIDACION debe venir activa por defecto en la configuración."""
    assert REENTRENAR_CON_VALIDACION is True


def test_reentrenar_ridge_usa_train_mas_val_y_conserva_validacion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Con bandera activa, Ridge para test ajusta sobre train+val y validación coincide con solo train."""
    datos = _crear_datos_sinteticos_tabulares()
    alpha = 1.0
    tamanos_fit: list[int] = []
    fit_original = Ridge.fit

    def fit_espiado(self, x, y, sample_weight=None):
        tamanos_fit.append(len(x))
        return fit_original(self, x, y, sample_weight=sample_weight)

    monkeypatch.setattr(Ridge, "fit", fit_espiado)
    monkeypatch.setattr(lineal_model, "REENTRENAR_CON_VALIDACION", True)
    modelo_val, modelo_test = lineal_model.entrenar_ridge(datos, alpha)

    n_train = len(datos["x_train"])
    n_val = len(datos["x_val"])
    assert tamanos_fit == [n_train, n_train + n_val]
    assert modelo_val is not modelo_test

    monkeypatch.setattr(lineal_model, "REENTRENAR_CON_VALIDACION", False)
    modelo_solo_train, modelo_test_desactivado = lineal_model.entrenar_ridge(datos, alpha)
    assert modelo_solo_train is modelo_test_desactivado
    assert np.allclose(modelo_val.predict(datos["x_val"]), modelo_solo_train.predict(datos["x_val"]))


def test_reentrenar_random_forest_usa_train_mas_val_y_conserva_validacion(monkeypatch: pytest.MonkeyPatch) -> None:
    """RandomForest para test se entrena con train+val y validación coincide con el modelo train-only."""
    datos = _crear_datos_sinteticos_tabulares()
    tamanos_fit: list[int] = []
    fit_original = RandomForestRegressor.fit

    def fit_espiado(self, x, y, sample_weight=None):
        tamanos_fit.append(len(x))
        return fit_original(self, x, y, sample_weight=sample_weight)

    monkeypatch.setattr(RandomForestRegressor, "fit", fit_espiado)
    monkeypatch.setattr(tree_models, "REENTRENAR_CON_VALIDACION", True)

    base = RandomForestRegressor(n_estimators=10, min_samples_leaf=2, random_state=SEMILLA)
    modelo_val, modelo_test = tree_models.entrenar_random_forest(datos, modelo_val=base)

    n_train = len(datos["x_train"])
    n_val = len(datos["x_val"])
    assert tamanos_fit == [n_train, n_train + n_val]
    assert modelo_test.estimators_[0].tree_.weighted_n_node_samples[0] == float(n_train + n_val)

    monkeypatch.setattr(tree_models, "REENTRENAR_CON_VALIDACION", False)
    base_solo = RandomForestRegressor(n_estimators=10, min_samples_leaf=2, random_state=SEMILLA)
    modelo_solo_train, _ = tree_models.entrenar_random_forest(datos, modelo_val=base_solo)
    assert np.allclose(modelo_val.predict(datos["x_val"]), modelo_solo_train.predict(datos["x_val"]))


def test_reentrenar_xgboost_escala_iteraciones_sin_parada_temprana(monkeypatch: pytest.MonkeyPatch) -> None:
    """XGBoost reentrena sin early stopping sobre train+val con iteraciones escaladas y val intacto."""
    datos = _crear_datos_sinteticos_tabulares()
    llamadas_fit: list[tuple[int, bool]] = []
    fit_original = XGBRegressor.fit

    def fit_espiado(self, x, y, **kwargs):
        tiene_eval_set = kwargs.get("eval_set") is not None
        llamadas_fit.append((len(x), tiene_eval_set))
        return fit_original(self, x, y, **kwargs)

    monkeypatch.setattr(XGBRegressor, "fit", fit_espiado)
    monkeypatch.setattr(tree_models, "REENTRENAR_CON_VALIDACION", True)

    base = XGBRegressor(
        n_estimators=40,
        learning_rate=0.1,
        max_depth=3,
        early_stopping_rounds=5,
        random_state=SEMILLA,
    )
    modelo_val, modelo_test = tree_models.entrenar_xgboost(datos, modelo_val=base)

    n_train = len(datos["x_train"])
    n_val = len(datos["x_val"])
    assert llamadas_fit == [(n_train, True), (n_train + n_val, False)]
    assert modelo_test.get_params()["early_stopping_rounds"] is None

    esperados = round((int(modelo_val.best_iteration) + 1) * (n_train + n_val) / n_train)
    assert modelo_test.get_booster().num_boosted_rounds() == esperados

    monkeypatch.setattr(tree_models, "REENTRENAR_CON_VALIDACION", False)
    base_solo = XGBRegressor(
        n_estimators=40,
        learning_rate=0.1,
        max_depth=3,
        early_stopping_rounds=5,
        random_state=SEMILLA,
    )
    modelo_solo_train, _ = tree_models.entrenar_xgboost(datos, modelo_val=base_solo)
    assert np.allclose(modelo_val.predict(datos["x_val"]), modelo_solo_train.predict(datos["x_val"]))


def test_reentrenar_lightgbm_escala_iteraciones_sin_parada_temprana(monkeypatch: pytest.MonkeyPatch) -> None:
    """LightGBM reentrena sin callbacks sobre train+val con iteraciones escaladas y val intacto."""
    datos = _crear_datos_sinteticos_tabulares()
    llamadas_fit: list[tuple[int, bool]] = []
    fit_original = LGBMRegressor.fit

    def fit_espiado(self, x, y, **kwargs):
        tiene_callbacks = bool(kwargs.get("callbacks"))
        llamadas_fit.append((len(x), tiene_callbacks))
        return fit_original(self, x, y, **kwargs)

    monkeypatch.setattr(LGBMRegressor, "fit", fit_espiado)
    monkeypatch.setattr(tree_models, "REENTRENAR_CON_VALIDACION", True)

    base = LGBMRegressor(
        n_estimators=40,
        learning_rate=0.1,
        min_child_samples=5,
        random_state=SEMILLA,
        verbose=-1,
    )
    modelo_val, modelo_test = tree_models.entrenar_lightgbm(datos, modelo_val=base)

    n_train = len(datos["x_train"])
    n_val = len(datos["x_val"])
    assert llamadas_fit == [(n_train, True), (n_train + n_val, False)]

    esperados = round(int(modelo_val.best_iteration_) * (n_train + n_val) / n_train)
    assert modelo_test.booster_.num_trees() == esperados

    monkeypatch.setattr(tree_models, "REENTRENAR_CON_VALIDACION", False)
    base_solo = LGBMRegressor(
        n_estimators=40,
        learning_rate=0.1,
        min_child_samples=5,
        random_state=SEMILLA,
        verbose=-1,
    )
    modelo_solo_train, _ = tree_models.entrenar_lightgbm(datos, modelo_val=base_solo)
    assert np.allclose(modelo_val.predict(datos["x_val"]), modelo_solo_train.predict(datos["x_val"]))


def test_reentrenar_redes_neuronales_comparten_helper_y_conservan_validacion(monkeypatch: pytest.MonkeyPatch) -> None:
    """LSTM, CNN1D y Transformer reentrenan una red nueva sobre train+val y mantienen validación intacta."""
    x_train, y_train, x_val, y_val = _crear_ventanas_sinteticas()
    numero_canales = x_train.shape[2]
    numero_salidas = y_train.shape[1]

    monkeypatch.setattr(neural_models, "EPOCAS_MAXIMAS", 4)
    monkeypatch.setattr(neural_models, "PACIENCIA", 2)
    fijas_original = neural_models.entrenar_epocas_fijas

    for nombre_red in neural_models.NOMBRES_REDES:
        llamadas_fijas: list[tuple[int, int]] = []

        def fijas_espiado(modelo, parametros, x, y, numero_epocas, semilla):
            llamadas_fijas.append((len(x), numero_epocas))
            return fijas_original(modelo, parametros, x, y, numero_epocas, semilla)

        monkeypatch.setattr(neural_models, "entrenar_epocas_fijas", fijas_espiado)
        monkeypatch.setattr(neural_models, "REENTRENAR_CON_VALIDACION", True)

        neural_models.fijar_semilla()
        modelo_base = neural_models.construir_modelo(nombre_red, numero_canales, numero_salidas)
        modelo_val, modelo_test = neural_models.entrenar_y_reentrenar_red(
            nombre_red,
            numero_canales,
            modelo_base,
            x_train,
            y_train,
            x_val,
            y_val,
            "Ciudad_Bolivar",
            numero_salidas=numero_salidas,
        )

        assert modelo_val is not modelo_test
        assert len(llamadas_fijas) == 2
        assert llamadas_fijas[0][0] == len(x_train) + len(x_val)
        assert llamadas_fijas[1][0] == len(x_train) + len(x_val)

        monkeypatch.setattr(neural_models, "REENTRENAR_CON_VALIDACION", False)
        neural_models.fijar_semilla()
        modelo_solo = neural_models.construir_modelo(nombre_red, numero_canales, numero_salidas)
        modelo_solo_val, modelo_solo_test = neural_models.entrenar_y_reentrenar_red(
            nombre_red,
            numero_canales,
            modelo_solo,
            x_train,
            y_train,
            x_val,
            y_val,
            "Ciudad_Bolivar",
            numero_salidas=numero_salidas,
        )

        assert modelo_solo_val is modelo_solo_test
        pred_val_refit = neural_models.predecir_por_lotes(modelo_val, x_val)
        pred_val_solo = neural_models.predecir_por_lotes(modelo_solo_val, x_val)
        assert np.allclose(pred_val_refit, pred_val_solo, atol=1e-6)
