import lightgbm
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.configuracion import ESTACIONES_OBJETIVO, HORIZONTES, REENTRENAR_CON_VALIDACION, SEMILLA
from src.evaluate import armar_predicciones, evaluar_y_guardar
from src.preprocessing import cambio_a_nivel, cargar_datos, preparar_datos


def concatenar_train_val(datos: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Concatena las matrices de entrada y objetivo de entrenamiento y validación."""
    x_train_val = pd.concat([datos["x_train"], datos["x_val"]])
    y_train_val = pd.concat([datos["y_train"], datos["y_val"]])
    return x_train_val, y_train_val


def escalar_iteraciones(mejor_iteracion: int, n_train: int, n_val: int) -> int:
    """Escala el número óptimo de árboles/épocas proporcionalmente al tamaño de train + val."""
    factor = (n_train + n_val) / n_train
    return max(1, round(mejor_iteracion * factor))


def evaluar_modelo_arbol(
    modelo_val,
    modelo_test,
    datos: dict,
    estacion: str,
    nombre_modelo: str,
    horizonte: int,
    predicciones_val: list,
    predicciones_test: list,
) -> None:
    """Genera predicciones de validación con modelo_val y de prueba/futuro con modelo_test."""
    for conjunto in ["val", "test", "futuro"]:
        if conjunto == "val":
            modelo_activo = modelo_val
        else:
            modelo_activo = modelo_test
        cambio_predicho = modelo_activo.predict(datos["x_" + conjunto])
        tabla = datos["tabla_" + conjunto]
        nivel_predicho = cambio_a_nivel(tabla["nivel_actual"], cambio_predicho)
        resultado = armar_predicciones(tabla, nivel_predicho, estacion, nombre_modelo, horizonte)
        if conjunto == "val":
            predicciones_val.append(resultado)
        else:
            predicciones_test.append(resultado)


def entrenar_random_forest(
    datos: dict,
    modelo_val: RandomForestRegressor | None = None,
) -> tuple[RandomForestRegressor, RandomForestRegressor]:
    """Entrena RandomForest en train y, si REENTRENAR_CON_VALIDACION está activo, reentrena en train + val."""
    if modelo_val is None:
        modelo_val = RandomForestRegressor(
            n_estimators=200,
            max_features=0.33,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=SEMILLA,
        )
    modelo_val.fit(datos["x_train"], datos["y_train"])

    if not REENTRENAR_CON_VALIDACION:
        return modelo_val, modelo_val

    x_train_val, y_train_val = concatenar_train_val(datos)
    modelo_test = RandomForestRegressor(**modelo_val.get_params())
    modelo_test.fit(x_train_val, y_train_val)
    return modelo_val, modelo_test


def entrenar_xgboost(
    datos: dict,
    modelo_val: XGBRegressor | None = None,
) -> tuple[XGBRegressor, XGBRegressor]:
    """Entrena XGBoost con parada temprana en val y reentrena en train + val sin parada temprana."""
    if modelo_val is None:
        modelo_val = XGBRegressor(
            n_estimators=2000,
            learning_rate=0.03,
            # Estructura elegida por Optuna en los bloques anuales 2010-2019 (ajustar_hiperparametros.py)
            max_depth=5,
            min_child_weight=3,
            subsample=0.53,
            colsample_bytree=0.47,
            reg_lambda=0.26,
            objective="reg:absoluteerror",
            early_stopping_rounds=100,
            random_state=SEMILLA,
            n_jobs=-1,
        )
    modelo_val.fit(datos["x_train"], datos["y_train"], eval_set=[(datos["x_val"], datos["y_val"])], verbose=False)

    if not REENTRENAR_CON_VALIDACION:
        return modelo_val, modelo_val

    # best_iteration es base 0 en XGBoost; +1 obtiene la cantidad real de árboles
    mejor_iteracion = int(modelo_val.best_iteration) + 1
    n_estimators_refit = escalar_iteraciones(mejor_iteracion, len(datos["x_train"]), len(datos["x_val"]))
    parametros = modelo_val.get_params()
    parametros["n_estimators"] = n_estimators_refit
    parametros["early_stopping_rounds"] = None

    x_train_val, y_train_val = concatenar_train_val(datos)
    modelo_test = XGBRegressor(**parametros)
    modelo_test.fit(x_train_val, y_train_val, verbose=False)
    return modelo_val, modelo_test


def entrenar_lightgbm(
    datos: dict,
    modelo_val: LGBMRegressor | None = None,
) -> tuple[LGBMRegressor, LGBMRegressor]:
    """Entrena LightGBM con parada temprana en val y reentrena en train + val sin parada temprana."""
    if modelo_val is None:
        modelo_val = LGBMRegressor(
            n_estimators=3000,
            learning_rate=0.02,
            # Estructura elegida por Optuna en los bloques anuales 2010-2019 (ajustar_hiperparametros.py)
            num_leaves=27,
            min_child_samples=10,
            subsample=0.74,
            subsample_freq=1,
            colsample_bytree=0.45,
            reg_lambda=3.87,
            min_split_gain=0.11,
            objective="l1",
            random_state=SEMILLA,
            n_jobs=-1,
            verbose=-1,
        )
    parada_temprana = lightgbm.early_stopping(stopping_rounds=150, verbose=False)
    modelo_val.fit(
        datos["x_train"],
        datos["y_train"],
        eval_X=datos["x_val"],
        eval_y=datos["y_val"],
        callbacks=[parada_temprana],
    )

    if not REENTRENAR_CON_VALIDACION:
        return modelo_val, modelo_val

    mejor_iteracion = int(modelo_val.best_iteration_ or modelo_val.n_estimators)
    n_estimators_refit = escalar_iteraciones(mejor_iteracion, len(datos["x_train"]), len(datos["x_val"]))
    parametros = modelo_val.get_params()
    parametros["n_estimators"] = n_estimators_refit

    x_train_val, y_train_val = concatenar_train_val(datos)
    modelo_test = LGBMRegressor(**parametros)
    modelo_test.fit(x_train_val, y_train_val)
    return modelo_val, modelo_test


def ejecutar_random_forest(niveles: pd.DataFrame, observados: pd.DataFrame, estacion: str) -> dict:
    """Entrena y evalúa RandomForest por horizonte para una estación objetivo."""
    predicciones_val = []
    predicciones_test = []
    for horizonte in HORIZONTES:
        # === Preparación de datos ===
        datos = preparar_datos(niveles, observados, estacion, horizonte)

        # === Definición del modelo ===
        modelo_val = RandomForestRegressor(
            n_estimators=200,
            max_features=0.33,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=SEMILLA,
        )

        # === Entrenamiento ===
        # [JUSTIFICACIÓN]: se ajusta modelo_val solo en train y se reentrena con los mismos hiperparámetros
        # sobre train + val para prueba y futuro, manteniendo intactas las predicciones de validación.
        modelo_val, modelo_test = entrenar_random_forest(datos, modelo_val=modelo_val)

        # === Evaluación ===
        evaluar_modelo_arbol(
            modelo_val, modelo_test, datos, estacion, "RandomForest", horizonte, predicciones_val, predicciones_test
        )

    return evaluar_y_guardar(estacion, "RandomForest", pd.concat(predicciones_val), pd.concat(predicciones_test))


def ejecutar_xgboost(niveles: pd.DataFrame, observados: pd.DataFrame, estacion: str) -> dict:
    """Entrena y evalúa XGBoost por horizonte para una estación objetivo."""
    predicciones_val = []
    predicciones_test = []
    for horizonte in HORIZONTES:
        # === Preparación de datos ===
        datos = preparar_datos(niveles, observados, estacion, horizonte)

        # === Definición del modelo ===
        modelo_val = XGBRegressor(
            n_estimators=2000,
            learning_rate=0.03,
            # Estructura elegida por Optuna en los bloques anuales 2010-2019 (ajustar_hiperparametros.py)
            max_depth=5,
            min_child_weight=3,
            subsample=0.53,
            colsample_bytree=0.47,
            reg_lambda=0.26,
            objective="reg:absoluteerror",
            early_stopping_rounds=100,
            random_state=SEMILLA,
            n_jobs=-1,
        )

        # === Entrenamiento ===
        # [JUSTIFICACIÓN]: la parada temprana en validación determina best_iteration; luego se reentrena
        # sin parada temprana en train + val escalando n_estimators para predecir prueba y futuro.
        modelo_val, modelo_test = entrenar_xgboost(datos, modelo_val=modelo_val)

        # === Evaluación ===
        evaluar_modelo_arbol(
            modelo_val, modelo_test, datos, estacion, "XGBoost", horizonte, predicciones_val, predicciones_test
        )

    return evaluar_y_guardar(estacion, "XGBoost", pd.concat(predicciones_val), pd.concat(predicciones_test))


def ejecutar_lightgbm(niveles: pd.DataFrame, observados: pd.DataFrame, estacion: str) -> dict:
    """Entrena y evalúa LightGBM por horizonte para una estación objetivo."""
    predicciones_val = []
    predicciones_test = []
    for horizonte in HORIZONTES:
        # === Preparación de datos ===
        datos = preparar_datos(niveles, observados, estacion, horizonte)

        # === Definición del modelo ===
        modelo_val = LGBMRegressor(
            n_estimators=3000,
            learning_rate=0.02,
            # Estructura elegida por Optuna en los bloques anuales 2010-2019 (ajustar_hiperparametros.py)
            num_leaves=27,
            min_child_samples=10,
            subsample=0.74,
            subsample_freq=1,
            colsample_bytree=0.45,
            reg_lambda=3.87,
            min_split_gain=0.11,
            objective="l1",
            random_state=SEMILLA,
            n_jobs=-1,
            verbose=-1,
        )

        # === Entrenamiento ===
        # [JUSTIFICACIÓN]: la parada temprana en validación fija best_iteration_; luego se reentrena
        # sin parada temprana en train + val escalando n_estimators para predecir prueba y futuro.
        modelo_val, modelo_test = entrenar_lightgbm(datos, modelo_val=modelo_val)

        # === Evaluación ===
        evaluar_modelo_arbol(
            modelo_val, modelo_test, datos, estacion, "LightGBM", horizonte, predicciones_val, predicciones_test
        )

    return evaluar_y_guardar(estacion, "LightGBM", pd.concat(predicciones_val), pd.concat(predicciones_test))


def ejecutar() -> None:
    niveles, observados = cargar_datos()
    for estacion in ESTACIONES_OBJETIVO:
        ejecutar_random_forest(niveles, observados, estacion)
        ejecutar_xgboost(niveles, observados, estacion)
        ejecutar_lightgbm(niveles, observados, estacion)


if __name__ == "__main__":
    ejecutar()
