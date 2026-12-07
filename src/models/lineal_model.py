import pandas as pd
from sklearn.linear_model import Ridge

from src.configuracion import ESTACIONES_OBJETIVO, HORIZONTES, REENTRENAR_CON_VALIDACION
from src.evaluate import armar_predicciones, calcular_metricas, evaluar_y_guardar
from src.preprocessing import cambio_a_nivel, cargar_datos, preparar_datos

VALORES_ALPHA = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


def seleccionar_mejor_alpha(x_train: pd.DataFrame, y_train: pd.Series, x_val: pd.DataFrame, y_val: pd.Series) -> float:
    """Selecciona el valor de alpha que minimiza el MAE en el conjunto de validación."""
    mejor_alpha = VALORES_ALPHA[0]
    mejor_mae = float("inf")
    for alpha in VALORES_ALPHA:
        candidato = Ridge(alpha=alpha)
        candidato.fit(x_train, y_train)
        mae_val = calcular_metricas(y_val, candidato.predict(x_val))["MAE"]
        if mae_val < mejor_mae:
            mejor_mae = mae_val
            mejor_alpha = alpha
    return mejor_alpha


def entrenar_ridge(
    datos: dict,
    mejor_alpha: float,
    modelo_val: Ridge | None = None,
) -> tuple[Ridge, Ridge]:
    """Entrena Ridge en train y, si REENTRENAR_CON_VALIDACION está activo, reentrena en train + val."""
    if modelo_val is None:
        modelo_val = Ridge(alpha=mejor_alpha)
    modelo_val.fit(datos["x_train"], datos["y_train"])

    if not REENTRENAR_CON_VALIDACION:
        return modelo_val, modelo_val

    x_train_val = pd.concat([datos["x_train"], datos["x_val"]])
    y_train_val = pd.concat([datos["y_train"], datos["y_val"]])
    modelo_test = Ridge(alpha=mejor_alpha)
    modelo_test.fit(x_train_val, y_train_val)
    return modelo_val, modelo_test


def ejecutar_ridge(niveles: pd.DataFrame, observados: pd.DataFrame, estacion: str) -> dict:
    """Entrena y evalúa Ridge por horizonte para una estación objetivo."""
    predicciones_val = []
    predicciones_test = []
    for horizonte in HORIZONTES:
        # === Preparación de datos ===
        datos = preparar_datos(niveles, observados, estacion, horizonte)

        # === Definición del modelo ===
        mejor_alpha = seleccionar_mejor_alpha(datos["x_train"], datos["y_train"], datos["x_val"], datos["y_val"])
        modelo_val = Ridge(alpha=mejor_alpha)

        # === Entrenamiento ===
        # [JUSTIFICACIÓN]: elegido alpha con validación, se reentrena Ridge sobre train + val con los
        # mismos rasgos escalados en train para predecir prueba y futuro sin contaminar validación.
        modelo_val, modelo_test = entrenar_ridge(datos, mejor_alpha, modelo_val=modelo_val)

        # === Evaluación ===
        for conjunto in ["val", "test", "futuro"]:
            if conjunto == "val":
                modelo_activo = modelo_val
            else:
                modelo_activo = modelo_test
            cambio_predicho = modelo_activo.predict(datos["x_" + conjunto])
            tabla = datos["tabla_" + conjunto]
            nivel_predicho = cambio_a_nivel(tabla["nivel_actual"], cambio_predicho)
            resultado = armar_predicciones(tabla, nivel_predicho, estacion, "Ridge", horizonte)
            if conjunto == "val":
                predicciones_val.append(resultado)
            else:
                predicciones_test.append(resultado)

    return evaluar_y_guardar(estacion, "Ridge", pd.concat(predicciones_val), pd.concat(predicciones_test))


def ejecutar() -> None:
    niveles, observados = cargar_datos()
    for estacion in ESTACIONES_OBJETIVO:
        ejecutar_ridge(niveles, observados, estacion)


if __name__ == "__main__":
    ejecutar()
