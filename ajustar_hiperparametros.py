"""Búsqueda de hiperparámetros con Optuna sobre pliegues anuales sin fuga de futuro."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMRegressor
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from experimentos import (
    ANIOS_BLOQUES,
    EXPERIMENTOS,
    _construir_tablas_bloques,
    acotar_hasta_validacion,
    calcular_mae_cm,
    escalar_variables,
    preparar_pliegue_bloques,
)
from src.configuracion import CARPETA_BASE_SALIDA, ESTACIONES_OBJETIVO, SEMILLA
from src.preprocessing import cargar_datos

CARPETA_HIPERPARAMETROS = CARPETA_BASE_SALIDA / "hiperparametros"
MODELOS_DISPONIBLES = ("lightgbm", "xgboost", "randomforest")
ESTIMADORES_ACTUALES_ARBOLES = 800
HORIZONTES_POR_DEFECTO = [7, 14]
TRIALS_POR_DEFECTO = 40


def construir_pliegues_base(
    horizontes: list[int],
) -> dict[tuple[int, str, int], dict[str, pd.DataFrame | pd.Series]]:
    """Construye una sola vez los pliegues escalados (2010-2019) del experimento base."""
    niveles, observados = cargar_datos()
    niveles_acotados, observados_acotados = acotar_hasta_validacion(niveles, observados)
    tablas_bloques = _construir_tablas_bloques(niveles_acotados, observados_acotados, horizontes)
    funcion_base = EXPERIMENTOS["base"]

    pliegues: dict[tuple[int, str, int], dict[str, pd.DataFrame | pd.Series]] = {}
    for anio in ANIOS_BLOQUES:
        for estacion in ESTACIONES_OBJETIVO:
            for horizonte in horizontes:
                tabla_base = tablas_bloques[(anio, estacion, horizonte)]
                tabla_train, tabla_eval, variables = preparar_pliegue_bloques(
                    niveles_acotados,
                    observados_acotados,
                    estacion,
                    horizonte,
                    anio,
                    funcion_base,
                    tabla_base=tabla_base,
                )
                x_train, x_eval = escalar_variables(tabla_train, tabla_eval, variables)
                pliegues[(anio, estacion, horizonte)] = {
                    "x_train": x_train,
                    "y_train": tabla_train["cambio"],
                    "x_eval": x_eval,
                    "tabla_eval": tabla_eval,
                }
    return pliegues


def sugerir_parametros_lightgbm(trial: optuna.Trial) -> dict[str, Any]:
    """Muestrea el espacio de hiperparámetros para LightGBM."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 300, 2000, step=100),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 200, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.5),
    }


def sugerir_parametros_xgboost(trial: optuna.Trial) -> dict[str, Any]:
    """Muestrea el espacio de hiperparámetros para XGBoost."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 300, 2000, step=100),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 50, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


def sugerir_parametros_randomforest(trial: optuna.Trial) -> dict[str, Any]:
    """Muestrea el espacio de hiperparámetros para RandomForest."""
    n_estimators = trial.suggest_int("n_estimators", 200, 600, step=100)
    max_features = trial.suggest_float("max_features", 0.1, 0.6)
    min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 30, log=True)
    usar_max_depth = trial.suggest_categorical("usar_max_depth", [False, True])
    if usar_max_depth:
        max_depth: int | None = trial.suggest_int("max_depth", 8, 40)
    else:
        max_depth = None

    return {
        "n_estimators": n_estimators,
        "max_features": max_features,
        "min_samples_leaf": min_samples_leaf,
        "max_depth": max_depth,
    }


def muestrear_parametros(nombre_modelo: str, trial: optuna.Trial) -> dict[str, Any]:
    """Despacha el muestreo de hiperparámetros según el modelo elegido."""
    if nombre_modelo == "lightgbm":
        return sugerir_parametros_lightgbm(trial)
    if nombre_modelo == "xgboost":
        return sugerir_parametros_xgboost(trial)
    if nombre_modelo == "randomforest":
        return sugerir_parametros_randomforest(trial)
    raise ValueError(f"Modelo no soportado: {nombre_modelo}")


def crear_estimador(
    nombre_modelo: str,
    parametros: dict[str, Any],
) -> LGBMRegressor | XGBRegressor | RandomForestRegressor:
    """Instancia el estimador configurado con parámetros fijos y los muestreados."""
    if nombre_modelo == "lightgbm":
        return LGBMRegressor(
            objective="l1",
            learning_rate=0.03,
            subsample_freq=1,
            random_state=SEMILLA,
            verbose=-1,
            n_jobs=-1,
            **parametros,
        )
    if nombre_modelo == "xgboost":
        return XGBRegressor(
            objective="reg:absoluteerror",
            learning_rate=0.03,
            tree_method="hist",
            random_state=SEMILLA,
            n_jobs=-1,
            **parametros,
        )
    if nombre_modelo == "randomforest":
        return RandomForestRegressor(
            random_state=SEMILLA,
            n_jobs=-1,
            **parametros,
        )
    raise ValueError(f"Modelo no soportado: {nombre_modelo}")


def parametros_produccion_iniciales(nombre_modelo: str) -> dict[str, Any]:
    """Devuelve la configuración actual de producción (src/models/tree_models.py) para el trial 0."""
    if nombre_modelo == "lightgbm":
        # reg_lambda=0.0 en LightGBM se aproxima al límite inferior del espacio logarítmico (1e-3).
        return {
            "n_estimators": ESTIMADORES_ACTUALES_ARBOLES,
            "num_leaves": 31,
            "min_child_samples": 40,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1e-3,
            "min_split_gain": 0.0,
        }
    if nombre_modelo == "xgboost":
        return {
            "n_estimators": ESTIMADORES_ACTUALES_ARBOLES,
            "max_depth": 4,
            "min_child_weight": 1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        }
    if nombre_modelo == "randomforest":
        return {
            "n_estimators": 200,
            "max_features": 0.33,
            "min_samples_leaf": 5,
            "usar_max_depth": False,
        }
    raise ValueError(f"Modelo no soportado: {nombre_modelo}")


def _extraer_anios_ordenados(
    pliegues: dict[tuple[int, str, int], dict[str, pd.DataFrame | pd.Series]],
) -> list[int]:
    """Extrae la lista ordenada de años presentes en el diccionario de pliegues."""
    anios = set()
    for clave in pliegues:
        anios.add(clave[0])
    return sorted(anios)


def evaluar_trial(
    trial: optuna.Trial,
    nombre_modelo: str,
    pliegues: dict[tuple[int, str, int], dict[str, pd.DataFrame | pd.Series]],
) -> float:
    """Evalúa un trial sobre todos los pliegues anuales y reporta la media acumulada para poda."""
    if not pliegues:
        raise ValueError("El diccionario de pliegues no puede estar vacío.")

    parametros = muestrear_parametros(nombre_modelo, trial)
    anios = _extraer_anios_ordenados(pliegues)
    claves_ordenadas = sorted(pliegues.keys())
    maes: list[float] = []

    for paso, anio in enumerate(anios):
        for clave in claves_ordenadas:
            if clave[0] != anio:
                continue
            datos_pliegue = pliegues[clave]
            estimador = crear_estimador(nombre_modelo, parametros)
            estimador.fit(datos_pliegue["x_train"], datos_pliegue["y_train"])
            cambio_predicho = estimador.predict(datos_pliegue["x_eval"])
            mae_cm = calcular_mae_cm(datos_pliegue["tabla_eval"], cambio_predicho)
            maes.append(mae_cm)

        media_acumulada = float(np.mean(maes))
        trial.report(media_acumulada, step=paso)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return float(np.mean(maes))


def crear_funcion_objetivo(
    nombre_modelo: str,
    pliegues: dict[tuple[int, str, int], dict[str, pd.DataFrame | pd.Series]],
) -> Callable[[optuna.Trial], float]:
    """Construye la función objetivo ligada al modelo y a los pliegues precalculados."""

    def objetivo(trial: optuna.Trial) -> float:
        return evaluar_trial(trial, nombre_modelo, pliegues)

    return objetivo


def _tiene_trials_completos(study: optuna.Study) -> bool:
    """Indica si el estudio cuenta con al menos un trial completado."""
    for trial in study.trials:
        if trial.state == optuna.trial.TrialState.COMPLETE:
            return True
    return False


def imprimir_progreso_trial(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
    """Imprime en consola el MAE obtenido en el trial y el mejor acumulado hasta el momento."""
    if _tiene_trials_completos(study):
        mejor_texto = f"{study.best_value:.4f} cm"
    else:
        mejor_texto = "-"

    if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None:
        print(f"Trial {trial.number}: MAE = {trial.value:.4f} cm | Mejor hasta ahora = {mejor_texto}")
    elif trial.state == optuna.trial.TrialState.PRUNED:
        print(f"Trial {trial.number}: podado | Mejor hasta ahora = {mejor_texto}")
    else:
        print(f"Trial {trial.number}: estado = {trial.state.name} | Mejor hasta ahora = {mejor_texto}")


def _obtener_valor_trial_inicial(study: optuna.Study) -> float | None:
    """Recupera el MAE del trial 0 correspondiente a los hiperparámetros actuales."""
    for trial in study.trials:
        if trial.number == 0 and trial.value is not None:
            return float(trial.value)
    return None


def normalizar_mejores_parametros(nombre_modelo: str, parametros: dict[str, Any]) -> dict[str, Any]:
    """Convierte banderas auxiliares de Optuna en parámetros directos del estimador."""
    normalizados = dict(parametros)
    if nombre_modelo == "randomforest" and "usar_max_depth" in normalizados:
        usar_max_depth = bool(normalizados.pop("usar_max_depth"))
        if not usar_max_depth:
            normalizados["max_depth"] = None
    return normalizados


def guardar_resultados_busqueda(
    study: optuna.Study,
    nombre_modelo: str,
    horizontes: list[int],
    carpeta_salida: Path = CARPETA_HIPERPARAMETROS,
) -> tuple[Path, Path]:
    """Guarda el resumen JSON del estudio y la tabla completa de trials en CSV."""
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    ruta_json = carpeta_salida / f"{nombre_modelo}.json"
    ruta_csv = carpeta_salida / f"{nombre_modelo}_trials.csv"

    mejores_parametros: dict[str, Any] = {}
    mejor_valor: float | None = None
    if _tiene_trials_completos(study):
        mejores_parametros = normalizar_mejores_parametros(nombre_modelo, study.best_params)
        mejor_valor = float(study.best_value)

    contenido_json = {
        "modelo": nombre_modelo,
        "horizontes": horizontes,
        "mejores_parametros": mejores_parametros,
        "mejor_valor_mae_cm": mejor_valor,
        "valor_configuracion_actual_mae_cm": _obtener_valor_trial_inicial(study),
        "numero_trials": len(study.trials),
        "fecha_ejecucion": datetime.now().isoformat(timespec="seconds"),
    }
    with open(ruta_json, "w", encoding="utf-8") as archivo:
        json.dump(contenido_json, archivo, indent=2, ensure_ascii=False)

    tabla_trials = study.trials_dataframe()
    tabla_trials.to_csv(ruta_csv, index=False)
    return ruta_json, ruta_csv


def ejecutar_busqueda(
    nombre_modelo: str,
    trials: int,
    horizontes: list[int],
    carpeta_salida: Path = CARPETA_HIPERPARAMETROS,
    pliegues: dict[tuple[int, str, int], dict[str, pd.DataFrame | pd.Series]] | None = None,
) -> tuple[optuna.Study, Path, Path]:
    """Ejecuta o reanuda la búsqueda de hiperparámetros con SQLite, TPESampler y MedianPruner."""
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    if pliegues is None:
        pliegues = construir_pliegues_base(horizontes)

    ruta_db = carpeta_salida / "optuna.db"
    almacenamiento = f"sqlite:///{ruta_db.as_posix()}"
    study = optuna.create_study(
        study_name=nombre_modelo,
        storage=almacenamiento,
        load_if_exists=True,
        direction="minimize",
        sampler=TPESampler(seed=SEMILLA),
        pruner=MedianPruner(),
    )

    if len(study.trials) == 0:
        study.enqueue_trial(parametros_produccion_iniciales(nombre_modelo))

    objetivo = crear_funcion_objetivo(nombre_modelo, pliegues)
    study.optimize(objetivo, n_trials=trials, callbacks=[imprimir_progreso_trial])

    ruta_json, ruta_csv = guardar_resultados_busqueda(study, nombre_modelo, horizontes, carpeta_salida)
    return study, ruta_json, ruta_csv


def parsear_argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    """Parsea los argumentos de línea de comandos para la optimización de hiperparámetros."""
    parser = argparse.ArgumentParser(
        description="Búsqueda de hiperparámetros con Optuna para pronóstico del río Orinoco."
    )
    parser.add_argument(
        "--modelo",
        choices=list(MODELOS_DISPONIBLES),
        required=True,
        help="Modelo de árbol a optimizar.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=TRIALS_POR_DEFECTO,
        help="Cantidad de trials de Optuna a ejecutar.",
    )
    parser.add_argument(
        "--horizontes",
        nargs="+",
        type=int,
        default=list(HORIZONTES_POR_DEFECTO),
        help="Horizontes de pronóstico en días a promediar.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Punto de entrada principal del script de ajuste de hiperparámetros."""
    args = parsear_argumentos(argv)
    study, ruta_json, ruta_csv = ejecutar_busqueda(
        nombre_modelo=args.modelo,
        trials=args.trials,
        horizontes=args.horizontes,
    )
    print(f"\nMejor MAE (cm): {study.best_value:.4f}")
    print(f"Mejores parámetros: {normalizar_mejores_parametros(args.modelo, study.best_params)}")
    print(f"Resumen guardado en: {ruta_json}")
    print(f"Trials guardados en: {ruta_csv}")


if __name__ == "__main__":
    main()
