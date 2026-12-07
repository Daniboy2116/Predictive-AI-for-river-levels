import argparse
import os
import subprocess
import sys
import time

from src import contribucion
from src.configuracion import CAMBIOS_DE_REFERENCIA, HORIZONTE_PRINCIPAL, RANGO, RANGOS_ENTRENAMIENTO
from src.evaluate import cargar_metricas
from src.models import arima_model, ensamble, google_model, linea_base, lineal_model, neural_models, tree_models
from src.preprocessing import leer_serie, revisar_calidad

FAMILIAS = {
    "lineas_base": linea_base.ejecutar,
    "lineal": lineal_model.ejecutar,
    "arboles": tree_models.ejecutar,
    "arima": arima_model.ejecutar,          # SARIMAX con el orden elegido por AutoARIMA
    "timesfm": google_model.ejecutar_timesfm_estaciones,
    "prophet": google_model.ejecutar,
    "redes": neural_models.ejecutar,
    "ensamble": ensamble.ejecutar,
    "contribucion": contribucion.ejecutar,
}


def leer_argumentos() -> argparse.Namespace:
    lector = argparse.ArgumentParser(description="Entrena y evalúa los modelos de nivel del Orinoco.")
    lector.add_argument("--familias", nargs="+", choices=list(FAMILIAS.keys()), default=list(FAMILIAS.keys()),
                        help="familias a ejecutar (por defecto, todas)")
    lector.add_argument("--rango", choices=list(RANGOS_ENTRENAMIENTO.keys()) + ["ambos"], default=RANGO,
                        help="datos de entrenamiento: completo (1981-2025), reciente (2009-2025) o ambos")
    return lector.parse_args()


def mostrar_control_de_calidad() -> None:
    revision = revisar_calidad(leer_serie())
    confirmados = revision[revision["Confirmado"]].drop_duplicates(["Estacion", "Fecha"])
    print("Saltos confirmados (frente a dos estaciones vecinas):")
    if confirmados.empty:
        print("  ninguno")
    else:
        print(confirmados[["Estacion", "Fecha", "Salto"]].to_string(index=False))

    print("Cambios de referencia que se corrigen (src/configuracion.py):")
    for estacion, fecha, salto in CAMBIOS_DE_REFERENCIA:
        print("  ", estacion, fecha, "%+.2f m" % salto)
    print("Si aparece un salto confirmado que no está en la lista, hay que verificarlo y añadirlo.")


def entrenar_otro_rango(rango: str, familias: list) -> None:
    """El rango se fija al importar la configuración, así que cada rango corre en su propio proceso."""
    entorno = dict(os.environ, RANGO_ENTRENAMIENTO=rango, PYTHONIOENCODING="utf-8")
    comando = [sys.executable, __file__, "--rango", rango, "--familias"] + familias
    subprocess.run(comando, env=entorno, check=True)


def main() -> None:
    argumentos = leer_argumentos()
    rangos_pedidos = list(RANGOS_ENTRENAMIENTO.keys()) if argumentos.rango == "ambos" else [argumentos.rango]
    if rangos_pedidos != [RANGO]:
        for rango in rangos_pedidos:
            entrenar_otro_rango(rango, argumentos.familias)
        return

    print("\n=== RANGO DE ENTRENAMIENTO: " + RANGO + " (" + RANGOS_ENTRENAMIENTO[RANGO]["descripcion"] + ") ===")
    print("\n=== CONTROL DE CALIDAD ===")
    mostrar_control_de_calidad()

    inicio = time.perf_counter()
    for nombre_familia in FAMILIAS:
        if nombre_familia in argumentos.familias:
            print("\n=== " + nombre_familia.upper() + " ===")
            FAMILIAS[nombre_familia]()
    duracion = time.perf_counter() - inicio
    print("\nTiempo total: %.1f minutos" % (duracion / 60))

    tabla = cargar_metricas()
    tabla = tabla[tabla["Horizonte"] == HORIZONTE_PRINCIPAL]
    tabla = tabla.sort_values(["Estacion", "MAE"])
    tabla["MAE_cm"] = 100 * tabla["MAE"]
    tabla["RMSE_cm"] = 100 * tabla["RMSE"]
    print("\n=== RESUMEN A " + str(HORIZONTE_PRINCIPAL) + " DÍAS (prueba 2020-2025) ===")
    columnas = ["Estacion", "Modelo", "MAE_cm", "RMSE_cm", "NSE", "Mejora_vs_persistencia"]
    print(tabla[columnas].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
