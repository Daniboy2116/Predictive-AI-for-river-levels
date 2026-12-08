"""Configuración central del proyecto: rutas, estaciones, horizontes, rango de entrenamiento y fechas de corte."""
import os
from pathlib import Path

CARPETA_PROYECTO = Path(__file__).resolve().parent.parent

# Serie auditada (data/auditoria/INFORME_AUDITORIA.md) sin imputados ni días aberrantes, corregida y extendida con
# INAMEH y Protección Civil (data/auditoria/scripts/11_serie_extendida.py): 1981-01-01 a 2026-12-07.
# La construye data/auditoria/scripts/08_serie_completa.py. No se usa la hoja "Entrenar" (Ciudad Bolívar corrida un día
# en 2020-2021). Ayacucho no tiene datos reales entre 2007-01-01 y 2008-11-30: ese hueco no se rellena.
RUTA_DATOS = CARPETA_PROYECTO / "data" / "niveles_reales_1981_2026.csv"
RUTA_LLUVIA = CARPETA_PROYECTO / "data" / "lluvia_subcuencas.csv"  # lo genera descargar_lluvia_gee.py
RUTA_LLUVIA_PRELIM = CARPETA_PROYECTO / "data" / "lluvia_subcuencas_prelim.csv"  # días aún sin definitivo: descargar_chirps_prelim.py
RUTA_ERA5 = CARPETA_PROYECTO / "data" / "era5_land_subcuencas.csv"  # lo genera descargar_era5_land_gee.py
# Lluvia pronosticada por GEFS (miembro de control) d01..d16 por subcuenca: reforecast 2000-2019 y operativo 2020+.
# Solo existe desde 2000, así que las variables tabulares se entrenan desde ese año.
RUTAS_GEFS = [CARPETA_PROYECTO / "data" / "gefs_lluvia_pronosticada.csv",  # descargar_gefs_reforecast.py
              CARPETA_PROYECTO / "data" / "gefs_operativo.csv"]  # descargar_gefs_operativo.py
RUTA_DATOS_SIMULADOS = CARPETA_PROYECTO / "data" / "datos_rios.xlsx"  # solo para probar el control de calidad
HOJA_DATOS_SIMULADOS = "Niveles"
COLUMNAS_EXCEL = {
    "Ayacucho": "Ayacucho",
    "Caicara": "Caicara",
    "Ciudad_Bolivar": "Ciudad_Bolivar",
    "Palua": "Palua",
}

# Desde qué fecha se entrena. "completo" aprovecha 1981-2008 (mejor en la prueba: ver experimento del 2026-10-29);
# "reciente" usa solo el bloque continuo 2009-2026. La prueba (2020-2026) es la misma en ambos.
RANGOS_ENTRENAMIENTO = {
    "completo": {"inicio": "1981-01-01", "descripcion": "1981-2026 (salta el hueco de Ayacucho 2007-2008)"},
    "reciente": {"inicio": "2009-01-01", "descripcion": "2009-2026"},
}
RANGO = os.environ.get("RANGO_ENTRENAMIENTO", "completo")
if RANGO not in RANGOS_ENTRENAMIENTO:
    raise ValueError("RANGO_ENTRENAMIENTO debe ser uno de " + str(list(RANGOS_ENTRENAMIENTO)))
INICIO_DATOS = RANGOS_ENTRENAMIENTO[RANGO]["inicio"]

CARPETA_BASE_SALIDA = CARPETA_PROYECTO / "outputs"
CARPETA_SALIDA = CARPETA_BASE_SALIDA / RANGO  # resultados de cada rango por separado
CARPETA_ESCALADORES = CARPETA_SALIDA / "escaladores"

ESTACIONES = ["Ayacucho", "Caicara", "Ciudad_Bolivar", "Palua"]
ESTACIONES_OBJETIVO = ["Ciudad_Bolivar", "Palua"]

NOMBRES_ESTACIONES = {
    "Ayacucho": "Puerto Ayacucho",
    "Caicara": "Caicara del Orinoco",
    "Ciudad_Bolivar": "Ciudad Bolívar",
    "Palua": "Palúa",
}

UMBRALES_ALERTA = {"Ciudad_Bolivar": 16.5}

# Los supuestos cambios de Ciudad Bolívar (1987-05-15 y 2019-01-01) son pulsos de 7-10 días, no escalones:
# frente a Caicara (t-4) la diferencia anual no cambia. Ver data/auditoria/INFORME_AUDITORIA.md, anexo D.
# Palúa: INAMEH bajó su cero 0,43 m el 2020-01-01 (sus tablas y gráficos de 2020-2023 lo confirman). La serie ya viene
# en la referencia actual desde 2020; esto lleva lo anterior a la misma referencia.
CAMBIOS_DE_REFERENCIA = [("Palua", "2020-01-01", -0.43)]

VECINAS_CONTROL = {
    "Ayacucho": [("Caicara", 14), ("Ciudad_Bolivar", 18)],
    "Caicara": [("Ciudad_Bolivar", 4), ("Palua", 4)],
    "Ciudad_Bolivar": [("Palua", 0), ("Caicara", -4)],
    "Palua": [("Ciudad_Bolivar", 0), ("Caicara", -4)],
}

SEMILLA = 42
HORIZONTE_PRINCIPAL = 14
HORIZONTE_MAXIMO = 14
HORIZONTES = list(range(1, HORIZONTE_MAXIMO + 1))
HORIZONTES_RESUMEN = [1, 3, 5, 7, 10, 14]

FECHA_FIN_TRAIN = "2016-12-31"
FECHA_FIN_VAL = "2019-12-31"
# Tras elegir hiperparámetros o parada temprana en validación, el modelo se reentrena con train + validación
# para generar las predicciones de prueba y futuro. Las predicciones de validación provienen siempre del
# modelo entrenado solo en train, ya que el ensamble apilado ajusta sus pesos sobre ellas y nunca debe
# evaluarse validación con un modelo que haya visto esos datos.
REENTRENAR_CON_VALIDACION = True

# Huecos de más de estos días no se interpolan (el de Ayacucho 2007-2008 dura 700): las muestras que los toquen se descartan
MAXIMO_HUECO_INTERPOLADO = 30

ARMONICOS_CALENDARIO = 3
ARMONICOS_CLIMATOLOGIA = 2
REZAGOS = [0, 1, 2, 3, 5, 7, 10, 15, 20, 30]
VENTANAS_TENDENCIA = [1, 3, 7, 15, 30]
VENTANAS_MEDIA_MOVIL = [7, 30]
# Lluvia CHIRPS acumulada en los últimos N días por subcuenca (columnas de data/lluvia_subcuencas.csv)
SUBCUENCAS_LLUVIA = ["Meta", "Guaviare", "Apure", "Ventuari", "Caroni"]
VENTANAS_LLUVIA = [3, 7, 15, 30, 60]
# Variables ERA5-Land por subcuenca (humedad del suelo, escorrentía y evaporación)
VENTANAS_ERA5_ESCORRENTIA = [7, 30, 90]
VENTANA_ERA5_EVAPORACION = 30
VENTANA_ERA5_CAMBIO_SWVL3 = 7
# Cajas aproximadas (lat mínima, lat máxima, lon mínima, lon máxima). Son rectángulos: incluyen algo de
# terreno vecino. shortcut: media simple sin ponderar por latitud ni máscara de cuenca.
CAJAS_SUBCUENCAS = {
    "Meta": (3.0, 6.5, -74.5, -67.5),
    "Guaviare": (1.0, 4.5, -75.5, -67.5),
    "Apure": (6.5, 10.0, -72.5, -66.5),
    "Ventuari": (3.5, 6.0, -67.5, -64.5),
    "Caroni": (4.5, 8.5, -64.5, -60.5),
}
PRIMER_ANIO_LLUVIA = 1981
ULTIMO_ANIO_LLUVIA = 2026

TEMPORADAS_HIDROLOGICAS = [
    {
        "nombre": "Estiaje / Aguas Bajas",
        "codigo": "estiaje",
        "meses": [1, 2, 3, 4],
        "color": "#38bdf8",
        "descripcion": "Periodo climatológico de niveles mínimos del río Orinoco.",
    },
    {
        "nombre": "Transición / Ascenso",
        "codigo": "transicion",
        "meses": [5, 6, 10, 11],
        "color": "#facc15",
        "descripcion": "Periodo de transición estacional con caudales intermedios.",
    },
    {
        "nombre": "Crecida / Aguas Altas",
        "codigo": "crecida",
        "meses": [7, 8, 9],
        "color": "#ef4444",
        "descripcion": "Periodo de crecida anual con máximos caudales e inundación.",
    },
    {
        "nombre": "Transición / Descenso",
        "codigo": "descenso",
        "meses": [12],
        "color": "#a78bfa",
        "descripcion": "Periodo de inicio de descenso hacia los niveles de estiaje.",
    },
]
