import os
import subprocess
import sys
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.configuracion import (
    CARPETA_BASE_SALIDA, CARPETA_PROYECTO, ESTACIONES, FECHA_FIN_TRAIN, FECHA_FIN_VAL, HORIZONTE_MAXIMO,
    NOMBRES_ESTACIONES, RANGOS_ENTRENAMIENTO, RUTA_LLUVIA, SUBCUENCAS_LLUVIA, UMBRALES_ALERTA,
)
from src.eventos import (
    armar_evento, armar_ranking, cargar_metricas_rango, cargar_predicciones_rango, clasificar_temporada, mae_de_prueba,
    redactar_boletin,
)
from src.preprocessing import cargar_datos

COLORES_MODELOS = {
    "Persistencia": "#64748b",
    "Climatologia": "#94a3b8",
    "AnomaliaAmortiguada": "#78716c",
    "Ridge": "#0284c7",
    "RandomForest": "#16a34a",
    "XGBoost": "#059669",
    "LightGBM": "#65a30d",
    "SARIMAX": "#d97706",
    "TimesFM": "#dc2626",
    "Prophet": "#ea580c",
    "LSTM": "#7c3aed",
    "CNN1D": "#db2777",
    "Transformer": "#2563eb",
    "Ensamble": "#a16207",
}

COLORES_ESTACIONES = {
    "Ayacucho": "#7c3aed",
    "Caicara": "#0284c7",
    "Ciudad_Bolivar": "#f59e0b",
    "Palua": "#16a34a",
}

ESTACIONES_GEO = {
    "Ayacucho": {
        "nombre": "Puerto Ayacucho",
        "lat": 5.6606,
        "lon": -67.6256,
        "tipo": "Entrada (Aguas arriba)",
        "descripcion": "Estación cabecera de la cuenca media. Tiempo de viaje a Caicara: ~14 días.",
    },
    "Caicara": {
        "nombre": "Caicara del Orinoco",
        "lat": 7.6228,
        "lon": -66.1628,
        "tipo": "Intermedia (Aguas arriba)",
        "descripcion": "Punto de confluencia con el río Apure. Tiempo de viaje a Ciudad Bolívar: ~4 días.",
    },
    "Ciudad_Bolivar": {
        "nombre": "Ciudad Bolívar",
        "lat": 8.1406,
        "lon": -63.5481,
        "tipo": "Objetivo de Pronóstico",
        "descripcion": "Estación hidrométrica histórica (Angostura). Umbral de alerta por crecida: 16.50 m.",
    },
    "Palua": {
        "nombre": "Palúa (San Félix)",
        "lat": 8.3567,
        "lon": -62.6844,
        "tipo": "Objetivo de Pronóstico",
        "descripcion": "Confluencia del Río Caroní con el Orinoco en Ciudad Guayana.",
    },
}

ESTILO_CSS = """
<style>
:root {
    /* 60 % dominante: bruma de río */
    --c-fondo: #e6edf3;
    --c-superficie: #f6f9fb;
    --c-superficie-2: #dbe5ee;
    --c-borde: #c9d6e2;

    /* 25 % secundario: río profundo */
    --c-profundo: #0c2d48;
    --c-profundo-2: #143d5e;
    --c-profundo-borde: #1f4a6e;
    --c-profundo-texto: #e6f0f7;
    --c-profundo-tenue: #9fb6c9;

    /* 10 % acento: teal */
    --c-acento: #0e7490;
    --c-acento-hover: #0b5f75;
    --c-acento-suave: #cfe8ef;
    --c-primario: var(--c-acento);

    /* 5 % resalto: ámbar */
    --c-resalto: #f59e0b;
    --c-resalto-texto: #78350f;

    /* Textos sobre fondo y superficies claras */
    --c-texto: #0f2537;
    --c-texto-2: #3d5568;
    --c-texto-3: #5f7689;

    /* Estados y partición */
    --c-sube: #b45309;
    --c-baja: var(--c-acento);
    --c-alerta: #dc2626;
    --c-train: var(--c-acento);
    --c-validacion: var(--c-resalto);
    --c-prueba: #f87171;

    --radio-sm: 8px;
    --radio-md: 12px;
    --radio-lg: 16px;
    --sombra-1: 0 1px 2px rgba(12, 45, 72, 0.06), 0 1px 1px rgba(12, 45, 72, 0.04);
    --sombra-2: 0 6px 16px rgba(12, 45, 72, 0.09), 0 2px 4px rgba(12, 45, 72, 0.04);
    --dur-rapida: 160ms;
    --dur-media: 240ms;
    --curva: cubic-bezier(.2, .8, .2, 1);
}

@keyframes aparecer {
    from {
        opacity: 0;
        transform: translateY(4px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.stApp {
    background: var(--c-fondo);
    color: var(--c-texto);
    font-variant-numeric: tabular-nums;
}
header[data-testid="stHeader"],
[data-testid="stAppHeader"] {
    background: transparent;
}
.stApp a {
    color: var(--c-acento);
}
.stApp a:hover {
    color: var(--c-acento-hover);
}
.stApp h2,
.stApp h3,
.stApp h4 {
    color: var(--c-texto);
    font-weight: 600;
    letter-spacing: -0.01em;
}
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {
    color: var(--c-texto-2);
}

/* Barra lateral oscura (25 % río profundo) */
section[data-testid="stSidebar"] {
    background: var(--c-profundo);
    color: var(--c-profundo-texto);
    border-right: 1px solid var(--c-profundo-borde);
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
section[data-testid="stSidebar"] [data-testid="stRadio"] label,
section[data-testid="stSidebar"] [data-testid="stAlert"] p {
    color: var(--c-profundo-texto);
}
section[data-testid="stSidebar"] a {
    color: #7dd3fc;
}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
section[data-testid="stSidebar"] .seccion-titulo {
    color: var(--c-profundo-tenue);
}
section[data-testid="stSidebar"] [data-testid="stTooltipIcon"],
section[data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"] svg {
    color: var(--c-profundo-tenue);
    fill: var(--c-profundo-tenue);
}
section[data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"]:hover svg {
    color: var(--c-profundo-texto);
    fill: var(--c-profundo-texto);
}
section[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background-color: var(--c-profundo-2);
    border-color: var(--c-profundo-borde);
    color: var(--c-profundo-texto);
}
section[data-testid="stSidebar"] [data-baseweb="select"] svg {
    fill: var(--c-profundo-tenue);
}
section[data-testid="stSidebar"] .stButton > button {
    background: var(--c-profundo-2);
    border: 1px solid var(--c-profundo-borde);
    color: var(--c-profundo-texto);
}
section[data-testid="stSidebar"] .stButton > button:hover:not(:disabled) {
    background: var(--c-acento);
    border-color: var(--c-acento);
    color: #ffffff;
}
section[data-testid="stSidebar"] .stButton > button:disabled {
    opacity: 0.55;
    color: var(--c-profundo-tenue);
}
section[data-testid="stSidebar"] [data-testid="stExpander"] details {
    background: var(--c-profundo-2);
    border-color: var(--c-profundo-borde);
    color: var(--c-profundo-texto);
}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary,
section[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
    color: var(--c-profundo-texto);
    fill: var(--c-profundo-texto);
}
section[data-testid="stSidebar"] [data-testid="stCode"] pre,
section[data-testid="stSidebar"] pre {
    background: #092237;
    color: var(--c-profundo-texto);
    border: 1px solid var(--c-profundo-borde);
}
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button,
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] button {
    color: var(--c-profundo-tenue);
}

/* Banda de cabecera */
.cabecera {
    margin: 0 0 1.25rem 0;
    padding: 1.5rem 1.75rem;
    border-radius: var(--radio-lg);
    background: var(--c-profundo);
    box-shadow: var(--sombra-2);
}
.cabecera h1 {
    margin: 0;
    padding: 0;
    color: #ffffff;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.2;
}
.cabecera p {
    margin: 0.35rem 0 0.9rem 0;
    color: var(--c-profundo-texto);
    font-size: 0.95rem;
}
.chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
}
.chip {
    display: inline-flex;
    align-items: baseline;
    gap: 0.4rem;
    padding: 0.25rem 0.75rem;
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 9999px;
    background: rgba(255, 255, 255, 0.08);
    font-size: 0.78rem;
    line-height: 1.5;
}
.chip-etiqueta {
    color: var(--c-profundo-tenue);
}
.chip-valor {
    color: #ffffff;
    font-weight: 600;
}
.seccion-titulo {
    margin: 0 0 0.5rem 0;
    color: var(--c-texto-2);
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.seccion-titulo-resalto {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.2rem 0.7rem;
    border: 1px solid color-mix(in srgb, var(--c-resalto) 38%, var(--c-borde));
    border-radius: 9999px;
    background: color-mix(in srgb, var(--c-resalto) 14%, var(--c-superficie));
    color: var(--c-resalto-texto);
}
.seccion-titulo-resalto::before {
    content: "";
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--c-resalto);
}

/* Tarjetas de métricas y avisos */
.tarjeta {
    min-width: 0;
    padding: 0.85rem 1rem;
    border: 1px solid var(--c-borde);
    border-radius: var(--radio-md);
    background: var(--c-superficie);
    box-shadow: var(--sombra-1);
    transition: transform var(--dur-rapida) var(--curva), box-shadow var(--dur-rapida) var(--curva);
}
.tarjeta::before {
    content: "";
    display: block;
    width: 20px;
    height: 3px;
    margin-bottom: 0.6rem;
    border-radius: 2px;
    background: var(--acento, var(--c-acento));
}
.tarjeta:hover {
    transform: translateY(-1px);
    box-shadow: var(--sombra-2);
}
.tarjeta-etiqueta {
    color: var(--c-texto-2);
    font-size: 0.8rem;
    font-weight: 500;
    line-height: 1.25;
}
.tarjeta-valor {
    margin-top: 0.15rem;
    color: var(--c-texto);
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.2;
    white-space: nowrap;
}
.tarjeta-detalle {
    margin-top: 0.35rem;
    color: var(--c-texto-2);
    font-size: 0.78rem;
    line-height: 1.35;
}
.linea {
    display: block;
    margin-top: 0.1rem;
}
.delta-sube {
    color: var(--c-sube);
    font-weight: 600;
}
.delta-baja {
    color: var(--c-baja);
    font-weight: 600;
}
.delta-neutro {
    color: var(--c-texto-2);
    font-weight: 600;
}
.umbral-ok {
    color: var(--c-texto-2);
}
.umbral-alerta {
    color: var(--c-alerta);
    font-weight: 600;
}
.aviso {
    margin: 0.25rem 0 1rem 0;
    padding: 0.8rem 1.1rem;
    border: 1px solid color-mix(in srgb, var(--acento) 22%, var(--c-borde));
    border-left: 4px solid var(--acento);
    border-radius: var(--radio-md);
    background: color-mix(in srgb, var(--acento) 7%, var(--c-superficie));
}
.aviso-resalto {
    border-color: color-mix(in srgb, var(--c-resalto) 28%, var(--c-borde));
    border-left: 4px solid var(--c-resalto);
    background: color-mix(in srgb, var(--c-resalto) 10%, var(--c-superficie));
}
.aviso-titulo {
    color: var(--c-texto);
    font-size: 1.02rem;
    font-weight: 700;
    letter-spacing: -0.01em;
}
.aviso-cuerpo {
    margin-top: 0.25rem;
    color: var(--c-texto-2);
    font-size: 0.88rem;
    line-height: 1.4;
}
.acento-texto {
    color: var(--acento);
}
.aviso-resalto .acento-texto {
    color: var(--c-resalto-texto);
}
.geo-card {
    margin-bottom: 0.8rem;
    padding: 1rem 1.2rem;
    border: 1px solid var(--c-borde);
    border-radius: var(--radio-md);
    background: var(--c-superficie);
    box-shadow: var(--sombra-1);
    transition: transform var(--dur-rapida) var(--curva), box-shadow var(--dur-rapida) var(--curva);
}
.geo-card:hover {
    transform: translateY(-1px);
    box-shadow: var(--sombra-2);
}
.geo-card h4 {
    margin: 0 0 0.3rem 0;
    color: var(--c-acento);
    font-size: 1.05rem;
}
.geo-card p {
    margin: 0;
    color: var(--c-texto-2);
    font-size: 0.88rem;
}
.badge {
    display: inline-block;
    margin-bottom: 0.4rem;
    padding: 0.15rem 0.6rem;
    border-radius: 9999px;
    background: var(--c-acento-suave);
    color: var(--c-acento-hover);
    font-size: 0.72rem;
    font-weight: 600;
}

/* Partición del dataset en la barra lateral */
.particion-barra {
    display: flex;
    gap: 2px;
    height: 10px;
    margin: 0.25rem 0 0.8rem 0;
    overflow: hidden;
    border-radius: 9999px;
}
.particion-tramo {
    min-width: 4px;
    transition: flex var(--dur-media) var(--curva);
}
.particion-train {
    background: var(--c-train);
}
.particion-validacion {
    background: var(--c-validacion);
}
.particion-prueba {
    background: var(--c-prueba);
}
.particion-leyenda {
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
}
.particion-item {
    display: flex;
    align-items: flex-start;
    gap: 0.5rem;
    font-size: 0.78rem;
    line-height: 1.3;
}
.particion-punto {
    flex: none;
    width: 8px;
    height: 8px;
    margin-top: 0.3rem;
    border-radius: 50%;
}
.particion-nombre {
    display: block;
    color: var(--c-texto);
    font-weight: 600;
}
.particion-fechas {
    color: var(--c-texto-2);
}
section[data-testid="stSidebar"] .particion-nombre {
    color: var(--c-profundo-texto);
}
section[data-testid="stSidebar"] .particion-fechas {
    color: var(--c-profundo-tenue);
}

/* Pestañas tipo segmentado (Streamlit 1.66 usa react-aria: role="tablist" y data-testid="stTab") */
[role="tablist"] {
    gap: 0.25rem;
    width: fit-content;
    max-width: 100%;
    padding: 4px;
    overflow-x: auto;
    border: none;
    border-radius: var(--radio-md);
    background: var(--c-profundo);
}
[role="tablist"]::after,
[data-testid="stTab"] .react-aria-SelectionIndicator {
    display: none;
}
[data-testid="stTab"] {
    height: auto;
    padding: 0.45rem 1rem;
    border: none;
    border-radius: var(--radio-sm);
    background: transparent;
    color: var(--c-profundo-tenue);
    transition: color var(--dur-rapida) var(--curva), background-color var(--dur-rapida) var(--curva),
        box-shadow var(--dur-rapida) var(--curva);
}
[data-testid="stTab"]::before,
[data-testid="stTab"]::after {
    display: none;
}
[data-testid="stTab"]:hover {
    color: #ffffff;
    background: rgba(255, 255, 255, 0.06);
}
[data-testid="stTab"][aria-selected="true"] {
    background: var(--c-acento);
    color: #ffffff;
    box-shadow: var(--sombra-1);
}
[data-testid="stTab"] p {
    color: inherit;
    font-size: 0.9rem;
    font-weight: 500;
}

/* Contenedores de gráficas, tablas, expanders e inputs del cuerpo principal */
[data-testid="stPlotlyChart"] {
    padding: 8px;
    overflow: hidden;
    border: 1px solid var(--c-borde);
    border-radius: var(--radio-lg);
    background: var(--c-superficie);
    box-shadow: var(--sombra-1);
}
[data-testid="stDataFrame"] {
    overflow: hidden;
    border: 1px solid var(--c-borde);
    border-radius: var(--radio-md);
    background: var(--c-superficie);
}
[data-testid="stMain"] [data-testid="stExpander"] details {
    border-color: var(--c-borde);
    border-radius: var(--radio-md);
    background: var(--c-superficie);
}
[data-testid="stMain"] [data-baseweb="select"] > div,
[data-testid="stMain"] [data-baseweb="input"] {
    border-color: var(--c-borde);
    background-color: var(--c-superficie);
    color: var(--c-texto);
}
[data-testid="stMain"] [data-testid="stSlider"] {
    padding: 0.5rem 0.75rem;
    border: 1px solid var(--c-borde);
    border-radius: var(--radio-md);
    background: var(--c-superficie);
}

/* Pills de modelos: en varias líneas y con acento teal al seleccionar */
[data-testid="stButtonGroup"] > div {
    flex-wrap: wrap;
    overflow: visible;
}
[data-testid="stButtonGroup"] button[data-testid="stBaseButton-pills"] {
    border: 1px solid var(--c-borde);
    background: var(--c-superficie);
    color: var(--c-texto-2);
}
[data-testid="stButtonGroup"] button[data-testid="stBaseButton-pills"]:hover {
    border-color: var(--c-acento);
    background: var(--c-acento-suave);
    color: var(--c-texto);
}
[data-testid="stButtonGroup"] button[data-testid="stBaseButton-pillsActive"],
[data-testid="stButtonGroup"] button[aria-pressed="true"] {
    /* !important: Streamlit fija un fondo tenue más específico para la pill seleccionada */
    border: 1px solid var(--c-acento) !important;
    background-color: var(--c-acento) !important;
    color: #ffffff !important;
}
[data-testid="stButtonGroup"] button[data-testid="stBaseButton-pillsActive"]:hover,
[data-testid="stButtonGroup"] button[aria-pressed="true"]:hover {
    border-color: var(--c-acento-hover) !important;
    background-color: var(--c-acento-hover) !important;
    color: #ffffff;
}
[data-testid="stButtonGroup"] button p {
    color: inherit;
}

/* Botones */
.stButton > button {
    transition: background-color var(--dur-rapida) var(--curva), border-color var(--dur-rapida) var(--curva),
        color var(--dur-rapida) var(--curva), box-shadow var(--dur-rapida) var(--curva),
        transform var(--dur-rapida) var(--curva);
}
[data-testid="stMain"] .stButton > button {
    border: 1px solid var(--c-borde);
    background: var(--c-superficie);
    color: var(--c-texto);
}
[data-testid="stMain"] .stButton > button:hover {
    border-color: var(--c-acento);
    background: var(--c-acento-suave);
    color: var(--c-acento-hover);
}
[data-testid="stMain"] .stButton > button[data-testid="stBaseButton-primary"] {
    border-color: var(--c-acento);
    background: var(--c-acento);
    color: #ffffff;
}
[data-testid="stMain"] .stButton > button[data-testid="stBaseButton-primary"]:hover {
    border-color: var(--c-acento-hover);
    background: var(--c-acento-hover);
    color: #ffffff;
}
.stButton > button:hover {
    box-shadow: var(--sombra-1);
}
.stButton > button:active {
    transform: scale(0.98);
}

/* Entrada sutil: una sola vez, sin animaciones infinitas */
.tarjeta,
.aviso {
    animation: aparecer var(--dur-media) var(--curva) backwards;
}
[data-testid="stColumn"]:nth-child(2) .tarjeta {
    animation-delay: 40ms;
}
[data-testid="stColumn"]:nth-child(3) .tarjeta {
    animation-delay: 80ms;
}
[data-testid="stColumn"]:nth-child(4) .tarjeta {
    animation-delay: 120ms;
}
[data-testid="stColumn"]:nth-child(n+5) .tarjeta {
    animation-delay: 160ms;
}

@media (prefers-reduced-motion: reduce) {
    *,
    *::before,
    *::after {
        animation-duration: 0.001ms !important;
        animation-delay: 0ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.001ms !important;
        transition-delay: 0ms !important;
    }
    .tarjeta:hover,
    .geo-card:hover,
    .stButton > button:active {
        transform: none;
    }
}
</style>
"""

CONFIG_PLOTLY = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
FUENTE_GRAFICA = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
COLOR_FONDO_GRAFICA = "#f6f9fb"
COLOR_TEXTO_GRAFICA = "#0f2537"
COLOR_EJE = "#3d5568"
COLOR_REJILLA = "rgba(12, 45, 72, 0.08)"
DIAS_CAMBIO = 7


def numero(valor: float, decimales: int = 2) -> str:
    """Formatea un número con coma decimal para los textos de la interfaz."""
    return f"{valor:.{decimales}f}".replace(".", ",")


def linea_detalle(texto: str, clase: str = "") -> str:
    """Devuelve una línea de detalle (bloque) para usar dentro de una tarjeta."""
    return f'<span class="linea {clase}">{texto}</span>'


def tarjeta_metrica(valor: str, etiqueta: str, color: str | None = None, detalle: str | None = None) -> str:
    """Devuelve el HTML de una tarjeta de métrica con acento de color opcional y detalle opcional."""
    estilo = f' style="--acento: {color}"' if color else ""
    html_detalle = f'<div class="tarjeta-detalle">{detalle}</div>' if detalle else ""
    return (
        f'<div class="tarjeta"{estilo}>'
        f'<div class="tarjeta-etiqueta">{etiqueta}</div>'
        f'<div class="tarjeta-valor">{valor}</div>'
        f"{html_detalle}"
        "</div>"
    )


def aviso_destacado(titulo_html: str, cuerpo_html: str, color: str, resalto: bool = False) -> str:
    """Devuelve el HTML de un aviso destacado con borde de acento o resalto ámbar; el cuerpo puede ir vacío."""
    html_cuerpo = f'<div class="aviso-cuerpo">{cuerpo_html}</div>' if cuerpo_html else ""
    clase = "aviso aviso-resalto" if resalto else "aviso"
    return (
        f'<div class="{clase}" style="--acento: {color}">'
        f'<div class="aviso-titulo">{titulo_html}</div>'
        f"{html_cuerpo}"
        "</div>"
    )


def titulo_seccion(texto: str, resalto: bool = False) -> str:
    """Devuelve un título pequeño y uniforme para agrupar controles y bloques."""
    clase = "seccion-titulo seccion-titulo-resalto" if resalto else "seccion-titulo"
    return f'<p class="{clase}">{texto}</p>'


def chip_estado(etiqueta: str, valor: str) -> str:
    """Devuelve un chip de estado con etiqueta tenue y valor destacado."""
    return (
        '<span class="chip">'
        f'<span class="chip-etiqueta">{etiqueta}</span>'
        f'<span class="chip-valor">{valor}</span>'
        "</span>"
    )


def cabecera_dashboard(chips: list[str]) -> str:
    """Devuelve la cabecera compacta: título, subtítulo y fila de chips de estado."""
    html_chips = "".join(chips)
    return (
        '<div class="cabecera">'
        "<h1>Sistema de Predicción de Niveles del Río Orinoco</h1>"
        "<p>Visualización histórica y pronóstico por día de 1 a 14 días</p>"
        f'<div class="chips">{html_chips}</div>'
        "</div>"
    )


def calcular_resumen_estacion(niveles: pd.DataFrame, observados: pd.DataFrame, estacion: str) -> dict[str, Any] | None:
    """Último nivel observado de una estación y su cambio frente a 7 días antes (None si no hay dato)."""
    serie = niveles[estacion].where(observados[estacion]).dropna()
    if serie.empty:
        return None
    fecha = serie.index[-1]
    nivel = float(serie.iloc[-1])
    anteriores = serie.loc[:fecha - pd.Timedelta(days=DIAS_CAMBIO)]
    cambio = None
    if not anteriores.empty:
        dias_hueco = (fecha - anteriores.index[-1]).days
        if dias_hueco <= DIAS_CAMBIO + 3:
            cambio = nivel - float(anteriores.iloc[-1])
    return {"nivel": nivel, "fecha": fecha, "cambio": cambio}


def detalle_cambio(cambio: float | None) -> str:
    """Línea del cambio en 7 días: sube en ámbar (▲), baja en azul (▼)."""
    if cambio is None:
        return linea_detalle("Cambio en 7 días: sin dato")
    if abs(cambio) < 0.005:
        return linea_detalle("Sin cambio en 7 días", "delta-neutro")
    if cambio > 0:
        return linea_detalle(f"▲ {numero(cambio)} m en 7 días", "delta-sube")
    return linea_detalle(f"▼ {numero(abs(cambio))} m en 7 días", "delta-baja")


def detalle_umbral(nivel: float, umbral: float) -> str:
    """Línea de distancia al umbral de alerta; en rojo si faltan menos de 1 m o ya se superó."""
    distancia = umbral - nivel
    if distancia < 0:
        return linea_detalle(f"{numero(-distancia)} m por encima del umbral de alerta", "umbral-alerta")
    if distancia < 1.0:
        return linea_detalle(f"a {numero(distancia)} m del umbral de alerta", "umbral-alerta")
    return linea_detalle(f"a {numero(distancia)} m del umbral de alerta", "umbral-ok")


def html_kpi_estacion(estacion: str, resumen: dict[str, Any] | None, fecha_referencia: pd.Timestamp) -> str:
    """Tarjeta 'Ahora en el río' de una estación: nivel actual, cambio en 7 días y distancia al umbral."""
    nombre = NOMBRES_ESTACIONES.get(estacion, estacion)
    color = COLORES_ESTACIONES.get(estacion)
    if resumen is None:
        return tarjeta_metrica("—", nombre, color, linea_detalle("Sin datos observados"))
    detalle = detalle_cambio(resumen["cambio"])
    if estacion in UMBRALES_ALERTA:
        detalle += detalle_umbral(resumen["nivel"], UMBRALES_ALERTA[estacion])
    if resumen["fecha"] != fecha_referencia:
        detalle += linea_detalle("Último dato: " + resumen["fecha"].strftime("%d/%m/%Y"))
    return tarjeta_metrica(f"{numero(resumen['nivel'])} m", nombre, color, detalle)


def item_particion(clase: str, nombre: str, inicio: pd.Timestamp, fin: pd.Timestamp) -> str:
    """Elemento de la leyenda de la partición: punto de color, nombre y fechas."""
    fechas = inicio.strftime("%d/%m/%Y") + " – " + fin.strftime("%d/%m/%Y")
    return (
        '<div class="particion-item">'
        f'<span class="particion-punto {clase}"></span>'
        f'<span><span class="particion-nombre">{nombre}</span><span class="particion-fechas">{fechas}</span></span>'
        "</div>"
    )


def barra_particion(
    inicio_train: pd.Timestamp,
    fin_train: pd.Timestamp,
    inicio_val: pd.Timestamp,
    inicio_prueba: pd.Timestamp,
    fin_prueba: pd.Timestamp,
) -> str:
    """Barra horizontal con la partición del dataset proporcional a los días, con las fechas debajo."""
    dias_train = max((fin_train - inicio_train).days + 1, 1)
    dias_val = max((inicio_prueba - inicio_val).days, 1)
    dias_prueba = max((fin_prueba - inicio_prueba).days + 1, 1)
    fin_val = inicio_prueba - pd.Timedelta(days=1)
    return (
        '<div class="particion-barra">'
        f'<span class="particion-tramo particion-train" style="flex: {dias_train}"></span>'
        f'<span class="particion-tramo particion-validacion" style="flex: {dias_val}"></span>'
        f'<span class="particion-tramo particion-prueba" style="flex: {dias_prueba}"></span>'
        "</div>"
        '<div class="particion-leyenda">'
        + item_particion("particion-train", "Entrenamiento", inicio_train, fin_train)
        + item_particion("particion-validacion", "Validación", inicio_val, fin_val)
        + item_particion("particion-prueba", "Prueba", inicio_prueba, fin_prueba)
        + "</div>"
    )


def hoverlabel_base() -> dict[str, Any]:
    """Estilo común de las etiquetas flotantes de Plotly: fondo bruma clara con borde fino."""
    return dict(
        namelength=-1,
        bgcolor=COLOR_FONDO_GRAFICA,
        bordercolor="rgba(12, 45, 72, 0.18)",
        font=dict(family=FUENTE_GRAFICA, size=12, color=COLOR_TEXTO_GRAFICA),
    )


def estilo_grafica(fig: go.Figure, titulo: str, eje_y: str = "Nivel (m)", altura: int = 520) -> None:
    """Aplica el estilo común a las gráficas: fuente Inter, ejes y rejilla tenues, superficie bruma y márgenes ajustados."""
    fig.update_layout(
        template="plotly_white",
        height=altura,
        hovermode="x unified",
        hoverlabel=hoverlabel_base(),
        font=dict(family=FUENTE_GRAFICA, size=12, color=COLOR_TEXTO_GRAFICA),
        title=dict(text=titulo, x=0.01, y=0.98, yanchor="top", font=dict(size=15, color=COLOR_TEXTO_GRAFICA)),
        paper_bgcolor=COLOR_FONDO_GRAFICA,
        plot_bgcolor=COLOR_FONDO_GRAFICA,
        yaxis=dict(
            title=dict(text=eje_y, font=dict(size=12, color=COLOR_EJE)),
            gridcolor=COLOR_REJILLA,
            zeroline=False,
            showline=False,
            tickfont=dict(size=11, color=COLOR_EJE),
        ),
        xaxis=dict(
            gridcolor=COLOR_REJILLA,
            zeroline=False,
            linecolor=COLOR_REJILLA,
            tickfont=dict(size=11, color=COLOR_EJE),
        ),
        legend=dict(
            orientation="h",
            x=0.01,
            y=1.0,
            yanchor="bottom",
            font=dict(size=12, color=COLOR_EJE),
        ),
        margin=dict(l=12, r=12, t=104, b=12),  # espacio para el título y una leyenda de hasta dos filas
    )


def etiquetar(fig: go.Figure, x, texto: str, color: str, fila: int = 0, anclaje: str = "right") -> None:
    """Etiqueta dentro de la gráfica con fondo bruma clara; cada fila usa una altura distinta para que no se superpongan."""
    fig.add_annotation(
        x=x, xref="x", y=0.98 - 0.075 * fila, yref="paper", text=texto, showarrow=False,
        xanchor=anclaje, yanchor="top", font=dict(size=11, color=color),
        bgcolor="rgba(246, 249, 251, 0.90)", borderpad=2,
    )


@st.cache_data
def obtener_datos_hidrologicos(inicio: str):
    return cargar_datos(inicio=inicio)


@st.cache_data
def obtener_lluvia(marca_archivo: float):
    return pd.read_csv(RUTA_LLUVIA, index_col="Fecha", parse_dates=True)[SUBCUENCAS_LLUVIA]


COLORES_SUBCUENCAS = {"Meta": "#0284c7", "Guaviare": "#16a34a", "Apure": "#d97706", "Ventuari": "#7c3aed", "Caroni": "#db2777"}


@st.cache_data
def obtener_metricas(rango: str, marca_archivo: float):
    return cargar_metricas_rango(rango)


@st.cache_data
def obtener_predicciones(rango: str, marca_archivo: float):
    return cargar_predicciones_rango(rango)


def ruta_registro(rango: str):
    return CARPETA_BASE_SALIDA / ("entrenamiento_" + rango + ".log")


def lanzar_entrenamiento(rango: str) -> subprocess.Popen:
    """Lanza main.py --rango en segundo plano; su salida queda en outputs/entrenamiento_<rango>.log."""
    CARPETA_BASE_SALIDA.mkdir(parents=True, exist_ok=True)
    registro = open(ruta_registro(rango), "w", encoding="utf-8")
    return subprocess.Popen([sys.executable, "main.py", "--rango", rango], cwd=CARPETA_PROYECTO, stdout=registro,
                            stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"})


def construir_grafica_historica(
    niveles: pd.DataFrame,
    observados: pd.DataFrame,
    estacion_sel: str,
    inicio_validacion: pd.Timestamp,
    inicio_prueba: pd.Timestamp,
    fin_prueba: pd.Timestamp,
) -> go.Figure:
    """Construye la gráfica de series históricas con la partición 70/15/15."""
    fig = go.Figure()

    if estacion_sel == "Todas las estaciones":
        for est in ESTACIONES:
            col = COLORES_ESTACIONES.get(est, "#0284c7")
            nombre = NOMBRES_ESTACIONES.get(est, est)
            s_obs = niveles[est].where(observados[est])
            fig.add_trace(go.Scatter(
                x=s_obs.index,
                y=s_obs.to_numpy(),
                name=nombre,
                mode="lines",
                line=dict(color=col, width=1.8),
                hovertemplate="%{y:.2f} m<extra></extra>",
                hoverlabel=dict(namelength=-1),
            ))
        titulo = "Serie Histórica del Nivel del Río Orinoco — Red de Monitoreo Completa"
    else:
        col = COLORES_ESTACIONES.get(estacion_sel, "#0284c7")
        nombre = NOMBRES_ESTACIONES.get(estacion_sel, estacion_sel)

        mascara_train = (niveles.index < inicio_validacion) & observados[estacion_sel]
        s_train = niveles.loc[mascara_train, estacion_sel]
        if not s_train.empty:
            fig.add_trace(go.Scatter(
                x=s_train.index,
                y=s_train.to_numpy(),
                name=f"Entrenamiento: {nombre}",
                mode="lines",
                line=dict(color=col, width=2.0),
                hovertemplate="%{y:.2f} m<extra></extra>",
                hoverlabel=dict(namelength=-1),
            ))

        mascara_validacion = (
            (niveles.index >= inicio_validacion)
            & (niveles.index < inicio_prueba)
            & observados[estacion_sel]
        )
        s_validacion = niveles.loc[mascara_validacion, estacion_sel]
        if not s_validacion.empty:
            fig.add_trace(go.Scatter(
                x=s_validacion.index,
                y=s_validacion.to_numpy(),
                name=f"Validación: {nombre} (2017-2019)",
                mode="lines",
                line=dict(color="#a16207", width=1.8, dash="dot"),
                hovertemplate="%{y:.2f} m<extra></extra>",
                hoverlabel=dict(namelength=-1),
            ))

        mascara_prueba = (niveles.index >= inicio_prueba) & observados[estacion_sel]
        s_prueba = niveles.loc[mascara_prueba, estacion_sel]
        if not s_prueba.empty:
            fig.add_trace(go.Scatter(
                x=s_prueba.index,
                y=s_prueba.to_numpy(),
                name=f"Prueba: {nombre} (2020-2025)",
                mode="lines",
                line=dict(color="#64748b", width=1.8, dash="dot"),
                hovertemplate="%{y:.2f} m<extra></extra>",
                hoverlabel=dict(namelength=-1),
            ))

        if estacion_sel in UMBRALES_ALERTA:
            umbral = UMBRALES_ALERTA[estacion_sel]
            fig.add_hline(
                y=umbral,
                line=dict(color="#dc2626", dash="dash", width=1.8),
                annotation_text=f"Cota de alerta: {umbral:.1f} m",
                annotation_position="bottom left",
                annotation_font=dict(color="#dc2626", size=11),
            )
        titulo = f"Serie Histórica Observada y Partición — {nombre}"

    fig.add_vline(x=inicio_validacion, line=dict(color="#f59e0b", width=2, dash="dash"))
    fig.add_vrect(
        x0=inicio_validacion,
        x1=inicio_prueba,
        fillcolor="rgba(250, 204, 21, 0.08)",
        line_width=1,
        line_dash="dot",
        line_color="rgba(250, 204, 21, 0.4)",
    )
    fig.add_vline(x=inicio_prueba, line=dict(color="#dc2626", width=2, dash="dash"))
    fig.add_vrect(
        x0=inicio_prueba,
        x1=fin_prueba,
        fillcolor="rgba(239, 68, 68, 0.08)",
        line_width=1,
        line_dash="dot",
        line_color="rgba(239, 68, 68, 0.4)",
    )
    # Las franjas son estrechas: las etiquetas van en filas distintas y alineadas a su borde derecho
    etiquetar(fig, inicio_prueba, "Validación (2017-2019)", "#a16207", fila=0, anclaje="right")
    etiquetar(fig, fin_prueba, "Prueba (2020-2025)", "#dc2626", fila=1, anclaje="right")

    estilo_grafica(fig, titulo, "Nivel (m)", altura=520)
    selector_rango = dict(
        buttons=[
            dict(count=1, label="1A", step="year", stepmode="backward"),
            dict(count=5, label="5A", step="year", stepmode="backward"),
            dict(count=10, label="10A", step="year", stepmode="backward"),
            dict(step="all", label="Todo"),
        ],
        x=1.0,
        xanchor="right",
        y=1.02,
        yanchor="bottom",
        bgcolor="#dbe5ee",
        activecolor=COLOR_FONDO_GRAFICA,
        borderwidth=0,
        font=dict(family=FUENTE_GRAFICA, size=11, color=COLOR_EJE),
    )
    fig.update_layout(xaxis=dict(rangeslider=dict(visible=True, thickness=0.06), rangeselector=selector_rango))
    return fig


def construir_grafica_evento(
    historia: pd.DataFrame,
    ground_truth: pd.DataFrame,
    predicciones: pd.DataFrame,
    fecha_origen: pd.Timestamp,
    temporada: dict,
    nombre_est: str,
    nombres_modelos: Any = None,
) -> go.Figure:
    """Construye la visualización interactiva del evento puntual con historia, punto de corte y predicción multimodelo."""
    fig = go.Figure()

    # 1. Historia previa observada
    hist_obs = historia[historia["Observado"]].sort_values("Fecha")
    if not hist_obs.empty:
        fig.add_trace(go.Scatter(
            x=hist_obs["Fecha"],
            y=hist_obs["Nivel"],
            name="Historia observada",
            mode="lines+markers",
            line=dict(color="#64748b", width=2),
            marker=dict(size=4),
            hovertemplate="%{y:.2f} m<extra></extra>",
            hoverlabel=dict(namelength=-1),
        ))

    # 2. Ground Truth futuro observado
    gt_obs = ground_truth[ground_truth["Observado"]].sort_values("Fecha")
    if not gt_obs.empty:
        fig.add_trace(go.Scatter(
            x=gt_obs["Fecha"],
            y=gt_obs["Real"],
            name="MEDICIONES REALES (Ground Truth)",
            mode="lines+markers",
            line=dict(color=COLOR_TEXTO_GRAFICA, width=4.5, dash="dashdot"),
            marker=dict(size=9, symbol="diamond", color=COLOR_TEXTO_GRAFICA, line=dict(color=COLOR_FONDO_GRAFICA, width=2)),
            hovertemplate="<b>MEDICIÓN REAL</b><br>%{y:.2f} m<extra></extra>",
            hoverlabel=dict(namelength=-1),
        ))

    # 3. Predicciones de los modelos
    if nombres_modelos is None:
        modelos_lista = sorted(predicciones["Modelo"].unique()) if "Modelo" in predicciones.columns else ["Modelo"]
    elif isinstance(nombres_modelos, str):
        modelos_lista = [nombres_modelos]
    else:
        modelos_lista = list(nombres_modelos)

    es_multimodelo = len(modelos_lista) > 1

    for mod in modelos_lista:
        if "Modelo" in predicciones.columns:
            sub_pred = predicciones[predicciones["Modelo"] == mod].sort_values("Horizonte")
        else:
            sub_pred = predicciones.sort_values("Horizonte")

        if sub_pred.empty:
            continue

        color_mod = COLORES_MODELOS.get(mod, "#0284c7")

        if not es_multimodelo:
            p1_6 = sub_pred[sub_pred["Horizonte"] <= 7]
            p7_14 = sub_pred[sub_pred["Horizonte"] >= 8]

            if not p1_6.empty:
                fig.add_trace(go.Scatter(
                    x=p1_6["Fecha"],
                    y=p1_6["Prediccion"],
                    name=f"Pronóstico {mod} (días 1 a 7)",
                    mode="lines+markers",
                    line=dict(color=color_mod, width=2, dash="solid"),
                    marker=dict(size=6),
                    hovertemplate="%{y:.2f} m<extra></extra>",
                    hoverlabel=dict(namelength=-1),
                ))

            if not p7_14.empty:
                x_destacada = pd.concat([p1_6.tail(1), p7_14]) if not p1_6.empty else p7_14
                fig.add_trace(go.Scatter(
                    x=x_destacada["Fecha"],
                    y=x_destacada["Prediccion"],
                    name=f"Pronóstico {mod} (días 8 a 14)",
                    mode="lines+markers",
                    line=dict(color=color_mod, width=3.5, dash="solid"),
                    marker=dict(size=8, symbol="diamond"),
                    hovertemplate="%{y:.2f} m<extra></extra>",
                    hoverlabel=dict(namelength=-1),
                ))
        else:
            fig.add_trace(go.Scatter(
                x=sub_pred["Fecha"],
                y=sub_pred["Prediccion"],
                name=f"{mod}",
                mode="lines+markers",
                line=dict(color=color_mod, width=2.5),
                marker=dict(size=6),
                hovertemplate="%{y:.2f} m<extra></extra>",
                hoverlabel=dict(namelength=-1),
            ))

    # 4. Línea de origen t0
    t0_dt = pd.Timestamp(fecha_origen)
    fig.add_vline(x=t0_dt, line=dict(color="#a16207", width=2, dash="dash"))
    etiquetar(fig, t0_dt, "Inicio del pronóstico (t₀)", "#a16207", fila=0, anclaje="right")

    # 5. Sombreado para región prioritaria h=7..14
    t7 = t0_dt + pd.Timedelta(days=7)  # el tramo largo empieza tras el día 7
    t14 = t0_dt + pd.Timedelta(days=14)
    fig.add_vrect(
        x0=t7,
        x1=t14,
        fillcolor="rgba(56, 189, 248, 0.08)",
        line_width=1,
        line_dash="dot",
        line_color="rgba(56, 189, 248, 0.3)",
    )
    etiquetar(fig, t14, "Días 8 a 14 (largo plazo)", "#0e7490", fila=1, anclaje="right")

    if nombre_est in UMBRALES_ALERTA:
        umbral = UMBRALES_ALERTA[nombre_est]
        fig.add_hline(
            y=umbral,
            line=dict(color="#dc2626", dash="dash", width=1.5),
            annotation_text=f"Alerta: {umbral:.1f} m",
            annotation_position="bottom right",
            annotation_font=dict(color="#dc2626", size=11),
        )

    if not es_multimodelo:
        titulo = f"Simulación Histórica: {modelos_lista[0]} en {NOMBRES_ESTACIONES.get(nombre_est, nombre_est)} (t₀ = {t0_dt.strftime('%d/%m/%Y')})"
    else:
        titulo = f"Comparativa Multimodelo ({len(modelos_lista)} modelos) en {NOMBRES_ESTACIONES.get(nombre_est, nombre_est)} (t₀ = {t0_dt.strftime('%d/%m/%Y')})"

    estilo_grafica(fig, titulo, "Nivel (m)", altura=500)
    return fig


def construir_mapa_cuenca() -> go.Figure:
    """Construye el mapa de la cuenca con el cauce y las estaciones de monitoreo."""
    lats = [info["lat"] for info in ESTACIONES_GEO.values()]
    lons = [info["lon"] for info in ESTACIONES_GEO.values()]
    textos = [f"<b>{info['nombre']}</b><br>{info['tipo']}<br>{info['descripcion']}" for info in ESTACIONES_GEO.values()]

    fig = go.Figure()

    fig.add_trace(go.Scattergeo(
        lon=lons,
        lat=lats,
        mode="lines",
        line=dict(width=3.5, color="#0284c7"),
        name="Cauce Principal del Río Orinoco",
        hoverinfo="none",
    ))

    colores_marcadores = ["#7c3aed", "#0284c7", "#f59e0b", "#16a34a"]
    simbolos = ["circle", "circle", "diamond", "diamond"]
    tamanos = [14, 14, 18, 18]

    fig.add_trace(go.Scattergeo(
        lon=lons,
        lat=lats,
        mode="markers+text",
        text=[info["nombre"] for info in ESTACIONES_GEO.values()],
        textposition="top right",
        textfont=dict(family=FUENTE_GRAFICA, size=12, color=COLOR_TEXTO_GRAFICA),
        hovertext=textos,
        hoverinfo="text",
        marker=dict(
            size=tamanos,
            color=colores_marcadores,
            symbol=simbolos,
            line=dict(width=2, color=COLOR_FONDO_GRAFICA),
        ),
        name="Estaciones de Monitoreo",
    ))

    fig.update_layout(
        template="plotly_white",
        height=540,
        margin=dict(l=0, r=0, t=28, b=0),
        font=dict(family=FUENTE_GRAFICA, size=12, color=COLOR_TEXTO_GRAFICA),
        hoverlabel=hoverlabel_base(),
        paper_bgcolor=COLOR_FONDO_GRAFICA,
        geo=dict(
            scope="south america",
            center=dict(lat=7.0, lon=-65.0),
            projection_scale=6.5,
            showland=True,
            landcolor="#dbe5ee",
            showocean=True,
            oceancolor="#cfe8ef",
            showrivers=True,
            rivercolor="#0e7490",
            showlakes=True,
            lakecolor="#cfe8ef",
            showcountries=True,
            countrycolor="#5f7689",
            countrywidth=1,
            subunitcolor=COLOR_EJE,
        ),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font=dict(size=12, color=COLOR_EJE)),
    )
    return fig


st.set_page_config(page_title="Nivel del Orinoco - Pronósticos", layout="wide")
st.markdown(ESTILO_CSS, unsafe_allow_html=True)

opciones_estacion = ["Todas las estaciones"] + ESTACIONES

with st.sidebar:
    with st.container(border=True):
        st.markdown(titulo_seccion("Rango de entrenamiento"), unsafe_allow_html=True)
        rango_sel = st.radio(
            "Datos con los que se entrenan los modelos",
            list(RANGOS_ENTRENAMIENTO),
            format_func=lambda r: r.capitalize() + ": " + RANGOS_ENTRENAMIENTO[r]["descripcion"],
            help="El rango completo dio menor error en la prueba (2020-2025) que usar solo 2009-2025.",
        )

        archivo_predicciones = CARPETA_BASE_SALIDA / rango_sel / "predictions.csv"
        if archivo_predicciones.exists():
            st.caption("Entrenado: " + datetime.fromtimestamp(archivo_predicciones.stat().st_mtime).strftime("%d/%m/%Y %H:%M"))
        else:
            st.caption("Este rango todavía no se ha entrenado.")

        proceso = st.session_state.get("proceso_entrenamiento")
        en_curso = proceso is not None and proceso.poll() is None
        if st.button("Entrenar con este rango", width="stretch", disabled=en_curso,
                     help="Ejecuta main.py con todos los modelos; tarda entre 20 minutos y más de una hora."):
            st.session_state["proceso_entrenamiento"] = lanzar_entrenamiento(rango_sel)
            st.session_state["rango_entrenando"] = rango_sel
            st.rerun()
        if proceso is not None:
            rango_entrenando = st.session_state.get("rango_entrenando", rango_sel)
            if en_curso:
                st.info("Entrenando el rango **" + rango_entrenando + "**… pulsa Refrescar para ver el avance.")
            elif proceso.returncode == 0:
                st.success("Entrenamiento del rango " + rango_entrenando + " terminado.")
            else:
                st.error("El entrenamiento del rango " + rango_entrenando + " falló (código " + str(proceso.returncode) + ").")
            registro = ruta_registro(rango_entrenando)
            if registro.exists():
                with st.expander("Registro del entrenamiento"):
                    st.code("\n".join(registro.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]))
            st.button("Refrescar", width="stretch", key="refrescar_entrenamiento")

niveles_datos, observados_datos = obtener_datos_hidrologicos(RANGOS_ENTRENAMIENTO[rango_sel]["inicio"])

# Partición cronológica por años: train hasta FECHA_FIN_TRAIN, validación hasta FECHA_FIN_VAL y prueba el resto.
inicio_train = niveles_datos.index.min()
fin_train = pd.Timestamp(FECHA_FIN_TRAIN)
inicio_validacion_calc = fin_train + pd.Timedelta(days=1)
inicio_prueba_calc = pd.Timestamp(FECHA_FIN_VAL) + pd.Timedelta(days=1)
fin_prueba_calc = niveles_datos.index.max()

with st.sidebar:
    with st.container(border=True):
        st.markdown(titulo_seccion("Visualización histórica"), unsafe_allow_html=True)
        seleccion_estacion = st.selectbox(
            "Estación hidrológica",
            opciones_estacion,
            format_func=lambda e: "Todas las estaciones" if e == "Todas las estaciones" else NOMBRES_ESTACIONES.get(e, e),
        )

    with st.container(border=True):
        st.markdown(titulo_seccion("Partición del dataset"), unsafe_allow_html=True)
        st.markdown(
            barra_particion(inicio_train, fin_train, inicio_validacion_calc, inicio_prueba_calc, fin_prueba_calc),
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.markdown(titulo_seccion("Garantía metodológica"), unsafe_allow_html=True)
        st.caption("Cero fuga de información (*No Data Leakage*): climatología y escaladores se ajustan solo con entrenamiento y la prueba se evalúa únicamente sobre días observados.")

    if st.button("Actualizar Datos / Caché", width="stretch"):
        st.cache_data.clear()
        st.rerun()

predicciones_rango = obtener_predicciones(
    rango_sel, archivo_predicciones.stat().st_mtime if archivo_predicciones.exists() else 0.0,
)

# Cabecera compacta con chips de estado y KPIs de la situación actual en cada estación.
resumenes_estaciones = {}
fechas_ultimo_dato = []
for estacion_kpi in ESTACIONES:
    resumen_kpi = calcular_resumen_estacion(niveles_datos, observados_datos, estacion_kpi)
    resumenes_estaciones[estacion_kpi] = resumen_kpi
    if resumen_kpi is not None:
        fechas_ultimo_dato.append(resumen_kpi["fecha"])
fecha_ultimo_dato = max(fechas_ultimo_dato) if fechas_ultimo_dato else None

chips_estado = []
if fecha_ultimo_dato is not None:
    chips_estado.append(chip_estado("Último dato observado", fecha_ultimo_dato.strftime("%d/%m/%Y")))
descripcion_corta = RANGOS_ENTRENAMIENTO[rango_sel]["descripcion"].split(" (")[0]
chips_estado.append(chip_estado("Entrenamiento", rango_sel + " (" + descripcion_corta + ")"))
if not predicciones_rango.empty:
    chips_estado.append(chip_estado("Modelos", str(predicciones_rango["Modelo"].nunique())))
st.markdown(cabecera_dashboard(chips_estado), unsafe_allow_html=True)

st.markdown(titulo_seccion("Ahora en el río", resalto=True), unsafe_allow_html=True)
columnas_kpi = st.columns(len(ESTACIONES))
for columna_kpi, estacion_kpi in zip(columnas_kpi, ESTACIONES):
    columna_kpi.markdown(
        html_kpi_estacion(estacion_kpi, resumenes_estaciones[estacion_kpi], fecha_ultimo_dato),
        unsafe_allow_html=True,
    )

pestana_historia, pestana_mapa, pestana_ranking, pestana_backtest = st.tabs([
    "Serie Histórica y Partición",
    "Mapa del Río y Estaciones",
    "Ranking de modelos",
    "Pronóstico por día",
])

with pestana_historia:
    st.subheader("Registro Hidrológico Observado y Delimitación de Partición")
    st.markdown(
        "Esta vista presenta los niveles observados en la cuenca del Río Orinoco. "
        "La partición temporal delimita los datos que los modelos conocen durante el entrenamiento y "
        "reserva 2017-2019 para validación y 2020-2025 como conjunto de prueba."
    )

    fig_hist = construir_grafica_historica(
        niveles=niveles_datos,
        observados=observados_datos,
        estacion_sel=seleccion_estacion,
        inicio_validacion=inicio_validacion_calc,
        inicio_prueba=inicio_prueba_calc,
        fin_prueba=fin_prueba_calc,
    )
    st.plotly_chart(fig_hist, width="stretch", config=CONFIG_PLOTLY)

    st.markdown("#### Resumen Estadístico del Período de Entrenamiento")
    if seleccion_estacion == "Todas las estaciones":
        cols = st.columns(len(ESTACIONES))
        for idx, est in enumerate(ESTACIONES):
            s_train = niveles_datos.loc[niveles_datos.index < inicio_validacion_calc, est]
            s_train_obs = s_train[observados_datos.loc[niveles_datos.index < inicio_validacion_calc, est]]
            pct_obs = (len(s_train_obs) / len(s_train) * 100) if len(s_train) > 0 else 0
            detalle_est = (
                linea_detalle(f"Media de entrenamiento (máx. {numero(s_train_obs.max())} m)")
                + linea_detalle(f"Cobertura observada: {numero(pct_obs, 1)} %")
            )
            with cols[idx]:
                st.markdown(
                    tarjeta_metrica(
                        f"{numero(s_train_obs.mean())} m",
                        NOMBRES_ESTACIONES.get(est, est),
                        COLORES_ESTACIONES.get(est),
                        detalle_est,
                    ),
                    unsafe_allow_html=True,
                )
    else:
        s_train = niveles_datos.loc[niveles_datos.index < inicio_validacion_calc, seleccion_estacion]
        s_train_obs = s_train[observados_datos.loc[niveles_datos.index < inicio_validacion_calc, seleccion_estacion]]
        pct_obs = (len(s_train_obs) / len(s_train) * 100) if len(s_train) > 0 else 0
        c1, c2, c3, c4 = st.columns(4)
        color_est = COLORES_ESTACIONES.get(seleccion_estacion)
        c1.markdown(tarjeta_metrica(f"{numero(s_train_obs.mean())} m", "Nivel Medio (Train)", color_est), unsafe_allow_html=True)
        c2.markdown(tarjeta_metrica(f"{numero(s_train_obs.max())} m", "Nivel Máximo (Train)", color_est), unsafe_allow_html=True)
        c3.markdown(tarjeta_metrica(f"{numero(s_train_obs.min())} m", "Nivel Mínimo (Train)", color_est), unsafe_allow_html=True)
        c4.markdown(tarjeta_metrica(f"{numero(pct_obs, 1)} %", "Días Observados Reales", color_est), unsafe_allow_html=True)

    st.caption(
        "Los pronósticos de cada modelo están en la pestaña **Pronóstico por día**. "
        "La prueba (2020-2025) no se usa para entrenar ni para elegir modelos."
    )

    st.markdown("#### Lluvia en las subcuencas del Orinoco (CHIRPS)")
    st.markdown(
        "Lluvia diaria promediada sobre cada subcuenca. Es una de las entradas de los modelos: la que cae en la cuenca "
        "hoy llega al río días o semanas después. Las cajas de cada subcuenca son rectángulos aproximados."
    )
    if RUTA_LLUVIA.exists():
        lluvia_datos = obtener_lluvia(RUTA_LLUVIA.stat().st_mtime).loc[niveles_datos.index.min():niveles_datos.index.max()]
        tipo_lluvia = st.radio("Mostrar", ["Acumulada de 30 días", "Diaria"], horizontal=True, key="rd_tipo_lluvia")
        if tipo_lluvia == "Diaria":
            lluvia_grafica, eje_lluvia = lluvia_datos, "mm por día"
        else:
            lluvia_grafica, eje_lluvia = lluvia_datos.rolling(30).sum(), "mm en 30 días"
        fig_lluvia = go.Figure()
        for subcuenca in SUBCUENCAS_LLUVIA:
            fig_lluvia.add_trace(go.Scatter(
                x=lluvia_grafica.index, y=lluvia_grafica[subcuenca].to_numpy(), name=subcuenca, mode="lines",
                line=dict(color=COLORES_SUBCUENCAS[subcuenca], width=1.4),
                hovertemplate="%{y:.1f} mm<extra>" + subcuenca + "</extra>",
            ))
        fig_lluvia.add_vrect(x0=inicio_validacion_calc, x1=inicio_prueba_calc, fillcolor="rgba(250, 204, 21, 0.08)", line_width=0)
        fig_lluvia.add_vrect(x0=inicio_prueba_calc, x1=fin_prueba_calc, fillcolor="rgba(239, 68, 68, 0.08)", line_width=0)
        etiquetar(fig_lluvia, inicio_prueba_calc, "Validación (2017-2019)", "#a16207", fila=0, anclaje="right")
        etiquetar(fig_lluvia, fin_prueba_calc, "Prueba (2020-2025)", "#dc2626", fila=1, anclaje="right")
        estilo_grafica(fig_lluvia, "Lluvia por subcuenca — " + tipo_lluvia.lower(), "Lluvia (" + eje_lluvia + ")", altura=420)
        st.plotly_chart(fig_lluvia, width="stretch", config=CONFIG_PLOTLY)
    else:
        st.info("Todavía no se ha descargado la lluvia. Ejecuta `python descargar_lluvia_gee.py --proyecto ID_DEL_PROYECTO`.")

with pestana_mapa:
    st.subheader("Geolocalización de las Estaciones en la Cuenca del Río Orinoco")
    fig_mapa = construir_mapa_cuenca()
    st.plotly_chart(fig_mapa, width="stretch", config=CONFIG_PLOTLY)

    st.markdown("### Detalle de las Estaciones Hidrométricas")
    c1, c2 = st.columns(2)
    estaciones_lista = list(ESTACIONES_GEO.items())

    for idx, (clave, info) in enumerate(estaciones_lista):
        columna = c1 if idx % 2 == 0 else c2
        with columna:
            columna.markdown(f"""
            <div class="geo-card">
                <span class="badge">{info['tipo']}</span>
                <h4>{info['nombre']}</h4>
                <p><b>Coordenadas:</b> Lat: {info['lat']:.4f}° N, Lon: {info['lon']:.4f}° W</p>
                <p>{info['descripcion']}</p>
            </div>
            """, unsafe_allow_html=True)

with pestana_backtest:
    st.markdown(f"### Pronóstico por día (1 a {HORIZONTE_MAXIMO} días)")
    st.markdown(
        "Elige una fecha de emisión $t_0$ y cuántos días quieres ver: cada modelo muestra su trayectoria junto al "
        "nivel observado. Con el último dato disponible se ve el **pronóstico operativo**, que aún no tiene nivel real. "
        f"Rango de entrenamiento: **{rango_sel}** ({RANGOS_ENTRENAMIENTO[rango_sel]['descripcion']})."
    )

    simulacion = None
    if predicciones_rango.empty:
        st.warning("El rango seleccionado todavía no tiene resultados. Pulsa **Entrenar con este rango** en la barra lateral "
                   "o ejecuta `python main.py --rango " + rango_sel + "`.")
    else:
        modelos_disponibles = sorted(predicciones_rango["Modelo"].unique(), key=list(COLORES_MODELOS).index)
        modelos_default_inicio = [m for m in ["Ensamble", "RandomForest", "LightGBM", "XGBoost", "Ridge", "Persistencia"]
                                  if m in modelos_disponibles]

        grupos_modelos = {
            "Líneas Base & Lineal": ["Persistencia", "Climatologia", "AnomaliaAmortiguada", "Ridge"],
            "Ensambles de Árboles": ["RandomForest", "XGBoost", "LightGBM"],
            "Estadísticos & Aditivos": ["SARIMAX", "Prophet"],
            "Deep Learning & FM": ["TimesFM", "LSTM", "CNN1D", "Transformer", "Ensamble"],
        }
        # Un grupo de pills por cada grupo de modelos; su selección vive en st.session_state[clave del grupo].
        claves_grupos = {nombre: f"pl_mod_{idx}" for idx, nombre in enumerate(grupos_modelos)}
        opciones_grupos = {
            nombre: [m for m in mods if m in modelos_disponibles] for nombre, mods in grupos_modelos.items()
        }

        def _asignar_seleccion(seleccion: list) -> None:
            """Asigna a cada grupo de pills los modelos de `seleccion` que le corresponden."""
            for nombre, opciones in opciones_grupos.items():
                st.session_state[claves_grupos[nombre]] = [m for m in opciones if m in seleccion]

        def _marcar_todos():
            _asignar_seleccion(modelos_disponibles)

        def _marcar_defecto():
            _asignar_seleccion(modelos_default_inicio)

        def _desmarcar_todos():
            _asignar_seleccion([])

        for nombre, opciones in opciones_grupos.items():
            clave = claves_grupos[nombre]
            if clave not in st.session_state:
                st.session_state[clave] = [m for m in opciones if m in modelos_default_inicio]
            else:
                # Descarta selecciones de modelos que ya no existen en el rango elegido
                st.session_state[clave] = [m for m in st.session_state[clave] if m in opciones]

        c_head, c_acc = st.columns([2.0, 2.0])
        with c_head:
            st.markdown(titulo_seccion("Modelos a comparar"), unsafe_allow_html=True)
        with c_acc:
            b1, b2, b3 = st.columns(3)
            b1.button("Todos", on_click=_marcar_todos, width="stretch", key="btn_btest_all")
            b2.button("Top Modelos", on_click=_marcar_defecto, width="stretch", key="btn_btest_def")
            b3.button("Desmarcar todo", on_click=_desmarcar_todos, width="stretch", key="btn_btest_clr")

        cols_grupos = st.columns(4)
        for idx_g, (grupo_nombre, opciones_grupo) in enumerate(opciones_grupos.items()):
            with cols_grupos[idx_g]:
                if opciones_grupo:
                    st.pills(
                        grupo_nombre,
                        opciones_grupo,
                        selection_mode="multi",
                        key=claves_grupos[grupo_nombre],
                    )

        seleccionados = []
        for nombre in opciones_grupos:
            seleccionados.extend(st.session_state.get(claves_grupos[nombre], []))
        modelos_sel = [m for m in modelos_disponibles if m in seleccionados]
        if not modelos_sel:
            st.warning("No hay ningún modelo seleccionado. Elige uno o más modelos arriba.")

        st.divider()

        emisiones = pd.DatetimeIndex(sorted(predicciones_rango["Emision"].unique()))
        ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1.5, 1.3, 1.3, 1.1])
        with ctrl2:
            opciones_est_btest = ["Todas las estaciones"] + sorted(predicciones_rango["Estacion"].unique())
            estacion_btest = st.selectbox(
                "Estación a evaluar",
                opciones_est_btest,
                index=opciones_est_btest.index("Ciudad_Bolivar") if "Ciudad_Bolivar" in opciones_est_btest else 0,
                format_func=lambda e: "Todas las estaciones" if e == "Todas las estaciones" else NOMBRES_ESTACIONES.get(e, e),
                key="sb_estacion_backtest",
            )
        with ctrl3:
            fecha_origen_sel = st.date_input(
                "Fecha de emisión (t₀)",
                value=emisiones.max().date(),
                min_value=emisiones.min().date(),
                max_value=emisiones.max().date(),
                help="La última fecha es el pronóstico operativo (sin nivel real todavía).",
                key="di_fecha_origen",
            )
        with ctrl4:
            dias_sel = st.slider("Días a mostrar", 1, HORIZONTE_MAXIMO, HORIZONTE_MAXIMO, key="sl_dias")
        with ctrl5:
            lookback_sel = st.select_slider("Historia previa (días)", options=[30, 60, 90], value=60, key="ss_lookback")

        t0_timestamp = pd.Timestamp(fecha_origen_sel)
        if t0_timestamp not in emisiones:
            st.error("No hay pronósticos emitidos el " + t0_timestamp.strftime("%d/%m/%Y") + ".")
        elif modelos_sel:
            estaciones_a_simular = sorted(predicciones_rango["Estacion"].unique()) if estacion_btest == "Todas las estaciones" else [estacion_btest]
            simulacion = armar_evento(predicciones_rango, niveles_datos, observados_datos, t0_timestamp, dias_sel,
                                      estaciones_a_simular, modelos_sel, lookback_sel)
            info_temp = simulacion["temporada"]
            cuerpo_temporada = (
                f"<b>Descripción:</b> {info_temp['descripcion']} · <b>Mes:</b> {info_temp['mes']} · "
                f"<b>Día del año:</b> {info_temp['dia_del_anio']}"
            )
            st.markdown(
                aviso_destacado(
                    f"Emisión: {t0_timestamp.strftime('%d/%m/%Y')} · Temporada: {info_temp['nombre']}",
                    cuerpo_temporada,
                    info_temp["color"],
                ),
                unsafe_allow_html=True,
            )

    if simulacion is not None:
        df_preds = simulacion["predicciones"]
        df_hist = simulacion["historia"]
        df_gt = simulacion["ground_truth"]
        df_mets = simulacion["metricas"]
        modelos_evaluados = simulacion.get("modelos", [simulacion.get("modelo")])

        st.divider()
        mods_titulo = ", ".join(modelos_evaluados) if len(modelos_evaluados) > 1 else modelos_evaluados[0]
        st.markdown(f"### Resultados del Evento: {mods_titulo} desde {t0_timestamp.strftime('%d/%m/%Y')}")

        estaciones_simuladas = df_preds["Estacion"].unique()

        for est_sim in estaciones_simuladas:
            nombre_legible = NOMBRES_ESTACIONES.get(est_sim, est_sim)
            sub_preds = df_preds[df_preds["Estacion"] == est_sim]
            sub_hist = df_hist[df_hist["Estacion"] == est_sim]
            sub_gt = df_gt[df_gt["Estacion"] == est_sim]
            sub_mets = df_mets[df_mets["Estacion"] == est_sim]

            st.markdown(f"#### Estación: {nombre_legible}")

            modelos_en_est = sub_preds["Modelo"].unique()

            if sub_mets["MAE"].isna().all():
                st.info("Pronóstico operativo: todavía no hay nivel observado en estas fechas, así que no se puede calcular "
                        "el error. Elige una fecha de emisión anterior para auditar los modelos.")
            # Caso 1 modelo: tarjetas clásicas de resumen
            elif len(modelos_en_est) == 1:
                sub_met = sub_mets.iloc[0]
                modelo_nombre = str(sub_met["Modelo"])
                color_modelo = COLORES_MODELOS.get(modelo_nombre, "#0284c7")
                st.markdown(
                    aviso_destacado(
                        f"Modelo evaluado: <span class='acento-texto'>{modelo_nombre}</span>", "", color_modelo,
                    ),
                    unsafe_allow_html=True,
                )
                mc1, mc2, mc3, mc4, mc5 = st.columns(5)
                r2_str = numero(sub_met["R2"]) if not pd.isna(sub_met["R2"]) else "N/A"
                mc1.markdown(tarjeta_metrica(f"{numero(sub_met['MAE'], 3)} m", "MAE Global", color_modelo), unsafe_allow_html=True)
                mc2.markdown(tarjeta_metrica(f"{numero(sub_met['RMSE'], 3)} m", "RMSE Global", color_modelo), unsafe_allow_html=True)
                mc3.markdown(tarjeta_metrica(r2_str, "Coeficiente R²", color_modelo), unsafe_allow_html=True)
                mc4.markdown(tarjeta_metrica(f"{numero(sub_met['MAE_corto'], 3)} m", "MAE Corto (h=1..7)", color_modelo), unsafe_allow_html=True)
                mc5.markdown(tarjeta_metrica(f"{numero(sub_met['MAE_largo'], 3)} m", "MAE Largo (h=8..14)", color_modelo), unsafe_allow_html=True)
            else:
                # Caso multimodelo: podio y tabla de ranking comparativo
                mets_ordenadas = sub_mets.sort_values("MAE").reset_index(drop=True)
                mejor_mod = mets_ordenadas.iloc[0]
                color_ganador = COLORES_MODELOS.get(mejor_mod["Modelo"], "#0284c7")

                cuerpo_ganador = (
                    f"<b>MAE Global:</b> {numero(mejor_mod['MAE'], 3)} m · "
                    f"<b>MAE Largo (h=8..14):</b> {numero(mejor_mod['MAE_largo'], 3)} m · "
                    f"<b>RMSE:</b> {numero(mejor_mod['RMSE'], 3)} m"
                )
                st.markdown(
                    aviso_destacado(
                        f"Mejor Desempeño: <span class='acento-texto'>{mejor_mod['Modelo']}</span>",
                        cuerpo_ganador,
                        color_ganador,
                        resalto=True,
                    ),
                    unsafe_allow_html=True,
                )

                tabla_ranking = mets_ordenadas[["Modelo", "MAE", "RMSE", "R2", "MAE_corto", "MAE_largo"]].copy()
                tabla_ranking["Brecha vs Mejor"] = (tabla_ranking["MAE"] - mejor_mod["MAE"]).apply(lambda v: f"+{v*100:.1f} cm" if v > 0.0001 else "Líder ")

                st.dataframe(
                    tabla_ranking.style.format({
                        "MAE": "{:.3f} m",
                        "RMSE": "{:.3f} m",
                        "R2": "{:.2f}",
                        "MAE_corto": "{:.3f} m",
                        "MAE_largo": "{:.3f} m",
                    }, na_rep="N/A"),
                    width="stretch",
                )

            # GRÁFICA MULTIMODELO (TODOS LOS MODELOS EN UNA SOLA GRÁFICA)
            fig_evento = construir_grafica_evento(
                historia=sub_hist,
                ground_truth=sub_gt,
                predicciones=sub_preds,
                fecha_origen=t0_timestamp,
                temporada=info_temp,
                nombre_est=est_sim,
                nombres_modelos=modelos_en_est,
            )
            st.plotly_chart(fig_evento, width="stretch", config=CONFIG_PLOTLY)

            # BOLETÍN AUTOMÁTICO (plantilla con las cifras del modelo; usa el ensamble si está seleccionado)
            modelo_boletin = "Ensamble" if "Ensamble" in modelos_en_est else modelos_en_est[0]
            trayectoria_boletin = sub_preds[sub_preds["Modelo"] == modelo_boletin]
            historia_obs = sub_hist[sub_hist["Observado"]].sort_values("Fecha")
            if not historia_obs.empty:
                st.markdown("##### Boletín automático")
                st.info(redactar_boletin(
                    nombre_legible, modelo_boletin, t0_timestamp, float(historia_obs["Nivel"].iloc[-1]),
                    trayectoria_boletin[["Fecha", "Prediccion"]], UMBRALES_ALERTA.get(est_sim),
                    mae_de_prueba(rango_sel, est_sim, modelo_boletin, int(trayectoria_boletin["Horizonte"].max())),
                ))

            # TABLA COMPARATIVA DIARIA
            st.markdown("##### Comparativa Diaria: Nivel Real vs Modelos Seleccionados")
            fechas_u = sub_preds.drop_duplicates("Horizonte").sort_values("Horizonte")
            df_comp_diaria = pd.DataFrame({
                "Horizonte": fechas_u["Horizonte"].values,
                "Fecha": pd.to_datetime(fechas_u["Fecha"]).dt.strftime("%d/%m/%Y").values,
                "Nivel Real (m)": fechas_u["Real"].values,
            })
            for m_nom in modelos_en_est:
                sub_m = sub_preds[sub_preds["Modelo"] == m_nom].sort_values("Horizonte")
                df_comp_diaria[f"Pred {m_nom} (m)"] = sub_m["Prediccion"].values

            formatos_cols = {"Nivel Real (m)": "{:.3f}"}
            for m_nom in modelos_en_est:
                formatos_cols[f"Pred {m_nom} (m)"] = "{:.3f}"

            st.dataframe(
                df_comp_diaria.style.format(formatos_cols, na_rep="— (No Observado)")
                .apply(lambda row: ["background-color: rgba(56, 189, 248, 0.10)" if row["Horizonte"] >= 8 else "" for _ in row], axis=1),
                width="stretch",
            )


with pestana_ranking:
    st.markdown("### Ranking de modelos")
    st.markdown(
        "Error de cada modelo sobre toda la prueba (2020 a feb 2025), calculado solo con días observados. "
        f"Rango de entrenamiento: **{rango_sel}** ({RANGOS_ENTRENAMIENTO[rango_sel]['descripcion']})."
    )
    archivo_metricas = CARPETA_BASE_SALIDA / rango_sel / "metrics.json"
    metricas_rango = obtener_metricas(rango_sel, archivo_metricas.stat().st_mtime if archivo_metricas.exists() else 0.0)
    if metricas_rango.empty:
        st.warning("El rango seleccionado todavía no tiene resultados. Pulsa **Entrenar con este rango** en la barra lateral.")
    else:
        col_est, col_hor = st.columns(2)
        with col_est:
            estacion_rank = st.selectbox(
                "Estación", sorted(metricas_rango["Estacion"].unique()),
                format_func=lambda e: NOMBRES_ESTACIONES.get(e, e), key="sb_rank_estacion",
            )
        with col_hor:
            opciones_horizonte = ["Promedio de 1 a " + str(HORIZONTE_MAXIMO)] + list(range(1, HORIZONTE_MAXIMO + 1))
            horizonte_rank = st.selectbox(
                "Horizonte del pronóstico", opciones_horizonte, index=HORIZONTE_MAXIMO,
                format_func=lambda h: h if isinstance(h, str) else str(h) + (" día" if h == 1 else " días"),
                key="sb_rank_horizonte",
            )
        horizonte_calculo = None if isinstance(horizonte_rank, str) else horizonte_rank
        ranking = armar_ranking(metricas_rango, estacion_rank, horizonte_calculo)
        mejor = ranking.iloc[0]
        persistencia_fila = ranking[ranking["Modelo"] == "Persistencia"].iloc[0]
        color_mejor = COLORES_MODELOS.get(mejor["Modelo"], "#0284c7")
        cuerpo_mejor = (
            f"MAE {numero(100 * mejor['MAE'], 1)} cm · RMSE {numero(100 * mejor['RMSE'], 1)} cm · "
            f"NSE {numero(mejor['NSE'], 3)} · {numero(mejor['Mejora'], 0)} % menos error que la persistencia "
            f"({numero(100 * persistencia_fila['MAE'], 1)} cm)"
        )
        st.markdown(
            aviso_destacado(
                f"Mejor modelo: <span class='acento-texto'>{mejor['Modelo']}</span>",
                cuerpo_mejor,
                color_mejor,
                resalto=True,
            ),
            unsafe_allow_html=True,
        )

        tabla_ranking = pd.DataFrame({
            "Posición": ranking["Posicion"],
            "Modelo": ranking["Modelo"],
            "MAE (cm)": 100 * ranking["MAE"],
            "RMSE (cm)": 100 * ranking["RMSE"],
            "NSE": ranking["NSE"],
            "Mejora vs persistencia (%)": ranking["Mejora"],
            "Brecha vs el mejor (cm)": ranking["Brecha_cm"],
        })
        st.dataframe(
            tabla_ranking,
            width="stretch",
            hide_index=True,
            column_config={
                "Posición": st.column_config.NumberColumn("Posición", format="%d", width="small"),
                "Modelo": st.column_config.TextColumn("Modelo"),
                "MAE (cm)": st.column_config.NumberColumn("MAE (cm)", format="%.1f"),
                "RMSE (cm)": st.column_config.NumberColumn("RMSE (cm)", format="%.1f"),
                "NSE": st.column_config.NumberColumn("NSE", format="%.3f"),
                "Mejora vs persistencia (%)": st.column_config.ProgressColumn(
                    "Mejora vs persistencia (%)", min_value=0, max_value=100, format="%.0f",
                ),
                "Brecha vs el mejor (cm)": st.column_config.NumberColumn("Brecha vs el mejor (cm)", format="%+.1f"),
            },
        )

        fig_ranking = go.Figure()
        modelos_grafica = list(ranking["Modelo"].head(6))
        if "Persistencia" not in modelos_grafica:
            modelos_grafica.append("Persistencia")
        for modelo in modelos_grafica:
            curva = metricas_rango[(metricas_rango["Estacion"] == estacion_rank) & (metricas_rango["Modelo"] == modelo)].sort_values("Horizonte")
            fig_ranking.add_trace(go.Scatter(
                x=curva["Horizonte"], y=100 * curva["MAE"], name=modelo, mode="lines+markers",
                line=dict(color=COLORES_MODELOS.get(modelo, "#475569"), width=2.5, dash="dot" if modelo == "Persistencia" else "solid"),
                hovertemplate="%{y:.1f} cm<extra>" + modelo + "</extra>",
            ))
        estilo_grafica(fig_ranking, "Error por horizonte: los 6 mejores modelos y la persistencia", "MAE (cm)", altura=420)
        fig_ranking.update_xaxes(title="Días de anticipación", dtick=1)
        st.plotly_chart(fig_ranking, width="stretch", config=CONFIG_PLOTLY)

        st.markdown("#### Comparación de los dos rangos de entrenamiento")
        otro_rango = [r for r in RANGOS_ENTRENAMIENTO if r != rango_sel][0]
        archivo_otro = CARPETA_BASE_SALIDA / otro_rango / "metrics.json"
        metricas_otro = obtener_metricas(otro_rango, archivo_otro.stat().st_mtime if archivo_otro.exists() else 0.0)
        if metricas_otro.empty:
            st.info("El rango " + otro_rango + " todavía no tiene resultados para comparar.")
        else:
            ranking_otro = armar_ranking(metricas_otro, estacion_rank, horizonte_calculo)
            comparacion = ranking.merge(ranking_otro, on="Modelo", suffixes=("_a", "_b"))
            tabla_comparacion = pd.DataFrame({
                "Modelo": comparacion["Modelo"],
                "MAE " + rango_sel + " (cm)": 100 * comparacion["MAE_a"],
                "MAE " + otro_rango + " (cm)": 100 * comparacion["MAE_b"],
                "Diferencia (cm)": 100 * (comparacion["MAE_a"] - comparacion["MAE_b"]),
            })
            st.dataframe(
                tabla_comparacion.style.format({c: "{:.1f}" for c in tabla_comparacion.columns if c != "Modelo"} | {"Diferencia (cm)": "{:+.1f}"}),
                width="stretch", hide_index=True,
            )
            st.caption("Una diferencia negativa significa que el rango " + rango_sel + " tiene menos error que el " + otro_rango + ".")
