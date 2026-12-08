import os
import subprocess
import sys
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.configuracion import (
    CAJAS_SUBCUENCAS, CARPETA_BASE_SALIDA, CARPETA_PROYECTO, ESTACIONES, FECHA_FIN_TRAIN, FECHA_FIN_VAL,
    HORIZONTE_MAXIMO,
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
        "nombre_mapa": "Puerto Ayacucho",
        "lat": 5.6606,
        "lon": -67.6256,
        "tipo": "Entrada (Aguas arriba)",
        "badge": "Entrada · Aguas arriba",
        "es_objetivo": False,
        "viaje_siguiente": "~14 días",
        "detalle_corto": "~14 días a Caicara",
        "posicion_etiqueta": "middle left",
        "descripcion": "Estación cabecera de la cuenca media. Tiempo de viaje a Caicara: ~14 días.",
    },
    "Caicara": {
        "nombre": "Caicara del Orinoco",
        "nombre_mapa": "Caicara",
        "lat": 7.6228,
        "lon": -66.1628,
        "tipo": "Intermedia (Aguas arriba)",
        "badge": "Intermedia · Aguas arriba",
        "es_objetivo": False,
        "viaje_siguiente": "~4 días",
        "detalle_corto": "~4 días a C. Bolívar",
        "posicion_etiqueta": "top left",
        "descripcion": "Punto de confluencia con el río Apure. Tiempo de viaje a Ciudad Bolívar: ~4 días.",
    },
    "Ciudad_Bolivar": {
        "nombre": "Ciudad Bolívar",
        "nombre_mapa": "Ciudad Bolívar",
        "lat": 8.1406,
        "lon": -63.5481,
        "tipo": "Objetivo de Pronóstico",
        "badge": "Objetivo de pronóstico",
        "es_objetivo": True,
        "viaje_siguiente": None,
        "detalle_corto": "Angostura",
        "posicion_etiqueta": "top left",
        "descripcion": "Estación hidrométrica histórica (Angostura). Umbral de alerta por crecida: 16.50 m.",
    },
    "Palua": {
        "nombre": "Palúa (San Félix)",
        "nombre_mapa": "Palúa",
        "lat": 8.3567,
        "lon": -62.6844,
        "tipo": "Objetivo de Pronóstico",
        "badge": "Objetivo de pronóstico",
        "es_objetivo": True,
        "viaje_siguiente": None,
        "detalle_corto": "Confluencia Caroní",
        "posicion_etiqueta": "top right",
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
    --c-profundo-tenue: #b3c9db;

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
    --c-texto-3: #4d6478;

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
    --alto-header: 2.75rem;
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
    height: var(--alto-header) !important;
    min-height: var(--alto-header) !important;
    background: rgba(230, 237, 243, 0.9);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
}
[data-testid="stMain"] {
    overflow-x: hidden;
}
[data-testid="stMainBlockContainer"] {
    max-width: 1560px;
    margin-left: auto;
    margin-right: auto;
    padding: calc(var(--alto-header) + 0.6rem) 2rem 2.75rem 2rem;
}
@media (max-width: 1360px) {
    [data-testid="stMainBlockContainer"] {
        padding: calc(var(--alto-header) + 0.5rem) 1.35rem 2.25rem 1.35rem;
    }
}
[data-testid="stMain"] [data-testid="stVerticalBlock"] {
    gap: 0.8rem;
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
    letter-spacing: -0.015em;
}
[data-testid="stCaptionContainer"] {
    opacity: 1 !important;
}
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {
    color: var(--c-texto-2);
    font-size: 0.82rem;
    line-height: 1.45;
}

/* Barra lateral oscura (25 % río profundo) */
section[data-testid="stSidebar"] {
    background: var(--c-profundo);
    color: var(--c-profundo-texto);
    border-right: 1px solid var(--c-profundo-borde);
}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
    min-height: var(--alto-header);
    height: var(--alto-header);
    padding: 0.35rem 0.9rem 0 0.9rem;
}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding: 0.45rem 0.9rem 1.2rem 0.9rem;
    overflow-x: hidden;
}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] {
    gap: 0.65rem;
}
section[data-testid="stSidebar"] [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"] {
    gap: 0.45rem;
    padding: 0.8rem 0.85rem;
    border-color: var(--c-profundo-borde);
    border-radius: var(--radio-md);
    background: rgba(20, 61, 94, 0.48);
    box-sizing: border-box;
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] [data-testid="stRadio"] label,
section[data-testid="stSidebar"] [data-testid="stAlert"] p {
    color: var(--c-profundo-texto);
}
section[data-testid="stSidebar"] a {
    color: #7dd3fc;
}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: var(--c-profundo-tenue);
    font-size: 0.77rem;
    line-height: 1.42;
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p.seccion-titulo,
section[data-testid="stSidebar"] p.seccion-titulo {
    margin: 0 0 0.25rem 0;
    color: var(--c-profundo-tenue);
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.045em;
    line-height: 1.3;
    text-transform: uppercase;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    max-width: 100%;
    min-height: 1.25rem;
    margin: 0 0 0.4rem 0;
}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] > div:first-child {
    min-width: 0;
}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    margin: 0;
    color: var(--c-profundo-tenue);
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    line-height: 1.3;
    text-transform: uppercase;
    white-space: nowrap;
}
section[data-testid="stSidebar"] [data-testid="stTooltipIcon"],
section[data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"] {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex: none;
    vertical-align: middle;
}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] {
    gap: 0.3rem;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    align-items: center;
    padding: 0.28rem 0.45rem;
    border-radius: var(--radio-sm);
    transition: background-color var(--dur-rapida) var(--curva);
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(255, 255, 255, 0.06);
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    font-size: 0.83rem;
    line-height: 1.3;
}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] label:not(:has(input:checked)) > div:first-of-type > div:first-child {
    border: 1.5px solid var(--c-profundo-tenue) !important;
    background-color: var(--c-profundo) !important;
}
section[data-testid="stSidebar"] [data-testid="stTooltipIcon"],
section[data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"] svg {
    color: var(--c-profundo-tenue);
    stroke: var(--c-profundo-tenue);
    fill: none;
}
section[data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"]:hover svg {
    color: var(--c-profundo-texto);
    stroke: var(--c-profundo-texto);
    fill: none;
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
    width: 100%;
    background: var(--c-profundo-2);
    border: 1px solid var(--c-profundo-borde);
    color: var(--c-profundo-texto);
    font-size: 0.85rem;
    font-weight: 500;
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
    display: flex;
    align-items: stretch;
    justify-content: space-between;
    gap: 1.5rem;
    margin: 0 0 0.35rem 0;
    padding: 1.25rem 1.6rem;
    border: 1px solid var(--c-profundo-borde);
    border-radius: var(--radio-lg);
    background: linear-gradient(135deg, var(--c-profundo) 0%, var(--c-profundo-2) 100%);
    box-shadow: var(--sombra-2);
}
.cabecera-principal {
    flex: 1 1 0;
    min-width: 0;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.cabecera h1 {
    margin: 0;
    padding: 0;
    color: #ffffff;
    font-size: clamp(1.2rem, 1.45vw + 0.1rem, 1.7rem);
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.2;
}
.cabecera p {
    margin: 0.3rem 0 0.85rem 0;
    color: var(--c-profundo-texto);
    font-size: 0.92rem;
    line-height: 1.4;
}
.chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}
.chip {
    display: inline-flex;
    align-items: baseline;
    gap: 0.4rem;
    padding: 0.22rem 0.7rem;
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 9999px;
    background: rgba(255, 255, 255, 0.08);
    font-size: 0.77rem;
    line-height: 1.45;
}
.chip-etiqueta {
    color: var(--c-profundo-tenue);
}
.chip-valor {
    color: #ffffff;
    font-weight: 600;
}
.cabecera-estado {
    flex: 0 0 auto;
    width: 326px;
    max-width: 100%;
    padding: 0.85rem 1.05rem;
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: var(--radio-md);
    background: rgba(12, 45, 72, 0.44);
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 0.45rem;
}
.cabecera-estado-top {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 0.2rem;
}
.cabecera-estado-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    color: #ffffff;
    font-size: 0.81rem;
    font-weight: 600;
    white-space: nowrap;
}
.cabecera-estado-punto {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--estado-color, var(--c-acento));
    flex: none;
}
.cabecera-estado-distancia {
    padding-left: 0.92rem;
    color: var(--c-profundo-texto);
    font-size: 0.77rem;
    font-weight: 500;
    line-height: 1.3;
}
.cabecera-estado-distancia strong {
    color: #ffffff;
    font-weight: 600;
}
.cabecera-estado-meta {
    display: flex;
    flex-direction: column;
    gap: 0.28rem;
    padding-top: 0.5rem;
    border-top: 1px solid rgba(255, 255, 255, 0.12);
}
.cabecera-meta-fila {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.75rem;
    font-size: 0.76rem;
    line-height: 1.35;
}
.cabecera-meta-clave {
    color: var(--c-profundo-tenue);
    white-space: nowrap;
}
.cabecera-meta-valor {
    color: #ffffff;
    font-weight: 600;
    text-align: right;
}
@media (max-width: 1080px) {
    .cabecera {
        flex-direction: column;
        gap: 1rem;
    }
    .cabecera-estado {
        width: 100%;
    }
}

[data-testid="stMain"] [data-testid="stMarkdownContainer"] p.seccion-titulo,
p.seccion-titulo {
    margin: 0.35rem 0 0.25rem 0;
    color: var(--c-texto-2);
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    line-height: 1.3;
    text-transform: uppercase;
}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p.seccion-titulo-resalto,
p.seccion-titulo-resalto {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.22rem 0.72rem;
    border: 1px solid color-mix(in srgb, var(--c-resalto) 38%, var(--c-borde));
    border-radius: 9999px;
    background: color-mix(in srgb, var(--c-resalto) 14%, var(--c-superficie));
    color: var(--c-resalto-texto);
}
p.seccion-titulo-resalto::before {
    content: "";
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--c-resalto);
}
.seccion-cabecera {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.35rem 1rem;
    margin: 0.6rem 0 0.2rem 0;
}
.seccion-cabecera p.seccion-titulo,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] .seccion-cabecera p.seccion-titulo {
    margin: 0;
}

/* Encabezado unificado de las 4 pestañas */
.bloque-encabezado {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.35rem 1rem;
    margin: 0.15rem 0 0.1rem 0;
}
.bloque-encabezado h3,
.bloque-encabezado h4 {
    margin: 0;
    padding: 0;
    color: var(--c-texto);
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.25;
}
.bloque-encabezado h3 {
    font-size: 1.25rem;
}
.bloque-encabezado h4 {
    font-size: 1.05rem;
}
.bloque-subtitulo {
    margin: 0.22rem 0 0.35rem 0;
    color: var(--c-texto-2);
    font-size: 0.87rem;
    line-height: 1.45;
}
.bloque-nota {
    color: var(--c-texto-3);
    font-size: 0.79rem;
    line-height: 1.35;
}
.pr-badge-rango {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.24rem 0.72rem;
    border: 1px solid var(--c-borde);
    border-radius: 9999px;
    background: var(--c-superficie);
    color: var(--c-texto-2);
    font-size: 0.76rem;
    font-weight: 500;
    white-space: nowrap;
}
.pr-badge-rango strong {
    color: var(--c-texto);
    font-weight: 600;
}

/* Cuadrícula y tarjetas de métricas de igual altura */
.tarjetas-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    align-items: stretch;
    margin: 0 0 0.25rem 0;
}
@media (max-width: 1020px) {
    .tarjetas-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
@media (max-width: 560px) {
    .tarjetas-grid {
        grid-template-columns: 1fr;
    }
}
[data-testid="stHorizontalBlock"]:has(.tarjeta) {
    align-items: stretch !important;
}
[data-testid="stColumn"]:has(.tarjeta) {
    display: flex;
    flex-direction: column;
}
[data-testid="stColumn"]:has(.tarjeta) > div,
[data-testid="stColumn"]:has(.tarjeta) > [data-testid="stVerticalBlock"],
[data-testid="stColumn"]:has(.tarjeta) [data-testid="stElementContainer"]:has(.tarjeta),
[data-testid="stColumn"]:has(.tarjeta) [data-testid="stLayoutWrapper"]:has(.tarjeta),
[data-testid="stColumn"]:has(.tarjeta) [data-testid="stMarkdown"]:has(.tarjeta),
[data-testid="stColumn"]:has(.tarjeta) [data-testid="stMarkdownContainer"]:has(.tarjeta) {
    flex: 1 1 auto;
    height: 100%;
}
.tarjeta {
    display: flex;
    flex-direction: column;
    height: 100%;
    min-width: 0;
    padding: 0.9rem 1.05rem;
    border: 1px solid var(--c-borde);
    border-radius: var(--radio-md);
    background: var(--c-superficie);
    box-shadow: var(--sombra-1);
    transition: transform var(--dur-rapida) var(--curva), box-shadow var(--dur-rapida) var(--curva);
}
.tarjeta::before {
    content: "";
    display: block;
    width: 22px;
    height: 3px;
    margin-bottom: 0.55rem;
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
    margin-top: 0.2rem;
    color: var(--c-texto);
    font-size: clamp(1.3rem, 1.65vw, 1.58rem);
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.18;
    white-space: nowrap;
}
.tarjeta-detalle {
    margin-top: auto;
    padding-top: 0.45rem;
    color: var(--c-texto-2);
    font-size: 0.78rem;
    line-height: 1.38;
}
.linea {
    display: block;
    margin-top: 0.12rem;
}
.linea:first-child {
    margin-top: 0;
}
.linea-tenue {
    color: var(--c-texto-3);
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
    margin: 0.25rem 0 0.75rem 0;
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
    color: color-mix(in srgb, var(--acento) 72%, #0c2d48);
}
.aviso-resalto .acento-texto {
    color: var(--c-resalto-texto);
}

/* Partición del dataset en la barra lateral */
.particion-barra {
    display: flex;
    gap: 2px;
    height: 9px;
    margin: 0.15rem 0 0.65rem 0;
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
    gap: 0.4rem;
    padding-bottom: 0.1rem;
}
.particion-item {
    display: flex;
    align-items: flex-start;
    gap: 0.45rem;
    font-size: 0.77rem;
    line-height: 1.28;
}
.particion-punto {
    flex: none;
    width: 8px;
    height: 8px;
    margin-top: 0.25rem;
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

/* Pestañas tipo segmentado a ancho completo y fijas bajo el header */
[role="tablist"] {
    position: sticky;
    top: calc(var(--alto-header) + 0.35rem);
    z-index: 80;
    display: flex;
    width: 100%;
    max-width: 100%;
    gap: 4px;
    margin: 0.25rem 0 0.6rem 0;
    padding: 4px;
    overflow-x: auto;
    border: 1px solid var(--c-profundo-borde);
    border-radius: var(--radio-md);
    background: var(--c-profundo);
    box-shadow: 0 0 0 6px var(--c-fondo), var(--sombra-2);
}
[role="tablist"]::after,
[data-testid="stTab"] .react-aria-SelectionIndicator {
    display: none;
}
[data-testid="stTab"] {
    flex: 1 1 0;
    justify-content: center;
    min-width: max-content;
    height: auto;
    padding: 0.48rem 0.9rem;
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
    background: rgba(255, 255, 255, 0.08);
}
[data-testid="stTab"][aria-selected="true"] {
    background: var(--c-acento);
    color: #ffffff;
    box-shadow: var(--sombra-1);
}
[data-testid="stTab"] p {
    color: inherit;
    font-size: 0.88rem;
    font-weight: 550;
}

/* Contenedores de gráficas, tablas, expanders e inputs sin bordes dobles ni recorte */
[data-testid="stPlotlyChart"] {
    padding: 0;
    overflow: hidden;
    border: 1px solid var(--c-borde);
    border-radius: var(--radio-lg);
    background: var(--c-superficie);
    box-shadow: var(--sombra-1);
    box-sizing: border-box;
}
[data-testid="stExpander"] [data-testid="stPlotlyChart"],
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stPlotlyChart"] {
    padding: 0;
    border: none;
    border-radius: 0;
    background: transparent;
    box-shadow: none;
}
[data-testid="stDataFrame"] {
    border: none;
    background: transparent;
    overflow: visible;
}
[data-testid="stDataFrame"] [data-testid="stDataFrameResizable"] {
    overflow: hidden;
    border: 1px solid var(--c-borde);
    border-radius: var(--radio-md);
    background: var(--c-superficie);
    box-shadow: var(--sombra-1);
}
[data-testid="stExpander"] [data-testid="stDataFrame"] [data-testid="stDataFrameResizable"] {
    box-shadow: none;
}
[data-testid="stMain"] [data-testid="stExpander"] details {
    border: 1px solid var(--c-borde);
    border-radius: var(--radio-md);
    background: var(--c-superficie);
    box-shadow: var(--sombra-1);
}
[data-testid="stMain"] [data-baseweb="select"] > div,
[data-testid="stMain"] [data-baseweb="input"] {
    border-color: var(--c-borde);
    border-radius: var(--radio-sm);
    background-color: var(--c-superficie);
    color: var(--c-texto);
}
[data-testid="stMain"] [data-testid="stDateInput"] > div {
    border: none;
    background: transparent;
}
[data-testid="stMain"] [data-testid="stSlider"] {
    padding: 0.5rem 0.75rem;
    border: 1px solid var(--c-borde);
    border-radius: var(--radio-md);
    background: var(--c-superficie);
}
[data-testid="stMain"] [data-testid="stColumn"]:last-child [data-testid="stElementContainer"]:has([data-testid="stRadio"]) {
    margin-left: auto;
}
[data-testid="stMain"] [data-testid="stRadio"] [data-testid="stRadioGroup"][aria-orientation="horizontal"] {
    display: inline-flex;
    flex-wrap: nowrap;
    gap: 0.25rem;
    padding: 0.25rem 0.35rem;
    border: 1px solid var(--c-borde);
    border-radius: var(--radio-md);
    background: var(--c-superficie);
    box-shadow: var(--sombra-1);
}
[data-testid="stMain"] [data-testid="stRadio"] [data-testid="stRadioGroup"][aria-orientation="horizontal"] label {
    padding: 0.22rem 0.55rem;
    border-radius: var(--radio-sm);
}
[data-testid="stMain"] [data-testid="stRadio"] [data-testid="stRadioGroup"][aria-orientation="horizontal"] label p {
    font-size: 0.84rem;
    font-weight: 500;
    color: var(--c-texto);
    white-space: nowrap;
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
.tarjetas-grid > .tarjeta:nth-child(2),
[data-testid="stColumn"]:nth-child(2) .tarjeta {
    animation-delay: 40ms;
}
.tarjetas-grid > .tarjeta:nth-child(3),
[data-testid="stColumn"]:nth-child(3) .tarjeta {
    animation-delay: 80ms;
}
.tarjetas-grid > .tarjeta:nth-child(4),
[data-testid="stColumn"]:nth-child(4) .tarjeta {
    animation-delay: 120ms;
}
.tarjetas-grid > .tarjeta:nth-child(n+5),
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
    .mapa-estacion-card:hover,
    .ranking-podio-card:hover,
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


def encabezado_pestana(titulo: str, subtitulo: str = "", extra_html: str = "") -> str:
    """Devuelve el encabezado unificado de pestaña con título, nota o badge derecho y subtítulo opcional."""
    sub_html = f'<p class="bloque-subtitulo">{subtitulo}</p>' if subtitulo else ""
    return (
        '<div class="bloque-encabezado">'
        f"<h3>{titulo}</h3>"
        f"{extra_html}"
        "</div>"
        f"{sub_html}"
    )


def cabecera_seccion(texto: str, resalto: bool = False, extra_html: str = "", subtitulo: str = "") -> str:
    """Devuelve un encabezado de sección coherente con título uniforme, complemento derecho y subtítulo opcional."""
    sub_html = f'<p class="bloque-subtitulo">{subtitulo}</p>' if subtitulo else ""
    return (
        '<div class="seccion-cabecera">'
        + titulo_seccion(texto, resalto=resalto)
        + extra_html
        + "</div>"
        + sub_html
    )


def chip_estado(etiqueta: str, valor: str) -> str:
    """Devuelve un chip de estado con etiqueta tenue y valor destacado."""
    return (
        '<span class="chip">'
        f'<span class="chip-etiqueta">{etiqueta}</span>'
        f'<span class="chip-valor">{valor}</span>'
        "</span>"
    )


ROLES_ESTACIONES_CORTOS = {
    "Ayacucho": "Cabecera · cuenca media",
    "Caicara": "Intermedia · confluencia Apure",
    "Ciudad_Bolivar": "Objetivo · cota alerta 16,5 m",
    "Palua": "Objetivo · confluencia Caroní",
}


def resumen_operativo_cabecera(
    resumen_cb: dict[str, Any] | None,
    fecha_referencia: pd.Timestamp | None,
    predicciones: pd.DataFrame,
) -> str:
    """Resumen operativo para el lado derecho de la cabecera sin repetir cifras de los KPIs."""
    umbral_cb = UMBRALES_ALERTA.get("Ciudad_Bolivar")
    estado_texto = "Sin lectura reciente"
    estado_color = "var(--c-profundo-tenue)"
    etiqueta_distancia = "Sin cota"

    if resumen_cb is not None and umbral_cb:
        nivel_cb = float(resumen_cb["nivel"])
        distancia = umbral_cb - nivel_cb
        cota_txt = f"cota {numero(umbral_cb, 1)} m"
        if distancia < 0:
            estado_texto = "Alerta por crecida"
            estado_color = "var(--c-alerta)"
            etiqueta_distancia = f"<strong>{numero(-distancia)} m sobre la cota</strong> ({cota_txt})"
        elif distancia < 1.5:
            estado_texto = "Atención por crecida"
            estado_color = "var(--c-resalto)"
            etiqueta_distancia = f"<strong>a {numero(distancia)} m de la cota</strong> ({cota_txt})"
        else:
            estado_texto = "Vigilancia normal"
            estado_color = "#38bdf8"
            etiqueta_distancia = f"<strong>a {numero(distancia)} m de la cota</strong> ({cota_txt})"

    filas_meta = []
    if fecha_referencia is not None:
        temporada = clasificar_temporada(fecha_referencia)
        filas_meta.append(
            '<div class="cabecera-meta-fila">'
            '<span class="cabecera-meta-clave">Temporada</span>'
            f'<span class="cabecera-meta-valor">{temporada["nombre"]}</span>'
            "</div>"
        )
    if not predicciones.empty and "Emision" in predicciones.columns:
        emision_max = pd.Timestamp(predicciones["Emision"].max())
        fin_pronostico = emision_max + pd.Timedelta(days=HORIZONTE_MAXIMO)
        ventana = f"{(emision_max + pd.Timedelta(days=1)).strftime('%d/%m')} – {fin_pronostico.strftime('%d/%m/%Y')}"
        filas_meta.append(
            '<div class="cabecera-meta-fila">'
            '<span class="cabecera-meta-clave">Pronóstico vigente</span>'
            f'<span class="cabecera-meta-valor">{ventana}</span>'
            "</div>"
        )
    else:
        filas_meta.append(
            '<div class="cabecera-meta-fila">'
            '<span class="cabecera-meta-clave">Pronóstico vigente</span>'
            '<span class="cabecera-meta-valor">Pendiente de entrenar</span>'
            "</div>"
        )

    return (
        f'<div class="cabecera-estado" style="--estado-color: {estado_color}">'
        '<div class="cabecera-estado-top">'
        '<span class="cabecera-estado-badge">'
        '<span class="cabecera-estado-punto"></span>'
        f"Ciudad Bolívar · {estado_texto}"
        "</span>"
        f'<span class="cabecera-estado-distancia">{etiqueta_distancia}</span>'
        "</div>"
        f'<div class="cabecera-estado-meta">{"".join(filas_meta)}</div>'
        "</div>"
    )


def cabecera_dashboard(chips: list[str], estado_html: str = "") -> str:
    """Devuelve la cabecera compacta: título, subtítulo, chips y resumen operativo derecho."""
    html_chips = "".join(chips)
    return (
        '<div class="cabecera">'
        '<div class="cabecera-principal">'
        "<h1>Sistema de Predicción de Niveles del Río Orinoco</h1>"
        "<p>Visualización histórica y pronóstico operativo diario de 1 a 14 días</p>"
        f'<div class="chips">{html_chips}</div>'
        "</div>"
        f"{estado_html}"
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
    """Tarjeta 'Ahora en el río' de una estación: nivel actual, cambio en 7 días y referencia."""
    nombre = NOMBRES_ESTACIONES.get(estacion, estacion)
    color = COLORES_ESTACIONES.get(estacion)
    if resumen is None:
        return tarjeta_metrica("—", nombre, color, linea_detalle("Sin datos observados", "linea-tenue"))
    detalle = detalle_cambio(resumen["cambio"])
    if estacion in UMBRALES_ALERTA:
        detalle += detalle_umbral(resumen["nivel"], UMBRALES_ALERTA[estacion])
    elif estacion in ROLES_ESTACIONES_CORTOS:
        detalle += linea_detalle(ROLES_ESTACIONES_CORTOS[estacion], "linea-tenue")
    if resumen["fecha"] != fecha_referencia:
        detalle += linea_detalle("Último dato: " + resumen["fecha"].strftime("%d/%m/%Y"), "linea-tenue")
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
        title=dict(
            text=titulo,
            x=0.018,
            xanchor="left",
            y=0.965,
            yanchor="top",
            font=dict(size=15, color=COLOR_TEXTO_GRAFICA),
        ),
        paper_bgcolor=COLOR_FONDO_GRAFICA,
        plot_bgcolor=COLOR_FONDO_GRAFICA,
        yaxis=dict(
            title=dict(text=eje_y, font=dict(size=12, color=COLOR_EJE)),
            gridcolor=COLOR_REJILLA,
            zeroline=False,
            showline=False,
            automargin=True,
            tickfont=dict(size=11, color=COLOR_EJE),
        ),
        xaxis=dict(
            gridcolor=COLOR_REJILLA,
            zeroline=False,
            linecolor=COLOR_REJILLA,
            automargin=True,
            tickfont=dict(size=11, color=COLOR_EJE),
        ),
        legend=dict(
            orientation="h",
            x=0.0,
            xanchor="left",
            y=1.02,
            yanchor="bottom",
            bgcolor="rgba(0, 0, 0, 0)",
            font=dict(size=12, color=COLOR_EJE),
        ),
        margin=dict(l=20, r=22, t=92, b=22),
    )


def etiquetar(fig: go.Figure, x, texto: str, color: str, fila: int = 0, anclaje: str = "right") -> None:
    """Etiqueta dentro de la gráfica con fondo bruma clara; cada fila usa una altura distinta para que no se superpongan."""
    desplazamiento_x = -6 if anclaje == "right" else (6 if anclaje == "left" else 0)
    fig.add_annotation(
        x=x, xref="x", y=0.98 - 0.08 * fila, yref="paper", text=texto, showarrow=False,
        xanchor=anclaje, yanchor="top", xshift=desplazamiento_x,
        font=dict(size=11, color=color),
        bgcolor="rgba(246, 249, 251, 0.92)",
        bordercolor="rgba(12, 45, 72, 0.12)",
        borderwidth=1,
        borderpad=3,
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
    """Construye la gráfica de series históricas con la partición cronológica."""
    fig = go.Figure()
    anio_val_ini = inicio_validacion.year
    anio_val_fin = (inicio_prueba - pd.Timedelta(days=1)).year
    anio_prueba_ini = inicio_prueba.year
    anio_prueba_fin = fin_prueba.year
    etiqueta_val = f"Validación ({anio_val_ini}–{anio_val_fin})"
    etiqueta_prueba = f"Prueba ({anio_prueba_ini}–{anio_prueba_fin})"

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
                name="Entrenamiento",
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
                name=etiqueta_val,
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
                name=etiqueta_prueba,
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
                annotation_text=f"Cota de alerta: {numero(umbral, 1)} m",
                annotation_position="bottom left",
                annotation_font=dict(color="#dc2626", size=11),
            )
        titulo = f"Serie Histórica Observada y Partición — {nombre}"

    fig.add_vline(x=inicio_validacion, line=dict(color="#f59e0b", width=1.8, dash="dash"))
    fig.add_vrect(
        x0=inicio_validacion,
        x1=inicio_prueba,
        fillcolor="rgba(250, 204, 21, 0.08)",
        line_width=1,
        line_dash="dot",
        line_color="rgba(250, 204, 21, 0.4)",
    )
    fig.add_vline(x=inicio_prueba, line=dict(color="#dc2626", width=1.8, dash="dash"))
    fig.add_vrect(
        x0=inicio_prueba,
        x1=fin_prueba,
        fillcolor="rgba(239, 68, 68, 0.08)",
        line_width=1,
        line_dash="dot",
        line_color="rgba(239, 68, 68, 0.4)",
    )
    # Las franjas son estrechas: las etiquetas van en filas distintas y alineadas a su borde derecho
    etiquetar(fig, inicio_prueba, etiqueta_val, "#a16207", fila=0, anclaje="right")
    etiquetar(fig, fin_prueba, etiqueta_prueba, "#dc2626", fila=1, anclaje="right")

    estilo_grafica(fig, titulo, "Nivel (m)", altura=510)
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
        bgcolor="#e6edf3",
        activecolor="#cfe8ef",
        bordercolor="#c9d6e2",
        borderwidth=1,
        font=dict(family=FUENTE_GRAFICA, size=11, color=COLOR_TEXTO_GRAFICA),
    )
    fig.update_layout(
        margin=dict(l=20, r=22, t=86, b=22),
        legend=dict(x=0.0, xanchor="left", y=1.02, yanchor="bottom"),
        xaxis=dict(
            rangeslider=dict(visible=True, thickness=0.07, bgcolor="#edf3f8", bordercolor="#c9d6e2", borderwidth=1),
            rangeselector=selector_rango,
        ),
    )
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
    valores_y: list[float] = []

    # 1. Historia previa observada
    hist_obs = historia[historia["Observado"]].sort_values("Fecha")
    if not hist_obs.empty:
        valores_y.extend(hist_obs["Nivel"].dropna().astype(float).tolist())
        modo_hist = "lines+markers" if len(hist_obs) <= 40 else "lines"
        fig.add_trace(go.Scatter(
            x=hist_obs["Fecha"],
            y=hist_obs["Nivel"],
            name="Historia observada",
            mode=modo_hist,
            line=dict(color="#64748b", width=2.0),
            marker=dict(size=4),
            hovertemplate="%{y:.2f} m<extra></extra>",
            hoverlabel=dict(namelength=-1),
        ))

    # 2. Nivel real observado en el periodo pronosticado
    gt_obs = ground_truth[ground_truth["Observado"]].sort_values("Fecha")
    if not gt_obs.empty:
        valores_y.extend(gt_obs["Real"].dropna().astype(float).tolist())
        fig.add_trace(go.Scatter(
            x=gt_obs["Fecha"],
            y=gt_obs["Real"],
            name="Observado real",
            mode="lines+markers",
            line=dict(color=COLOR_TEXTO_GRAFICA, width=3.4, dash="dashdot"),
            marker=dict(size=7, symbol="diamond", color=COLOR_TEXTO_GRAFICA, line=dict(color=COLOR_FONDO_GRAFICA, width=1.5)),
            hovertemplate="<b>%{y:.2f} m</b><extra></extra>",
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

        valores_y.extend(sub_pred["Prediccion"].dropna().astype(float).tolist())
        color_mod = COLORES_MODELOS.get(mod, "#0284c7")

        if not es_multimodelo:
            p1_7 = sub_pred[sub_pred["Horizonte"] <= 7]
            p8_14 = sub_pred[sub_pred["Horizonte"] >= 8]

            if not p1_7.empty:
                fig.add_trace(go.Scatter(
                    x=p1_7["Fecha"],
                    y=p1_7["Prediccion"],
                    name=f"{mod} (días 1–7)",
                    mode="lines+markers",
                    line=dict(color=color_mod, width=2.2, dash="solid"),
                    marker=dict(size=5.5),
                    hovertemplate="%{y:.2f} m<extra></extra>",
                    hoverlabel=dict(namelength=-1),
                ))

            if not p8_14.empty:
                x_destacada = pd.concat([p1_7.tail(1), p8_14]) if not p1_7.empty else p8_14
                fig.add_trace(go.Scatter(
                    x=x_destacada["Fecha"],
                    y=x_destacada["Prediccion"],
                    name=f"{mod} (días 8–14)",
                    mode="lines+markers",
                    line=dict(color=color_mod, width=3.2, dash="solid"),
                    marker=dict(size=7, symbol="diamond"),
                    hovertemplate="%{y:.2f} m<extra></extra>",
                    hoverlabel=dict(namelength=-1),
                ))
        else:
            ancho_linea = 2.8 if mod == "Ensamble" else 2.0
            tam_marcador = 5.5 if mod == "Ensamble" else 4.5
            fig.add_trace(go.Scatter(
                x=sub_pred["Fecha"],
                y=sub_pred["Prediccion"],
                name=f"{mod}",
                mode="lines+markers",
                line=dict(color=color_mod, width=ancho_linea),
                marker=dict(size=tam_marcador),
                hovertemplate="%{y:.2f} m<extra></extra>",
                hoverlabel=dict(namelength=-1),
            ))

    # 4. Línea de origen t0
    t0_dt = pd.Timestamp(fecha_origen)
    fig.add_vline(x=t0_dt, line=dict(color="#b45309", width=1.8, dash="dash"))
    fig.add_annotation(
        x=t0_dt,
        xref="x",
        y=0.98,
        yref="paper",
        text="Emisión t₀",
        showarrow=False,
        xanchor="right",
        yanchor="top",
        xshift=-5,
        font=dict(size=11, color="#b45309"),
        bgcolor="rgba(246, 249, 251, 0.92)",
        borderpad=3,
    )

    # 5. Sombreado para región prioritaria de largo plazo (días 8..max_horizonte) solo si aplica
    max_horizonte = int(predicciones["Horizonte"].max()) if not predicciones.empty else 0
    if max_horizonte >= 8:
        t7 = t0_dt + pd.Timedelta(days=7)
        t_fin = t0_dt + pd.Timedelta(days=max_horizonte)
        fig.add_vrect(
            x0=t7,
            x1=t_fin,
            fillcolor="rgba(14, 116, 144, 0.08)",
            line_width=1,
            line_dash="dot",
            line_color="rgba(14, 116, 144, 0.30)",
        )
        etiqueta_largo = f"Días 8–{max_horizonte}" if max_horizonte > 8 else "Día 8"
        fig.add_annotation(
            x=t_fin,
            xref="x",
            y=0.89,
            yref="paper",
            text=etiqueta_largo,
            showarrow=False,
            xanchor="right",
            yanchor="top",
            xshift=-4,
            font=dict(size=11, color="#0e7490"),
            bgcolor="rgba(246, 249, 251, 0.92)",
            borderpad=3,
        )

    # 6. Cota de alerta: solo se dibuja cuando los niveles están próximos para no aplastar el eje Y
    mostrar_umbral = False
    umbral_valor = UMBRALES_ALERTA.get(nombre_est)
    if umbral_valor is not None and valores_y:
        if max(valores_y) >= umbral_valor - 2.5:
            mostrar_umbral = True
            fig.add_hline(y=umbral_valor, line=dict(color="#dc2626", dash="dash", width=1.6))
            fig.add_annotation(
                x=0.01,
                xref="paper",
                y=umbral_valor,
                yref="y",
                text=f"Cota de alerta: {numero(umbral_valor, 1)} m",
                showarrow=False,
                xanchor="left",
                yanchor="bottom",
                yshift=4,
                font=dict(size=11, color="#dc2626"),
                bgcolor="rgba(246, 249, 251, 0.92)",
                borderpad=3,
            )

    nombre_legible = NOMBRES_ESTACIONES.get(nombre_est, nombre_est)
    if not es_multimodelo:
        titulo = f"{nombre_legible} — {modelos_lista[0]} (t₀ = {t0_dt.strftime('%d/%m/%Y')})"
    else:
        titulo = f"{nombre_legible} — Comparativa de {len(modelos_lista)} modelos (t₀ = {t0_dt.strftime('%d/%m/%Y')})"

    # Alto y margen inferior proporcionales a la cantidad de series para evitar solapes con el título y los ticks
    num_trazas = len(fig.data)
    filas_leyenda = max(1, (num_trazas + 6) // 7)
    altura_grafica = 420 + 24 * filas_leyenda
    margen_inferior = 50 + 24 * filas_leyenda

    estilo_grafica(fig, titulo, "Nivel (m)", altura=altura_grafica)

    rango_y_layout = {}
    if valores_y:
        y_min = min(valores_y)
        y_max = max(max(valores_y), umbral_valor) if mostrar_umbral and umbral_valor is not None else max(valores_y)
        amplitud = max(y_max - y_min, 0.4)
        rango_y_layout = dict(range=[y_min - 0.10 * amplitud, y_max + 0.18 * amplitud])

    fig.update_layout(
        title=dict(text=titulo, x=0.018, y=0.96, yanchor="top", font=dict(size=14.5, color=COLOR_TEXTO_GRAFICA)),
        legend=dict(
            orientation="h",
            x=0.0,
            xanchor="left",
            y=-0.18,
            yanchor="top",
            font=dict(size=11.5, color=COLOR_EJE),
            itemwidth=30,
            tracegroupgap=6,
        ),
        margin=dict(l=20, r=22, t=54, b=margen_inferior + 6),
        xaxis=dict(tickformat="%d/%m", hoverformat="%d/%m/%Y", automargin=True),
        yaxis=dict(automargin=True, **rango_y_layout),
    )
    return fig


def construir_mapa_cuenca(niveles: pd.DataFrame, observados: pd.DataFrame) -> go.Figure:
    """Construye el mapa MapLibre de la cuenca del Orinoco con subcuencas, cauce y estaciones."""

    def _hex_a_rgba(color_hex: str, alfa: float) -> str:
        """Convierte un color hexadecimal (#rrggbb) a cadena rgba() con opacidad dada."""
        limpio = color_hex.lstrip("#")
        rojo = int(limpio[0:2], 16)
        verde = int(limpio[2:4], 16)
        azul = int(limpio[4:6], 16)
        return f"rgba({rojo}, {verde}, {azul}, {alfa})"

    def _texto_cambio_hover(cambio: float | None) -> str:
        """Formatea el cambio en 7 días para el tooltip del mapa."""
        if cambio is None:
            return "Sin dato"
        if abs(cambio) < 0.005:
            return "Sin cambio"
        if cambio > 0:
            return f"▲ +{numero(cambio)} m"
        return f"▼ -{numero(abs(cambio))} m"

    fig = go.Figure()

    # 1. Cajas aproximadas de las subcuencas de lluvia (CHIRPS)
    nombres_subcuencas = {
        "Meta": "Meta",
        "Guaviare": "Guaviare",
        "Apure": "Apure",
        "Ventuari": "Ventuari",
        "Caroni": "Caroní",
    }
    posiciones_subcuencas = {
        "Meta": (5.35, -71.0),
        "Guaviare": (2.15, -71.5),
        "Apure": (8.45, -69.5),
        "Ventuari": (4.45, -66.0),
        "Caroni": (6.05, -62.45),
    }

    for subcuenca, caja in CAJAS_SUBCUENCAS.items():
        lat_min, lat_max, lon_min, lon_max = caja
        color_sub = COLORES_SUBCUENCAS.get(subcuenca, "#0e7490")
        nombre_sub = nombres_subcuencas.get(subcuenca, subcuenca)
        hover_sub = (
            f"<b>Subcuenca {nombre_sub}</b><br>"
            "<span style='color:#5f7689'>Caja aproximada de lluvia (CHIRPS)</span><br>"
            f"Latitud: {numero(lat_min, 1)}° a {numero(lat_max, 1)}° N<br>"
            f"Longitud: {numero(abs(lon_max), 1)}° a {numero(abs(lon_min), 1)}° W"
        )
        fig.add_trace(go.Scattermap(
            lat=[lat_min, lat_max, lat_max, lat_min, lat_min],
            lon=[lon_min, lon_min, lon_max, lon_max, lon_min],
            mode="lines",
            fill="toself",
            fillcolor=_hex_a_rgba(color_sub, 0.12),
            line=dict(color=_hex_a_rgba(color_sub, 0.58), width=1.5),
            name=f"Subcuenca {nombre_sub} (caja aproximada)",
            hovertext=hover_sub,
            hoverinfo="text",
            showlegend=False,
        ))

        lat_etiq, lon_etiq = posiciones_subcuencas.get(
            subcuenca,
            ((lat_min + lat_max) / 2.0, (lon_min + lon_max) / 2.0),
        )
        fig.add_trace(go.Scattermap(
            lat=[lat_etiq],
            lon=[lon_etiq],
            mode="text",
            text=[nombre_sub.upper()],
            textfont=dict(family=FUENTE_GRAFICA, size=11, color=color_sub, weight="bold"),
            hovertext=[hover_sub],
            hoverinfo="text",
            showlegend=False,
        ))

    # 2. Conexión aguas abajo Ayacucho -> Caicara -> Ciudad Bolívar -> Palúa siguiendo el cauce
    trazo_rio = [
        (ESTACIONES_GEO["Ayacucho"]["lat"], ESTACIONES_GEO["Ayacucho"]["lon"]),
        (6.18, -67.44),
        (6.62, -67.14),
        (7.08, -67.07),
        (7.46, -66.58),
        (ESTACIONES_GEO["Caicara"]["lat"], ESTACIONES_GEO["Caicara"]["lon"]),
        (7.67, -65.65),
        (7.76, -64.92),
        (7.98, -64.32),
        (ESTACIONES_GEO["Ciudad_Bolivar"]["lat"], ESTACIONES_GEO["Ciudad_Bolivar"]["lon"]),
        (8.27, -63.06),
        (ESTACIONES_GEO["Palua"]["lat"], ESTACIONES_GEO["Palua"]["lon"]),
    ]
    lats_rio = [punto[0] for punto in trazo_rio]
    lons_rio = [punto[1] for punto in trazo_rio]

    fig.add_trace(go.Scattermap(
        lat=lats_rio,
        lon=lons_rio,
        mode="lines",
        line=dict(width=9, color="rgba(14, 116, 144, 0.18)"),
        hoverinfo="skip",
        showlegend=False,
    ))
    fig.add_trace(go.Scattermap(
        lat=lats_rio,
        lon=lons_rio,
        mode="lines",
        line=dict(width=3.5, color="rgba(14, 116, 144, 0.78)"),
        name="Corredor fluvial aguas abajo",
        hovertext="<b>Cauce principal del Orinoco</b><br>Flujo aguas abajo: Puerto Ayacucho → Caicara → Ciudad Bolívar → Palúa",
        hoverinfo="text",
        showlegend=False,
    ))

    # Anotaciones de tiempos de viaje aguas abajo según ESTACIONES_GEO
    anotaciones_viaje = [
        (
            6.48,
            -66.28,
            f"{ESTACIONES_GEO['Ayacucho']['viaje_siguiente']} ↗",
            f"<b>Tiempo de viaje aproximado</b><br>Puerto Ayacucho → Caicara del Orinoco: {ESTACIONES_GEO['Ayacucho']['viaje_siguiente']}",
        ),
        (
            7.30,
            -65.18,
            f"→ {ESTACIONES_GEO['Caicara']['viaje_siguiente']}",
            f"<b>Tiempo de viaje aproximado</b><br>Caicara del Orinoco → Ciudad Bolívar: {ESTACIONES_GEO['Caicara']['viaje_siguiente']}",
        ),
    ]
    for lat_v, lon_v, texto_v, hover_v in anotaciones_viaje:
        fig.add_trace(go.Scattermap(
            lat=[lat_v],
            lon=[lon_v],
            mode="text",
            text=[texto_v],
            textposition="middle center",
            textfont=dict(family=FUENTE_GRAFICA, size=11, color="#0b5f75", weight="bold"),
            hovertext=[hover_v],
            hoverinfo="text",
            showlegend=False,
        ))

    # 3. Capas de halo y borde claro de las estaciones
    lats_objetivo = [info["lat"] for info in ESTACIONES_GEO.values() if info["es_objetivo"]]
    lons_objetivo = [info["lon"] for info in ESTACIONES_GEO.values() if info["es_objetivo"]]
    colores_objetivo = [
        COLORES_ESTACIONES.get(clave, "#0e7490")
        for clave, info in ESTACIONES_GEO.items()
        if info["es_objetivo"]
    ]
    fig.add_trace(go.Scattermap(
        lat=lats_objetivo,
        lon=lons_objetivo,
        mode="markers",
        marker=dict(size=30, color=colores_objetivo, opacity=0.24, allowoverlap=True),
        hoverinfo="skip",
        showlegend=False,
    ))

    lats_todas = [info["lat"] for info in ESTACIONES_GEO.values()]
    lons_todas = [info["lon"] for info in ESTACIONES_GEO.values()]
    tamanos_borde = [23 if info["es_objetivo"] else 19 for info in ESTACIONES_GEO.values()]
    fig.add_trace(go.Scattermap(
        lat=lats_todas,
        lon=lons_todas,
        mode="markers",
        marker=dict(size=tamanos_borde, color=COLOR_FONDO_GRAFICA, opacity=0.96, allowoverlap=True),
        hoverinfo="skip",
        showlegend=False,
    ))

    # 4. Marcadores principales y etiquetas sin solapamiento por estación
    for clave, info in ESTACIONES_GEO.items():
        resumen = calcular_resumen_estacion(niveles, observados, clave)
        color_est = COLORES_ESTACIONES.get(clave, "#0e7490")
        tamano = 17 if info["es_objetivo"] else 13

        lineas_hover = [
            f"<b>{info['nombre']}</b>",
            f"<span style='color:#5f7689'>{info['tipo']}</span>",
        ]
        if resumen is not None:
            fecha_txt = resumen["fecha"].strftime("%d/%m/%Y")
            lineas_hover.append(f"Último nivel observado: <b>{numero(resumen['nivel'])} m</b> ({fecha_txt})")
            lineas_hover.append(f"Cambio en 7 días: <b>{_texto_cambio_hover(resumen['cambio'])}</b>")
        else:
            lineas_hover.append("Último nivel observado: sin datos")

        if clave in UMBRALES_ALERTA:
            umbral = UMBRALES_ALERTA[clave]
            if resumen is not None:
                distancia = umbral - resumen["nivel"]
                if distancia < 0:
                    estado_umbral = f"{numero(-distancia)} m por encima"
                else:
                    estado_umbral = f"a {numero(distancia)} m"
                lineas_hover.append(f"Umbral de alerta: <b>{numero(umbral)} m</b> ({estado_umbral})")
            else:
                lineas_hover.append(f"Umbral de alerta: <b>{numero(umbral)} m</b>")

        lineas_hover.append(f"<span style='color:#3d5568'>{info['descripcion']}</span>")

        fig.add_trace(go.Scattermap(
            lat=[info["lat"]],
            lon=[info["lon"]],
            mode="markers+text",
            marker=dict(size=tamano, color=color_est, opacity=1.0, allowoverlap=True),
            text=[info["nombre_mapa"]],
            textposition=info["posicion_etiqueta"],
            textfont=dict(family=FUENTE_GRAFICA, size=12, color=COLOR_TEXTO_GRAFICA, weight="bold"),
            hovertext=["<br>".join(lineas_hover)],
            hoverinfo="text",
            name=info["nombre"],
            showlegend=False,
        ))

    fig.update_layout(
        height=580,
        margin=dict(l=0, r=0, t=0, b=0),
        font=dict(family=FUENTE_GRAFICA, size=12, color=COLOR_TEXTO_GRAFICA),
        hoverlabel=hoverlabel_base(),
        paper_bgcolor=COLOR_FONDO_GRAFICA,
        showlegend=False,
        map=dict(
            style="carto-voyager",
            center=dict(lat=5.35, lon=-68.15),
            zoom=4.78,
        ),
    )
    return fig


st.set_page_config(page_title="Nivel del Orinoco - Pronósticos", layout="wide")
st.markdown(ESTILO_CSS, unsafe_allow_html=True)

opciones_estacion = ["Todas las estaciones"] + ESTACIONES

with st.sidebar:
    with st.container(border=True):
        rango_sel = st.radio(
            "Rango de datos",
            list(RANGOS_ENTRENAMIENTO),
            format_func=lambda r: r.capitalize() + " · " + RANGOS_ENTRENAMIENTO[r]["descripcion"].split(" (")[0],
            help=(
                "El rango completo (1981-2026, saltando el hueco de Ayacucho 2007-2008) "
                "dio menor error en prueba que usar solo 2009-2026."
            ),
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
        seleccion_estacion = st.selectbox(
            "Estación · Serie histórica",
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
        st.caption(
            "Cero fuga de información (*No Data Leakage*): climatología y escaladores se ajustan "
            "solo en entrenamiento; la prueba se evalúa únicamente sobre días observados."
        )

    if st.button("Actualizar Datos / Caché", width="stretch"):
        st.cache_data.clear()
        st.rerun()

predicciones_rango = obtener_predicciones(
    rango_sel, archivo_predicciones.stat().st_mtime if archivo_predicciones.exists() else 0.0,
)

# Cabecera compacta con chips de estado, resumen operativo derecho y KPIs de la situación actual.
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
    chips_estado.append(chip_estado("Último dato", fecha_ultimo_dato.strftime("%d/%m/%Y")))
descripcion_corta = RANGOS_ENTRENAMIENTO[rango_sel]["descripcion"].split(" (")[0]
chips_estado.append(chip_estado("Entrenamiento", rango_sel + " (" + descripcion_corta + ")"))
if not predicciones_rango.empty:
    chips_estado.append(chip_estado("Modelos", str(predicciones_rango["Modelo"].nunique())))
estado_cabecera_html = resumen_operativo_cabecera(
    resumenes_estaciones.get("Ciudad_Bolivar"),
    fecha_ultimo_dato,
    predicciones_rango,
)
st.markdown(cabecera_dashboard(chips_estado, estado_cabecera_html), unsafe_allow_html=True)

st.markdown(titulo_seccion("Ahora en el río", resalto=True), unsafe_allow_html=True)
tarjetas_kpi_html = [
    html_kpi_estacion(estacion_kpi, resumenes_estaciones[estacion_kpi], fecha_ultimo_dato)
    for estacion_kpi in ESTACIONES
]
st.markdown('<div class="tarjetas-grid">' + "".join(tarjetas_kpi_html) + "</div>", unsafe_allow_html=True)

pestana_historia, pestana_mapa, pestana_ranking, pestana_backtest = st.tabs([
    "Serie Histórica y Partición",
    "Mapa del Río y Estaciones",
    "Ranking de modelos",
    "Pronóstico por día",
])

with pestana_historia:
    anio_val_ini = inicio_validacion_calc.year
    anio_val_fin = (inicio_prueba_calc - pd.Timedelta(days=1)).year
    anio_prueba_ini = inicio_prueba_calc.year
    anio_prueba_fin = fin_prueba_calc.year
    etiqueta_val_hist = f"Validación ({anio_val_ini}–{anio_val_fin})"
    etiqueta_prueba_hist = f"Prueba ({anio_prueba_ini}–{anio_prueba_fin})"

    nota_particion = (
        f'<span class="bloque-nota">Entrenamiento {inicio_train.year}–{fin_train.year} · '
        f"{etiqueta_val_hist} · {etiqueta_prueba_hist}</span>"
    )
    st.markdown(
        encabezado_pestana(
            "Registro Hidrológico Observado y Partición Temporal",
            "Niveles diarios observados en la red hidrométrica del Orinoco. "
            "La prueba permanece aislada del entrenamiento y de la selección de modelos.",
            extra_html=nota_particion,
        ),
        unsafe_allow_html=True,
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

    st.markdown(
        cabecera_seccion(
            f"Resumen estadístico del entrenamiento ({inicio_train.year}–{fin_train.year})",
            extra_html='<span class="bloque-nota">Pronósticos por modelo disponibles en la pestaña Pronóstico por día</span>',
        ),
        unsafe_allow_html=True,
    )
    tarjetas_resumen = []
    if seleccion_estacion == "Todas las estaciones":
        for est in ESTACIONES:
            s_train = niveles_datos.loc[niveles_datos.index < inicio_validacion_calc, est]
            s_train_obs = s_train[observados_datos.loc[niveles_datos.index < inicio_validacion_calc, est]]
            pct_obs = (len(s_train_obs) / len(s_train) * 100) if len(s_train) > 0 else 0
            detalle_est = (
                linea_detalle(f"Rango: {numero(s_train_obs.min())} – {numero(s_train_obs.max())} m")
                + linea_detalle(f"Cobertura observada: {numero(pct_obs, 1)} %", "linea-tenue")
            )
            tarjetas_resumen.append(
                tarjeta_metrica(
                    f"{numero(s_train_obs.mean())} m",
                    NOMBRES_ESTACIONES.get(est, est),
                    COLORES_ESTACIONES.get(est),
                    detalle_est,
                )
            )
    else:
        s_train = niveles_datos.loc[niveles_datos.index < inicio_validacion_calc, seleccion_estacion]
        s_train_obs = s_train[observados_datos.loc[niveles_datos.index < inicio_validacion_calc, seleccion_estacion]]
        pct_obs = (len(s_train_obs) / len(s_train) * 100) if len(s_train) > 0 else 0
        color_est = COLORES_ESTACIONES.get(seleccion_estacion)
        fecha_max = s_train_obs.idxmax().strftime("%d/%m/%Y") if not s_train_obs.empty else "—"
        fecha_min = s_train_obs.idxmin().strftime("%d/%m/%Y") if not s_train_obs.empty else "—"
        tarjetas_resumen = [
            tarjeta_metrica(
                f"{numero(s_train_obs.mean())} m",
                "Nivel Medio (Entrenamiento)",
                color_est,
                linea_detalle(f"Período {inicio_train.year}–{fin_train.year}", "linea-tenue"),
            ),
            tarjeta_metrica(
                f"{numero(s_train_obs.max())} m",
                "Nivel Máximo Observado",
                color_est,
                linea_detalle(f"Registrado el {fecha_max}", "linea-tenue"),
            ),
            tarjeta_metrica(
                f"{numero(s_train_obs.min())} m",
                "Nivel Mínimo Observado",
                color_est,
                linea_detalle(f"Registrado el {fecha_min}", "linea-tenue"),
            ),
            tarjeta_metrica(
                f"{numero(pct_obs, 1)} %",
                "Días Observados Reales",
                color_est,
                linea_detalle(f"{len(s_train_obs):,} de {len(s_train):,} días".replace(",", "."), "linea-tenue"),
            ),
        ]
    st.markdown('<div class="tarjetas-grid">' + "".join(tarjetas_resumen) + "</div>", unsafe_allow_html=True)

    if RUTA_LLUVIA.exists():
        lluvia_datos = obtener_lluvia(RUTA_LLUVIA.stat().st_mtime).loc[niveles_datos.index.min():niveles_datos.index.max()]
        col_lluvia_titulo, col_lluvia_ctrl = st.columns([2.6, 1.4], vertical_alignment="bottom")
        with col_lluvia_titulo:
            st.markdown(
                cabecera_seccion(
                    "Lluvia en las subcuencas del Orinoco (CHIRPS)",
                    subtitulo=(
                        "Lluvia diaria promediada por subcuenca (cajas aproximadas); "
                        "su aporte tarda días o semanas en reflejarse en el cauce."
                    ),
                ),
                unsafe_allow_html=True,
            )
        with col_lluvia_ctrl:
            tipo_lluvia = st.radio(
                "Tipo de serie de lluvia",
                ["Acumulada de 30 días", "Diaria"],
                horizontal=True,
                label_visibility="collapsed",
                key="rd_tipo_lluvia",
            )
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
        etiquetar(fig_lluvia, inicio_prueba_calc, etiqueta_val_hist, "#a16207", fila=0, anclaje="right")
        etiquetar(fig_lluvia, fin_prueba_calc, etiqueta_prueba_hist, "#dc2626", fila=1, anclaje="right")
        estilo_grafica(fig_lluvia, "Lluvia por subcuenca — " + tipo_lluvia.lower(), "Lluvia (" + eje_lluvia + ")", altura=420)
        fig_lluvia.update_layout(margin=dict(l=20, r=22, t=84, b=20))
        st.plotly_chart(fig_lluvia, width="stretch", config=CONFIG_PLOTLY)
    else:
        st.markdown(
            cabecera_seccion("Lluvia en las subcuencas del Orinoco (CHIRPS)"),
            unsafe_allow_html=True,
        )
        st.info("Todavía no se ha descargado la lluvia. Ejecuta `python descargar_lluvia_gee.py --proyecto ID_DEL_PROYECTO`.")

ESTILO_CSS_MAPA = """
<style>
.maplibregl-map {
    border-radius: calc(var(--radio-lg) - 1px);
}
.mapa-estaciones-lista {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 10px;
    height: 580px;
    box-sizing: border-box;
}
.mapa-estacion-card {
    flex: 1 1 0;
    min-height: 0;
    min-width: 0;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    padding: 0.72rem 0.9rem;
    border: 1px solid var(--c-borde);
    border-left: 4px solid var(--est-color, var(--c-acento));
    border-radius: var(--radio-md);
    background: var(--c-superficie);
    box-shadow: var(--sombra-1);
    box-sizing: border-box;
    transition: transform var(--dur-rapida) var(--curva), box-shadow var(--dur-rapida) var(--curva);
    animation: aparecer var(--dur-media) var(--curva) backwards;
}
.mapa-estacion-card:nth-child(2) {
    animation-delay: 40ms;
}
.mapa-estacion-card:nth-child(3) {
    animation-delay: 80ms;
}
.mapa-estacion-card:nth-child(4) {
    animation-delay: 120ms;
}
.mapa-estacion-card:hover {
    transform: translateY(-1px);
    box-shadow: var(--sombra-2);
}
.mapa-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
    min-width: 0;
}
.mapa-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.13rem 0.5rem;
    border-radius: 9999px;
    background: var(--c-acento-suave);
    color: var(--c-acento-hover);
    font-size: 0.68rem;
    font-weight: 600;
    line-height: 1.3;
    white-space: nowrap;
}
.mapa-badge-objetivo {
    background: color-mix(in srgb, var(--c-resalto) 18%, var(--c-superficie));
    color: var(--c-resalto-texto);
    border: 1px solid color-mix(in srgb, var(--c-resalto) 35%, var(--c-borde));
}
.mapa-coords {
    color: var(--c-texto-3);
    font-size: 0.7rem;
    font-weight: 500;
    white-space: nowrap;
}
.mapa-card-medio {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.5rem;
    min-width: 0;
    margin: 0.2rem 0;
}
.mapa-estacion-nombre {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    min-width: 0;
    color: var(--c-texto);
    font-size: 0.94rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.mapa-punto-estacion {
    flex: none;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--est-color, var(--c-acento));
    box-shadow: 0 0 0 2px var(--c-superficie), 0 0 0 3px color-mix(in srgb, var(--est-color, var(--c-acento)) 32%, transparent);
}
.mapa-estacion-nivel {
    flex: none;
    color: var(--c-texto);
    font-size: 1.4rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.1;
    white-space: nowrap;
}
.mapa-card-pie {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
    min-width: 0;
    padding-top: 0.35rem;
    border-top: 1px solid color-mix(in srgb, var(--c-borde) 65%, transparent);
    font-size: 0.75rem;
    line-height: 1.25;
}
.mapa-pie-izquierda {
    white-space: nowrap;
}
.mapa-pie-derecha {
    color: var(--c-texto-2);
    font-size: 0.72rem;
    text-align: right;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.mapa-leyenda-franja {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.55rem 1.25rem;
    margin-top: 0.75rem;
    padding: 0.65rem 1rem;
    border: 1px solid var(--c-borde);
    border-radius: var(--radio-md);
    background: var(--c-superficie);
    box-shadow: var(--sombra-1);
}
.mapa-leyenda-grupo {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem 0.9rem;
}
.mapa-leyenda-titulo {
    color: var(--c-texto-2);
    font-size: 0.71rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.mapa-leyenda-item {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
    color: var(--c-texto);
    font-size: 0.8rem;
    font-weight: 500;
}
.mapa-swatch-caja {
    width: 12px;
    height: 12px;
    border-radius: 3px;
    border: 1.5px solid var(--swatch-color, var(--c-acento));
    background: color-mix(in srgb, var(--swatch-color, var(--c-acento)) 18%, transparent);
}
.mapa-swatch-rio {
    width: 18px;
    height: 3px;
    border-radius: 2px;
    background: rgba(14, 116, 144, 0.82);
}
.mapa-leyenda-nota {
    color: var(--c-texto-3);
    font-size: 0.76rem;
}
@media (max-width: 900px) {
    .mapa-estaciones-lista {
        height: auto;
    }
}
</style>
"""


def _html_cambio_mapa(cambio: float | None) -> str:
    """Devuelve el fragmento HTML del cambio en 7 días para las tarjetas del mapa."""
    if cambio is None:
        return '<span class="delta-neutro">Sin dato en 7 días</span>'
    if abs(cambio) < 0.005:
        return '<span class="delta-neutro">Sin cambio en 7 días</span>'
    if cambio > 0:
        return f'<span class="delta-sube">▲ {numero(cambio)} m en 7 días</span>'
    return f'<span class="delta-baja">▼ {numero(abs(cambio))} m en 7 días</span>'


def _html_detalle_derecho_mapa(clave: str, info: dict[str, Any], resumen: dict[str, Any] | None) -> str:
    """Devuelve el detalle contextual derecho de cada tarjeta: umbral de alerta o tramo aguas abajo."""
    if clave in UMBRALES_ALERTA and resumen is not None:
        distancia = UMBRALES_ALERTA[clave] - resumen["nivel"]
        if distancia < 0:
            return f'<span class="umbral-alerta">{numero(-distancia)} m sobre alerta</span>'
        if distancia < 1.0:
            return f'<span class="umbral-alerta">a {numero(distancia)} m de alerta</span>'
        return f'<span class="umbral-ok">a {numero(distancia)} m de alerta</span>'
    return info["detalle_corto"]


def html_panel_estaciones_mapa(niveles: pd.DataFrame, observados: pd.DataFrame) -> str:
    """Genera las 4 tarjetas compactas apiladas con la misma altura total que el mapa."""
    tarjetas = []
    for clave, info in ESTACIONES_GEO.items():
        resumen = calcular_resumen_estacion(niveles, observados, clave)
        color_est = COLORES_ESTACIONES.get(clave, "#0e7490")
        clase_badge = "mapa-badge mapa-badge-objetivo" if info["es_objetivo"] else "mapa-badge"
        nivel_txt = f"{numero(resumen['nivel'])} m" if resumen is not None else "—"
        cambio_html = _html_cambio_mapa(resumen["cambio"]) if resumen is not None else '<span class="delta-neutro">Sin datos</span>'
        detalle_der = _html_detalle_derecho_mapa(clave, info, resumen)
        coords_txt = f"{numero(info['lat'])}° N · {numero(abs(info['lon']))}° W"

        tarjetas.append(
            f'<div class="mapa-estacion-card" style="--est-color: {color_est}">'
            '<div class="mapa-card-top">'
            f'<span class="{clase_badge}">{info["badge"]}</span>'
            f'<span class="mapa-coords">{coords_txt}</span>'
            "</div>"
            '<div class="mapa-card-medio">'
            f'<span class="mapa-estacion-nombre"><span class="mapa-punto-estacion"></span>{info["nombre"]}</span>'
            f'<span class="mapa-estacion-nivel">{nivel_txt}</span>'
            "</div>"
            '<div class="mapa-card-pie">'
            f'<span class="mapa-pie-izquierda">{cambio_html}</span>'
            f'<span class="mapa-pie-derecha">{detalle_der}</span>'
            "</div>"
            "</div>"
        )
    return '<div class="mapa-estaciones-lista">' + "".join(tarjetas) + "</div>"


def html_leyenda_subcuencas_mapa() -> str:
    """Devuelve la franja inferior con la leyenda de cajas aproximadas de subcuencas y corredor fluvial."""
    nombres_sub = {
        "Meta": "Meta",
        "Guaviare": "Guaviare",
        "Apure": "Apure",
        "Ventuari": "Ventuari",
        "Caroni": "Caroní",
    }
    items = []
    for subcuenca in CAJAS_SUBCUENCAS:
        color_sub = COLORES_SUBCUENCAS.get(subcuenca, "#0e7490")
        nombre_sub = nombres_sub.get(subcuenca, subcuenca)
        items.append(
            '<span class="mapa-leyenda-item">'
            f'<span class="mapa-swatch-caja" style="--swatch-color: {color_sub}"></span>'
            f"{nombre_sub}"
            "</span>"
        )
    return (
        '<div class="mapa-leyenda-franja">'
        '<div class="mapa-leyenda-grupo">'
        '<span class="mapa-leyenda-titulo">Subcuencas de lluvia</span>'
        + "".join(items)
        + '<span class="mapa-leyenda-item">'
        '<span class="mapa-swatch-rio"></span>'
        "Flujo aguas abajo"
        "</span>"
        "</div>"
        '<span class="mapa-leyenda-nota">Cajas rectangulares aproximadas de lluvia CHIRPS (no son límites hidrográficos exactos).</span>'
        "</div>"
    )


with pestana_mapa:
    st.markdown(ESTILO_CSS_MAPA, unsafe_allow_html=True)
    st.markdown(
        encabezado_pestana(
            "Cuenca del Orinoco y Red Hidrométrica",
            "Ubicación de las estaciones hidrométricas aguas abajo y las cajas aproximadas de lluvia por subcuenca.",
            extra_html='<span class="bloque-nota">Pasa el cursor sobre estaciones y subcuencas · Rueda del ratón para acercar</span>',
        ),
        unsafe_allow_html=True,
    )

    col_mapa, col_estaciones = st.columns([1.95, 1.05], gap="medium")
    with col_mapa:
        fig_mapa = construir_mapa_cuenca(niveles_datos, observados_datos)
        config_mapa = {**CONFIG_PLOTLY, "scrollZoom": True}
        st.plotly_chart(fig_mapa, width="stretch", config=config_mapa)
    with col_estaciones:
        st.markdown(html_panel_estaciones_mapa(niveles_datos, observados_datos), unsafe_allow_html=True)

    st.markdown(html_leyenda_subcuencas_mapa(), unsafe_allow_html=True)


ESTILO_CSS_PRONOSTICO = """
<style>
.pr-zona-ancla {
    display: none;
}

/* Panel tarjeta de controles de pronóstico */
.st-key-pr_panel_controles {
    background: var(--c-superficie);
    border: 1px solid var(--c-borde) !important;
    border-radius: var(--radio-lg) !important;
    box-shadow: var(--sombra-1);
    padding: 0.95rem 1.15rem 1rem 1.15rem !important;
    margin-bottom: 0.5rem;
}
.pr-controles-titulo {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] .pr-controles-titulo p.seccion-titulo,
.pr-controles-titulo p.seccion-titulo {
    margin: 0;
}
.pr-contador-modelos {
    display: inline-flex;
    align-items: center;
    padding: 0.12rem 0.54rem;
    border-radius: 9999px;
    background: var(--c-acento-suave);
    color: var(--c-acento-hover);
    font-size: 0.72rem;
    font-weight: 600;
}

/* Botones Todos / Top / Desmarcar alineados a la derecha con el mismo alto */
.st-key-pr_acciones_modelos [data-testid="stHorizontalBlock"] {
    gap: 0.4rem;
    align-items: center;
}
.st-key-pr_acciones_modelos .stButton > button {
    height: 2.05rem;
    min-height: 2.05rem;
    padding: 0 0.6rem;
    border-radius: var(--radio-sm);
    font-size: 0.8rem;
    font-weight: 500;
    line-height: 1;
    white-space: nowrap;
}
.st-key-pr_acciones_modelos .stButton > button p {
    font-size: 0.8rem;
    line-height: 1;
    white-space: nowrap;
}

/* 4 grupos de pills con altura pareja y pozos sutiles sin borde doble */
.st-key-pr_fila_grupos > [data-testid="stHorizontalBlock"],
.st-key-pr_fila_grupos [data-testid="stHorizontalBlock"] {
    align-items: stretch !important;
}
.st-key-pr_fila_grupos [data-testid="stColumn"] {
    display: flex;
    flex-direction: column;
}
.st-key-pr_fila_grupos [data-testid="stColumn"] > div,
.st-key-pr_fila_grupos [data-testid="stColumn"] [data-testid="stVerticalBlock"],
.st-key-pr_fila_grupos [data-testid="stColumn"] [data-testid="stElementContainer"],
.st-key-pr_fila_grupos [data-testid="stColumn"] [data-testid="stLayoutWrapper"] {
    flex: 1 1 auto;
    display: flex;
    flex-direction: column;
    height: 100%;
}
.st-key-pr_grupo_0,
.st-key-pr_grupo_1,
.st-key-pr_grupo_2,
.st-key-pr_grupo_3 {
    flex: 1 1 auto;
    height: 100%;
    padding: 0.55rem 0.68rem 0.5rem 0.68rem;
    border: 1px solid rgba(12, 45, 72, 0.08);
    border-radius: var(--radio-sm);
    background: rgba(230, 237, 243, 0.72);
}
.st-key-pr_fila_grupos [data-testid="stWidgetLabel"] {
    margin-bottom: 0.3rem;
}
.st-key-pr_fila_grupos [data-testid="stWidgetLabel"] p {
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--c-texto-2);
    letter-spacing: 0.01em;
    white-space: nowrap;
}
.st-key-pr_fila_grupos [data-testid="stButtonGroup"] > div {
    gap: 0.3rem;
}
.st-key-pr_fila_grupos [data-testid="stButtonGroup"] button {
    padding: 0.16rem 0.52rem;
    min-height: 1.78rem;
    font-size: 0.77rem;
    border-radius: 7px;
}
.st-key-pr_fila_grupos [data-testid="stButtonGroup"] button p {
    font-size: 0.77rem;
    line-height: 1.2;
}

.pr-separador {
    margin: 0.5rem 0 0.45rem 0;
    border: none;
    border-top: 1px solid var(--c-borde);
}

/* Fila inferior de 4 controles dentro del panel tarjeta */
.st-key-pr_fila_controles [data-testid="stWidgetLabel"] p {
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--c-texto-2);
}
.st-key-pr_fila_controles [data-testid="stSlider"] {
    padding: 0 8px !important;
    border: none !important;
    border-radius: 0 !important;
    background: transparent !important;
}
.st-key-pr_fila_controles [data-testid="stSlider"] [data-baseweb="slider"] {
    margin-top: 0.65rem;
}
.st-key-pr_fila_controles [data-baseweb="select"] > div,
.st-key-pr_fila_controles [data-baseweb="input"] {
    background-color: #ffffff;
}

/* Cabecera de resultados con título uniforme y chips de modelos con wrap */
.pr-resultados-cabecera {
    margin: 0.35rem 0 0.35rem 0;
}
.pr-chips-modelos {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    margin-top: 0.3rem;
}
.pr-chip-modelo {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
    padding: 0.16rem 0.58rem;
    border: 1px solid var(--c-borde);
    border-radius: 9999px;
    background: var(--c-superficie);
    color: var(--c-texto);
    font-size: 0.76rem;
    font-weight: 500;
    line-height: 1.35;
}
.pr-chip-punto {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    flex: none;
}

/* Cabecera de cada estación */
.pr-estacion-cabecera {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.45rem 0.85rem;
    margin: 0.3rem 0 0.55rem 0;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid var(--c-borde);
}
.pr-estacion-titulo {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
}
.pr-estacion-barra {
    width: 4px;
    height: 1.15rem;
    border-radius: 9999px;
    flex: none;
}
.pr-estacion-titulo h4 {
    margin: 0;
    font-size: 1.05rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: var(--c-texto);
}
.pr-estacion-meta {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.35rem;
}
.pr-meta-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.14rem 0.55rem;
    border: 1px solid var(--c-borde);
    border-radius: 9999px;
    background: var(--c-superficie);
    color: var(--c-texto-2);
    font-size: 0.75rem;
    font-weight: 500;
}
.pr-meta-pill strong {
    color: var(--c-texto);
    font-weight: 600;
}
.pr-meta-pill-alerta {
    border-color: color-mix(in srgb, var(--c-alerta) 30%, var(--c-borde));
    background: color-mix(in srgb, var(--c-alerta) 8%, var(--c-superficie));
    color: var(--c-alerta);
}

/* Leyenda de largo plazo para la tabla comparativa diaria */
.pr-leyenda-largo {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
    font-size: 0.75rem;
    color: var(--c-texto-2);
}
.pr-leyenda-muestra {
    width: 12px;
    height: 12px;
    border-radius: 3px;
    border: 1px solid rgba(14, 116, 144, 0.35);
    background: rgba(14, 116, 144, 0.14);
}

/* Boletín automático dentro de aviso_destacado */
.pr-boletin-etiqueta {
    display: inline-block;
    margin-left: 0.45rem;
    padding: 0.08rem 0.5rem;
    border-radius: 9999px;
    background: var(--c-superficie-2);
    color: var(--c-texto-2);
    font-size: 0.72rem;
    font-weight: 600;
    vertical-align: middle;
}
.pr-boletin-linea {
    margin: 0.25rem 0 0 0;
    line-height: 1.45;
}
.pr-boletin-alerta {
    margin: 0.35rem 0 0 0;
    color: var(--c-alerta);
    font-weight: 600;
}
.pr-boletin-nota {
    margin: 0.4rem 0 0 0;
    color: var(--c-texto-3);
    font-size: 0.77rem;
}

/* Ajustes escopados únicamente al panel de esta pestaña */
[role="tabpanel"]:has(.pr-zona-ancla) .aviso {
    margin: 0.15rem 0 0.6rem 0;
}

/* Sub-pestañas secundarias para "Todas las estaciones" (control segmentado claro y no sticky) */
[role="tabpanel"]:has(.pr-zona-ancla) [role="tablist"] {
    position: static;
    top: auto;
    z-index: auto;
    background: var(--c-superficie-2);
    border: 1px solid var(--c-borde);
    padding: 3px;
    border-radius: var(--radio-md);
    margin: 0.15rem 0 0.25rem 0;
    box-shadow: none;
}
[role="tabpanel"]:has(.pr-zona-ancla) [role="tablist"] [data-testid="stTab"] {
    color: var(--c-texto-2);
    padding: 0.35rem 0.95rem;
}
[role="tabpanel"]:has(.pr-zona-ancla) [role="tablist"] [data-testid="stTab"]:hover {
    color: var(--c-texto);
    background: rgba(12, 45, 72, 0.05);
}
[role="tabpanel"]:has(.pr-zona-ancla) [role="tablist"] [data-testid="stTab"][aria-selected="true"] {
    background: var(--c-superficie);
    color: var(--c-texto);
    box-shadow: var(--sombra-1);
}
</style>
"""


def _formatear_decimal_pronostico(valor: Any, decimales: int = 3) -> str:
    """Formatea un número con coma decimal para tablas y tarjetas de pronóstico; devuelve '—' si falta."""
    if pd.isna(valor):
        return "—"
    return numero(float(valor), decimales)


def _formatear_metros_pronostico(valor: Any, decimales: int = 3) -> str:
    """Formatea una métrica en metros con coma decimal; devuelve '—' si falta."""
    if pd.isna(valor):
        return "—"
    return f"{numero(float(valor), decimales)} m"


def _markdown_basico_a_html(texto: str) -> str:
    """Convierte negritas (**...**) y cursivas (_..._) simples del boletín a HTML seguro."""
    seguro = texto.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    partes_negrita = seguro.split("**")
    resultado_negrita = []
    for idx, trozo in enumerate(partes_negrita):
        if idx % 2 == 1 and idx < len(partes_negrita) - 1:
            resultado_negrita.append(f"<strong>{trozo}</strong>")
        else:
            resultado_negrita.append(trozo)
    texto_html = "".join(resultado_negrita)
    if texto_html.startswith("_") and texto_html.endswith("_") and len(texto_html) > 2:
        texto_html = f"<em>{texto_html[1:-1]}</em>"
    return texto_html


def html_cabecera_resultados(fecha_origen: pd.Timestamp, modelos: list[str]) -> str:
    """Devuelve el título corto de resultados y la lista de modelos como chips con color."""
    chips = []
    for modelo in modelos:
        color = COLORES_MODELOS.get(modelo, "#0e7490")
        chips.append(
            '<span class="pr-chip-modelo">'
            f'<span class="pr-chip-punto" style="background: {color}"></span>'
            f"{modelo}"
            "</span>"
        )
    return (
        '<div class="pr-resultados-cabecera">'
        + titulo_seccion(f"Resultados desde {fecha_origen.strftime('%d/%m/%Y')}")
        + f'<div class="pr-chips-modelos">{"".join(chips)}</div>'
        + "</div>"
    )


def html_cabecera_estacion(
    est_sim: str,
    nombre_legible: str,
    sub_hist: pd.DataFrame,
    sub_mets: pd.DataFrame,
) -> str:
    """Encabezado claro para una estación con nivel en t₀, cota de alerta y estado de evaluación."""
    color_est = COLORES_ESTACIONES.get(est_sim, "#0e7490")
    pills = []

    hist_obs = sub_hist[sub_hist["Observado"]].sort_values("Fecha")
    if not hist_obs.empty:
        nivel_t0 = float(hist_obs["Nivel"].iloc[-1])
        pills.append(f'<span class="pr-meta-pill">Nivel en t₀: <strong>{numero(nivel_t0, 2)} m</strong></span>')

    if est_sim in UMBRALES_ALERTA:
        umbral = UMBRALES_ALERTA[est_sim]
        pills.append(
            f'<span class="pr-meta-pill pr-meta-pill-alerta">Cota de alerta: {numero(umbral, 1)} m</span>'
        )

    if sub_mets["MAE"].isna().all():
        pills.append('<span class="pr-meta-pill">Modo operativo</span>')
    else:
        dias_eval = int(sub_mets["dias_evaluados"].max()) if "dias_evaluados" in sub_mets.columns else 0
        etiqueta_dias = "1 día evaluado" if dias_eval == 1 else f"{dias_eval} días evaluados"
        pills.append(f'<span class="pr-meta-pill">{etiqueta_dias}</span>')

    return (
        '<div class="pr-estacion-cabecera">'
        '<div class="pr-estacion-titulo">'
        f'<span class="pr-estacion-barra" style="background: {color_est}"></span>'
        f"<h4>{nombre_legible}</h4>"
        "</div>"
        f'<div class="pr-estacion-meta">{"".join(pills)}</div>'
        "</div>"
    )


def html_boletin_evento(texto_boletin: str, modelo: str, color: str) -> str:
    """Presenta el boletín automático como tarjeta destacada coherente con el sistema de diseño."""
    lineas_crudas = [linea.strip() for linea in texto_boletin.split("  \n") if linea.strip()]
    hay_alerta = any("**Alerta:**" in linea for linea in lineas_crudas)
    color_tarjeta = "#dc2626" if hay_alerta else color

    bloques_html = []
    for idx, linea in enumerate(lineas_crudas):
        linea_html = _markdown_basico_a_html(linea)
        if "**Alerta:**" in linea:
            bloques_html.append(f'<p class="pr-boletin-alerta">{linea_html}</p>')
        elif linea.startswith("_") and linea.endswith("_"):
            bloques_html.append(f'<p class="pr-boletin-nota">{linea_html}</p>')
        elif idx == 0:
            bloques_html.append(f'<p class="pr-boletin-linea">{linea_html}</p>')
        else:
            bloques_html.append(f'<p class="pr-boletin-linea">{linea_html}</p>')

    titulo_html = f'Boletín automático<span class="pr-boletin-etiqueta">Modelo {modelo}</span>'
    return aviso_destacado(titulo_html, "".join(bloques_html), color_tarjeta)


def renderizar_estacion_evento(
    est_sim: str,
    sub_preds: pd.DataFrame,
    sub_hist: pd.DataFrame,
    sub_gt: pd.DataFrame,
    sub_mets: pd.DataFrame,
    t0_timestamp: pd.Timestamp,
    info_temp: dict,
    rango_sel: str,
) -> None:
    """Renderiza métricas, ranking, gráfica, boletín y tabla diaria de una estación."""
    nombre_legible = NOMBRES_ESTACIONES.get(est_sim, est_sim)
    modelos_en_est = list(sub_preds["Modelo"].unique())

    st.markdown(
        html_cabecera_estacion(est_sim, nombre_legible, sub_hist, sub_mets),
        unsafe_allow_html=True,
    )

    if sub_mets["MAE"].isna().all():
        st.markdown(
            aviso_destacado(
                "Pronóstico operativo (sin nivel observado todavía)",
                "Aún no existen mediciones reales en las fechas pronosticadas, por lo que no se puede calcular "
                "el error. Elige una fecha de emisión anterior para auditar el desempeño de los modelos.",
                "#0e7490",
            ),
            unsafe_allow_html=True,
        )
    elif len(modelos_en_est) == 1:
        sub_met = sub_mets.iloc[0]
        modelo_nombre = str(sub_met["Modelo"])
        color_modelo = COLORES_MODELOS.get(modelo_nombre, "#0284c7")
        st.markdown(
            aviso_destacado(
                f"Modelo evaluado: <span class='acento-texto'>{modelo_nombre}</span>",
                "",
                color_modelo,
            ),
            unsafe_allow_html=True,
        )
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        mc1.markdown(
            tarjeta_metrica(_formatear_metros_pronostico(sub_met["MAE"], 3), "MAE Global", color_modelo),
            unsafe_allow_html=True,
        )
        mc2.markdown(
            tarjeta_metrica(_formatear_metros_pronostico(sub_met["RMSE"], 3), "RMSE Global", color_modelo),
            unsafe_allow_html=True,
        )
        mc3.markdown(
            tarjeta_metrica(_formatear_decimal_pronostico(sub_met["R2"], 2), "Coeficiente R²", color_modelo),
            unsafe_allow_html=True,
        )
        mc4.markdown(
            tarjeta_metrica(_formatear_metros_pronostico(sub_met["MAE_corto"], 3), "MAE Corto (1–7 d)", color_modelo),
            unsafe_allow_html=True,
        )
        mc5.markdown(
            tarjeta_metrica(_formatear_metros_pronostico(sub_met["MAE_largo"], 3), "MAE Largo (8–14 d)", color_modelo),
            unsafe_allow_html=True,
        )
    else:
        mets_ordenadas = sub_mets.sort_values("MAE").reset_index(drop=True)
        mejor_mod = mets_ordenadas.iloc[0]
        color_ganador = COLORES_MODELOS.get(mejor_mod["Modelo"], "#0284c7")

        partes_ganador = [
            f"<b>MAE Global:</b> {_formatear_metros_pronostico(mejor_mod['MAE'], 3)}",
            f"<b>RMSE:</b> {_formatear_metros_pronostico(mejor_mod['RMSE'], 3)}",
        ]
        if not pd.isna(mejor_mod["MAE_largo"]):
            partes_ganador.insert(
                1, f"<b>MAE Largo (días 8–14):</b> {_formatear_metros_pronostico(mejor_mod['MAE_largo'], 3)}"
            )
        st.markdown(
            aviso_destacado(
                f"Mejor desempeño: <span class='acento-texto'>{mejor_mod['Modelo']}</span>",
                " · ".join(partes_ganador),
                color_ganador,
                resalto=True,
            ),
            unsafe_allow_html=True,
        )

        brechas_vs_mejor = []
        for idx_m, mae_val in enumerate(mets_ordenadas["MAE"]):
            if idx_m == 0:
                brechas_vs_mejor.append("Líder")
            elif pd.isna(mae_val):
                brechas_vs_mejor.append("—")
            else:
                diff_cm = (float(mae_val) - float(mejor_mod["MAE"])) * 100.0
                brechas_vs_mejor.append("Empate" if diff_cm < 0.05 else f"+{numero(diff_cm, 1)} cm")

        tabla_ranking = pd.DataFrame({
            "Pos.": range(1, len(mets_ordenadas) + 1),
            "Modelo": mets_ordenadas["Modelo"],
            "MAE (m)": mets_ordenadas["MAE"],
            "RMSE (m)": mets_ordenadas["RMSE"],
            "R²": mets_ordenadas["R2"],
            "MAE 1–7 d (m)": mets_ordenadas["MAE_corto"],
            "MAE 8–14 d (m)": mets_ordenadas["MAE_largo"],
            "Brecha vs mejor": brechas_vs_mejor,
        })

        def _resaltar_lider(fila: pd.Series) -> list[str]:
            if fila["Pos."] == 1:
                return ["background-color: rgba(245, 158, 11, 0.10); font-weight: 600" for _ in fila]
            return ["" for _ in fila]

        estilo_ranking = (
            tabla_ranking.style.format(
                {
                    "MAE (m)": lambda v: _formatear_decimal_pronostico(v, 3),
                    "RMSE (m)": lambda v: _formatear_decimal_pronostico(v, 3),
                    "R²": lambda v: _formatear_decimal_pronostico(v, 2),
                    "MAE 1–7 d (m)": lambda v: _formatear_decimal_pronostico(v, 3),
                    "MAE 8–14 d (m)": lambda v: _formatear_decimal_pronostico(v, 3),
                },
                na_rep="—",
            )
            .apply(_resaltar_lider, axis=1)
        )
        st.dataframe(
            estilo_ranking,
            width="stretch",
            height="content",
            hide_index=True,
            placeholder="—",
            column_config={
                "Pos.": st.column_config.NumberColumn("Pos.", width="small", help="Posición ordenada por menor MAE global"),
                "Modelo": st.column_config.TextColumn("Modelo"),
                "MAE (m)": st.column_config.NumberColumn("MAE (m)", help="Error absoluto medio en metros"),
                "RMSE (m)": st.column_config.NumberColumn("RMSE (m)", help="Raíz del error cuadrático medio en metros"),
                "R²": st.column_config.NumberColumn("R²", help="Coeficiente de determinación sobre días observados"),
                "MAE 1–7 d (m)": st.column_config.NumberColumn("MAE 1–7 d (m)", help="MAE en los primeros 7 días"),
                "MAE 8–14 d (m)": st.column_config.NumberColumn("MAE 8–14 d (m)", help="MAE en el tramo de largo plazo (días 8 a 14)"),
                "Brecha vs mejor": st.column_config.TextColumn("Brecha vs mejor", help="Diferencia de MAE respecto al modelo líder"),
            },
        )

    # Gráfica del evento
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

    # Boletín automático en formato tarjeta
    modelo_boletin = "Ensamble" if "Ensamble" in modelos_en_est else modelos_en_est[0]
    trayectoria_boletin = sub_preds[sub_preds["Modelo"] == modelo_boletin]
    historia_obs = sub_hist[sub_hist["Observado"]].sort_values("Fecha")
    if not historia_obs.empty and not trayectoria_boletin.empty:
        texto_boletin = redactar_boletin(
            nombre_legible,
            modelo_boletin,
            t0_timestamp,
            float(historia_obs["Nivel"].iloc[-1]),
            trayectoria_boletin[["Fecha", "Prediccion"]],
            UMBRALES_ALERTA.get(est_sim),
            mae_de_prueba(rango_sel, est_sim, modelo_boletin, int(trayectoria_boletin["Horizonte"].max())),
        )
        color_boletin = COLORES_MODELOS.get(modelo_boletin, "#0e7490")
        st.markdown(html_boletin_evento(texto_boletin, modelo_boletin, color_boletin), unsafe_allow_html=True)

    # Tabla comparativa diaria
    st.markdown(
        cabecera_seccion(
            "Comparativa diaria: nivel real vs. modelos seleccionados (m)",
            extra_html='<span class="pr-leyenda-largo"><span class="pr-leyenda-muestra"></span>Días 8–14 (largo plazo)</span>',
        ),
        unsafe_allow_html=True,
    )
    fechas_u = sub_preds.drop_duplicates("Horizonte").sort_values("Horizonte")
    df_comp_diaria = pd.DataFrame({
        "Día": fechas_u["Horizonte"].astype(int).values,
        "Fecha": pd.to_datetime(fechas_u["Fecha"]).dt.strftime("%d/%m/%Y").values,
        "Real (m)": fechas_u["Real"].values,
    })
    for m_nom in modelos_en_est:
        sub_m = sub_preds[sub_preds["Modelo"] == m_nom].sort_values("Horizonte")
        serie_m = sub_m.set_index("Horizonte")["Prediccion"].reindex(fechas_u["Horizonte"]).to_numpy()
        df_comp_diaria[m_nom] = serie_m

    formatos_diarios = {"Real (m)": lambda v: _formatear_decimal_pronostico(v, 3)}
    config_cols_diaria: dict[str, Any] = {
        "Día": st.column_config.NumberColumn("Día", width=54, pinned=True, help="Horizonte en días desde t₀"),
        "Fecha": st.column_config.TextColumn("Fecha", width=98, pinned=True),
        "Real (m)": st.column_config.NumberColumn("Real (m)", help="Nivel observado en la estación (m)"),
    }
    for m_nom in modelos_en_est:
        formatos_diarios[m_nom] = lambda v: _formatear_decimal_pronostico(v, 3)
        config_cols_diaria[m_nom] = st.column_config.NumberColumn(
            m_nom,
            help=f"Nivel pronosticado por {m_nom} (m)",
        )

    def _resaltar_largo_plazo(fila: pd.Series) -> list[str]:
        if fila["Día"] >= 8:
            return ["background-color: rgba(14, 116, 144, 0.10)" for _ in fila]
        return ["" for _ in fila]

    estilo_diario = (
        df_comp_diaria.style.format(formatos_diarios, na_rep="—")
        .apply(_resaltar_largo_plazo, axis=1)
    )
    st.dataframe(
        estilo_diario,
        width="stretch",
        height="content",
        hide_index=True,
        placeholder="—",
        column_config=config_cols_diaria,
    )


with pestana_backtest:
    st.markdown(ESTILO_CSS_PRONOSTICO, unsafe_allow_html=True)
    st.markdown('<div class="pr-zona-ancla"></div>', unsafe_allow_html=True)

    descripcion_rango_corta = RANGOS_ENTRENAMIENTO[rango_sel]["descripcion"].split(" (")[0]
    badge_rango = f'<span class="pr-badge-rango">Entrenamiento: <strong>{rango_sel}</strong> · {descripcion_rango_corta}</span>'
    st.markdown(
        encabezado_pestana(
            f"Pronóstico por día (1 a {HORIZONTE_MAXIMO} días)",
            "Elige una fecha de emisión t₀ y compara la trayectoria de cada modelo frente al nivel observado; "
            "la última fecha corresponde al pronóstico operativo.",
            extra_html=badge_rango,
        ),
        unsafe_allow_html=True,
    )

    simulacion = None
    if predicciones_rango.empty:
        st.warning(
            "El rango seleccionado todavía no tiene resultados. Pulsa **Entrenar con este rango** en la barra lateral "
            "o ejecuta `python main.py --rango " + rango_sel + "`."
        )
    else:
        modelos_disponibles = sorted(predicciones_rango["Modelo"].unique(), key=list(COLORES_MODELOS).index)
        modelos_default_inicio = [
            m for m in ["Ensamble", "RandomForest", "LightGBM", "XGBoost", "Ridge", "Persistencia"]
            if m in modelos_disponibles
        ]

        grupos_modelos = {
            "Líneas Base & Lineal": ["Persistencia", "Climatologia", "AnomaliaAmortiguada", "Ridge"],
            "Ensambles de Árboles": ["RandomForest", "XGBoost", "LightGBM"],
            "Estadísticos & Aditivos": ["SARIMAX", "Prophet"],
            "Deep Learning & FM": ["TimesFM", "LSTM", "CNN1D", "Transformer", "Ensamble"],
        }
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
                st.session_state[clave] = [m for m in st.session_state[clave] if m in opciones]

        total_activos_prev = sum(len(st.session_state.get(claves_grupos[n], [])) for n in opciones_grupos)

        with st.container(border=True, key="pr_panel_controles"):
            c_head, c_acc = st.columns([2.2, 1.35], vertical_alignment="center")
            with c_head:
                st.markdown(
                    '<div class="pr-controles-titulo">'
                    + titulo_seccion("Modelos a comparar")
                    + f'<span class="pr-contador-modelos">{total_activos_prev} / {len(modelos_disponibles)} activos</span>'
                    + "</div>",
                    unsafe_allow_html=True,
                )
            with c_acc:
                with st.container(key="pr_acciones_modelos"):
                    b1, b2, b3 = st.columns(3, gap="small")
                    b1.button(
                        "Todos",
                        on_click=_marcar_todos,
                        width="stretch",
                        key="btn_btest_all",
                        help="Seleccionar todos los modelos disponibles",
                    )
                    b2.button(
                        "Top",
                        on_click=_marcar_defecto,
                        width="stretch",
                        key="btn_btest_def",
                        help="Seleccionar los 6 modelos principales de referencia",
                    )
                    b3.button(
                        "Desmarcar",
                        on_click=_desmarcar_todos,
                        width="stretch",
                        key="btn_btest_clr",
                        help="Quitar todos los modelos seleccionados",
                    )

            with st.container(key="pr_fila_grupos"):
                cols_grupos = st.columns([1.48, 1.15, 0.85, 1.32], gap="small")
                for idx_g, (grupo_nombre, opciones_grupo) in enumerate(opciones_grupos.items()):
                    with cols_grupos[idx_g]:
                        with st.container(key=f"pr_grupo_{idx_g}"):
                            if opciones_grupo:
                                st.pills(
                                    grupo_nombre,
                                    opciones_grupo,
                                    selection_mode="multi",
                                    key=claves_grupos[grupo_nombre],
                                )

            st.markdown('<hr class="pr-separador">', unsafe_allow_html=True)

            emisiones = pd.DatetimeIndex(sorted(predicciones_rango["Emision"].unique()))
            with st.container(key="pr_fila_controles"):
                ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1.35, 1.15, 1.35, 1.15], gap="medium")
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
                    lookback_sel = st.select_slider(
                        "Historia previa (días)",
                        options=[30, 60, 90],
                        value=60,
                        key="ss_lookback",
                    )

        seleccionados = []
        for nombre in opciones_grupos:
            seleccionados.extend(st.session_state.get(claves_grupos[nombre], []))
        modelos_sel = [m for m in modelos_disponibles if m in seleccionados]
        if not modelos_sel:
            st.markdown(
                aviso_destacado(
                    "Ningún modelo seleccionado",
                    "Activa uno o más modelos en el panel superior o pulsa <strong>Top</strong> para cargar la selección recomendada.",
                    "#f59e0b",
                    resalto=True,
                ),
                unsafe_allow_html=True,
            )

        t0_timestamp = pd.Timestamp(fecha_origen_sel)
        if t0_timestamp not in emisiones:
            st.error("No hay pronósticos emitidos el " + t0_timestamp.strftime("%d/%m/%Y") + ".")
        elif modelos_sel:
            estaciones_a_simular = (
                sorted(predicciones_rango["Estacion"].unique())
                if estacion_btest == "Todas las estaciones"
                else [estacion_btest]
            )
            simulacion = armar_evento(
                predicciones_rango,
                niveles_datos,
                observados_datos,
                t0_timestamp,
                dias_sel,
                estaciones_a_simular,
                modelos_sel,
                lookback_sel,
            )
            info_temp = simulacion["temporada"]

    if simulacion is not None:
        df_preds = simulacion["predicciones"]
        df_hist = simulacion["historia"]
        df_gt = simulacion["ground_truth"]
        df_mets = simulacion["metricas"]
        modelos_evaluados = simulacion.get("modelos", [simulacion.get("modelo")])

        st.markdown(html_cabecera_resultados(t0_timestamp, modelos_evaluados), unsafe_allow_html=True)

        cuerpo_temporada = (
            f"<b>Descripción:</b> {info_temp['descripcion']} · <b>Mes:</b> {info_temp['mes']} · "
            f"<b>Día del año:</b> {info_temp['dia_del_anio']}"
        )
        st.markdown(
            aviso_destacado(
                f"Temporada hidrológica: {info_temp['nombre']}",
                cuerpo_temporada,
                info_temp["color"],
            ),
            unsafe_allow_html=True,
        )

        estaciones_simuladas = list(df_preds["Estacion"].unique())
        if len(estaciones_simuladas) > 1:
            etiquetas_sub = [NOMBRES_ESTACIONES.get(e, e) for e in estaciones_simuladas]
            sub_pestanas = st.tabs(etiquetas_sub)
            for sub_tab, est_sim in zip(sub_pestanas, estaciones_simuladas):
                with sub_tab:
                    renderizar_estacion_evento(
                        est_sim=est_sim,
                        sub_preds=df_preds[df_preds["Estacion"] == est_sim],
                        sub_hist=df_hist[df_hist["Estacion"] == est_sim],
                        sub_gt=df_gt[df_gt["Estacion"] == est_sim],
                        sub_mets=df_mets[df_mets["Estacion"] == est_sim],
                        t0_timestamp=t0_timestamp,
                        info_temp=info_temp,
                        rango_sel=rango_sel,
                    )
        else:
            est_sim = estaciones_simuladas[0]
            renderizar_estacion_evento(
                est_sim=est_sim,
                sub_preds=df_preds[df_preds["Estacion"] == est_sim],
                sub_hist=df_hist[df_hist["Estacion"] == est_sim],
                sub_gt=df_gt[df_gt["Estacion"] == est_sim],
                sub_mets=df_mets[df_mets["Estacion"] == est_sim],
                t0_timestamp=t0_timestamp,
                info_temp=info_temp,
                rango_sel=rango_sel,
            )


ESTILO_CSS_RANKING = """
<style>
.ranking-chips-barra {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: flex-end;
    gap: 0.45rem;
    min-height: 40px;
}
.ranking-chips-barra .chip {
    padding: 0.42rem 0.8rem;
    border: 1px solid var(--c-borde);
    background: var(--c-superficie);
    box-shadow: var(--sombra-1);
    font-size: 0.79rem;
    line-height: 1.35;
}
.ranking-chips-barra .chip-etiqueta {
    color: var(--c-texto-2);
}
.ranking-chips-barra .chip-valor {
    color: var(--c-texto);
    font-weight: 700;
}
.ranking-podio-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.15rem 0 0.75rem 0;
    align-items: stretch;
}
.ranking-podio-card {
    display: flex;
    flex-direction: column;
    min-width: 0;
    padding: 0.95rem 1.1rem;
    border: 1px solid var(--c-borde);
    border-top: 3px solid var(--acento-modelo, var(--c-acento));
    border-radius: var(--radio-md);
    background: var(--c-superficie);
    box-shadow: var(--sombra-1);
    transition: transform var(--dur-rapida) var(--curva), box-shadow var(--dur-rapida) var(--curva);
    animation: aparecer var(--dur-media) var(--curva) backwards;
}
.ranking-podio-card:nth-child(2) {
    animation-delay: 50ms;
}
.ranking-podio-card:nth-child(3) {
    animation-delay: 100ms;
}
.ranking-podio-card:hover {
    transform: translateY(-1px);
    box-shadow: var(--sombra-2);
}
.ranking-podio-card--primero {
    border-color: color-mix(in srgb, var(--c-resalto) 48%, var(--c-borde));
    border-top: 3px solid var(--c-resalto);
    background: color-mix(in srgb, var(--c-resalto) 8%, var(--c-superficie));
    box-shadow: 0 4px 14px rgba(245, 158, 11, 0.11), var(--sombra-1);
}
.ranking-podio-encabezado {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.55rem;
}
.ranking-podio-pos {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.14rem 0.6rem;
    border-radius: 9999px;
    background: var(--c-superficie-2);
    color: var(--c-texto-2);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    white-space: nowrap;
}
.ranking-podio-card--primero .ranking-podio-pos {
    border: 1px solid color-mix(in srgb, var(--c-resalto) 42%, var(--c-borde));
    background: color-mix(in srgb, var(--c-resalto) 20%, var(--c-superficie));
    color: var(--c-resalto-texto);
}
.ranking-podio-brecha {
    color: var(--c-texto-3);
    font-size: 0.74rem;
    font-weight: 500;
    white-space: nowrap;
}
.ranking-podio-modelo {
    display: flex;
    align-items: center;
    gap: 0.48rem;
    color: var(--c-texto);
    font-size: 1.06rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    line-height: 1.25;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.ranking-podio-punto {
    flex: none;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: var(--acento-modelo, var(--c-acento));
}
.ranking-podio-mae-fila {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.45rem;
    margin: 0.45rem 0 0.7rem 0;
}
.ranking-podio-mae {
    color: var(--c-texto);
    font-size: 1.62rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.15;
    white-space: nowrap;
}
.ranking-podio-mae-etiqueta {
    margin-left: 0.3rem;
    color: var(--c-texto-3);
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.ranking-podio-mejora {
    padding: 0.16rem 0.55rem;
    border-radius: 9999px;
    background: var(--c-acento-suave);
    color: var(--c-acento-hover);
    font-size: 0.75rem;
    font-weight: 600;
    white-space: nowrap;
}
.ranking-podio-mejora--neutro {
    background: var(--c-superficie-2);
    color: var(--c-texto-2);
}
.ranking-podio-pie {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.35rem;
    margin-top: auto;
    padding-top: 0.55rem;
    border-top: 1px solid color-mix(in srgb, var(--c-borde) 70%, transparent);
    color: var(--c-texto-2);
    font-size: 0.77rem;
    line-height: 1.3;
}
@media (max-width: 960px) {
    .ranking-chips-barra {
        justify-content: flex-start;
    }
    .ranking-podio-grid {
        grid-template-columns: 1fr;
    }
}
</style>
"""


def entero_es(valor: int) -> str:
    """Formatea un entero con punto como separador de miles para la interfaz en español."""
    return f"{int(valor):,}".replace(",", ".")


def contar_dias_evaluados_ranking(
    predicciones: pd.DataFrame,
    observados: pd.DataFrame,
    inicio_prueba: pd.Timestamp,
    estacion: str,
    horizonte: int | None,
) -> int:
    """Cuenta los días observados evaluados en la prueba para la estación y el horizonte elegidos."""
    if not predicciones.empty and "Estacion" in predicciones.columns:
        sub = predicciones[(predicciones["Estacion"] == estacion) & predicciones["Observado"]]
        if horizonte is not None:
            sub = sub[sub["Horizonte"] == horizonte]
        if not sub.empty:
            return int(sub["Fecha"].nunique())
    if estacion in observados.columns:
        return int(observados.loc[inicio_prueba:, estacion].sum())
    return 0


def construir_html_podio_ranking(ranking: pd.DataFrame, persistencia_mae_cm: float | None) -> str:
    """Construye el podio de los 3 mejores modelos con tarjetas de igual altura y el 1.º resaltado en ámbar."""
    top_modelos = ranking.head(3)
    tarjetas = []
    for _, fila in top_modelos.iterrows():
        posicion = int(fila["Posicion"])
        modelo = str(fila["Modelo"])
        color_modelo = COLORES_MODELOS.get(modelo, "#0e7490")
        mae_cm = 100.0 * float(fila["MAE"])
        rmse_cm = 100.0 * float(fila["RMSE"])
        nse = float(fila["NSE"])
        mejora = float(fila["Mejora"])
        brecha_cm = float(fila["Brecha_cm"])

        es_primero = posicion == 1
        clase_card = "ranking-podio-card ranking-podio-card--primero" if es_primero else "ranking-podio-card"
        etiqueta_pos = "1.º · Mejor modelo" if es_primero else f"{posicion}.º puesto"
        if es_primero:
            texto_brecha = (
                f"Persistencia: {numero(persistencia_mae_cm, 1)} cm"
                if persistencia_mae_cm is not None
                else "Líder del ranking"
            )
        else:
            texto_brecha = f"+{numero(brecha_cm, 1)} cm vs 1.º"

        if mejora > 0:
            texto_mejora = f"▼ {numero(mejora, 1)} % vs persistencia"
            clase_mejora = "ranking-podio-mejora"
        else:
            texto_mejora = f"{numero(mejora, 1)} % vs persistencia"
            clase_mejora = "ranking-podio-mejora ranking-podio-mejora--neutro"

        tarjetas.append(
            f'<div class="{clase_card}" style="--acento-modelo: {color_modelo}">'
            '<div class="ranking-podio-encabezado">'
            f'<span class="ranking-podio-pos">{etiqueta_pos}</span>'
            f'<span class="ranking-podio-brecha">{texto_brecha}</span>'
            "</div>"
            '<div class="ranking-podio-modelo">'
            '<span class="ranking-podio-punto"></span>'
            f"<span>{modelo}</span>"
            "</div>"
            '<div class="ranking-podio-mae-fila">'
            f'<div><span class="ranking-podio-mae">{numero(mae_cm, 1)} cm</span>'
            '<span class="ranking-podio-mae-etiqueta">MAE</span></div>'
            f'<span class="{clase_mejora}">{texto_mejora}</span>'
            "</div>"
            '<div class="ranking-podio-pie">'
            f"<span>RMSE <b>{numero(rmse_cm, 1)} cm</b></span>"
            f"<span>NSE <b>{numero(nse, 3)}</b></span>"
            "</div>"
            "</div>"
        )

    num_cols = max(1, len(tarjetas))
    estilo_grid = f' style="grid-template-columns: repeat({num_cols}, minmax(0, 1fr))"' if num_cols < 3 else ""
    return f'<div class="ranking-podio-grid"{estilo_grid}>' + "".join(tarjetas) + "</div>"


def construir_grafica_barras_mae(ranking: pd.DataFrame, titulo: str, altura: int) -> go.Figure:
    """Gráfica de barras horizontales del MAE (cm) ordenada, con el mejor en teal y persistencia en gris."""
    modelos = ranking["Modelo"].tolist()
    valores_cm = (100.0 * ranking["MAE"]).tolist()
    mejoras = ranking["Mejora"].tolist()
    colores_barras = []
    for idx, modelo in enumerate(modelos):
        if idx == 0:
            colores_barras.append("#0e7490")
        elif modelo == "Persistencia":
            colores_barras.append("#64748b")
        else:
            colores_barras.append("#7aa3b8")

    etiquetas = [f" {numero(val, 1)}" for val in valores_cm]
    hover_textos = [
        f"<b>{mod}</b><br>MAE: {numero(val, 1)} cm<br>Mejora vs persistencia: {numero(mej, 1)} %"
        for mod, val, mej in zip(modelos, valores_cm, mejoras)
    ]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=valores_cm,
        y=modelos,
        orientation="h",
        marker=dict(color=colores_barras, line=dict(width=0)),
        text=etiquetas,
        textposition="outside",
        textfont=dict(family=FUENTE_GRAFICA, size=10.5, color=COLOR_EJE),
        hovertext=hover_textos,
        hoverinfo="text",
        cliponaxis=False,
    ))

    estilo_grafica(fig, titulo, eje_y="", altura=altura)
    max_val = max(valores_cm) if valores_cm else 10.0
    fig.update_layout(
        showlegend=False,
        hovermode="closest",
        bargap=0.28,
        title=dict(text=titulo, x=0.04, xanchor="left", y=0.96, yanchor="top"),
        margin=dict(l=14, r=20, t=58, b=40),
        xaxis=dict(
            title=dict(text="MAE (cm)", font=dict(size=12, color=COLOR_EJE)),
            range=[0, max_val * 1.26],
            showgrid=True,
            gridcolor=COLOR_REJILLA,
            zeroline=True,
            zerolinecolor=COLOR_REJILLA,
        ),
        yaxis=dict(
            autorange="reversed",
            showgrid=False,
            automargin=True,
            tickfont=dict(size=11, color=COLOR_TEXTO_GRAFICA),
        ),
    )
    return fig


def construir_grafica_error_horizonte(
    metricas_rango: pd.DataFrame,
    ranking: pd.DataFrame,
    estacion: str,
    horizonte_sel: int | None,
) -> go.Figure:
    """Gráfica a ancho completo de la evolución del MAE (cm) por día de anticipación."""
    fig = go.Figure()
    modelos_grafica = list(ranking["Modelo"].head(6))
    if "Persistencia" in ranking["Modelo"].values and "Persistencia" not in modelos_grafica:
        modelos_grafica.append("Persistencia")

    max_y_cm = 0.0
    for modelo in modelos_grafica:
        curva = metricas_rango[
            (metricas_rango["Estacion"] == estacion) & (metricas_rango["Modelo"] == modelo)
        ].sort_values("Horizonte")
        y_cm = 100.0 * curva["MAE"]
        if not y_cm.empty:
            max_y_cm = max(max_y_cm, float(y_cm.max()))
        es_persistencia = modelo == "Persistencia"
        fig.add_trace(go.Scatter(
            x=curva["Horizonte"],
            y=y_cm,
            name=modelo,
            mode="lines+markers",
            line=dict(
                color=COLORES_MODELOS.get(modelo, "#475569"),
                width=2.2 if es_persistencia else 2.6,
                dash="dot" if es_persistencia else "solid",
            ),
            marker=dict(size=5 if es_persistencia else 6),
            customdata=[numero(float(v), 1) for v in y_cm],
            hovertemplate="%{customdata} cm<extra>" + modelo + "</extra>",
        ))

    if horizonte_sel is not None:
        hacia_izquierda = horizonte_sel >= HORIZONTE_MAXIMO - 2
        fig.add_vline(
            x=horizonte_sel,
            line=dict(color="#f59e0b", width=1.6, dash="dash"),
        )
        fig.add_annotation(
            x=horizonte_sel,
            xref="x",
            y=0.98,
            yref="paper",
            text=f"h = {horizonte_sel} " + ("día" if horizonte_sel == 1 else "días"),
            showarrow=False,
            xanchor="right" if hacia_izquierda else "left",
            yanchor="top",
            xshift=-6 if hacia_izquierda else 6,
            font=dict(size=11, color="#78350f"),
            bgcolor="rgba(246, 249, 251, 0.94)",
            bordercolor="rgba(245, 158, 11, 0.35)",
            borderwidth=1,
            borderpad=3,
        )

    nombre_est = NOMBRES_ESTACIONES.get(estacion, estacion)
    estilo_grafica(
        fig,
        f"Error por horizonte en {nombre_est}: los 6 mejores modelos y la persistencia",
        "MAE (cm)",
        altura=400,
    )
    rango_y = dict(range=[0, max_y_cm * 1.16]) if max_y_cm > 0 else {}
    fig.update_layout(
        margin=dict(l=20, r=22, t=88, b=44),
        yaxis=dict(automargin=True, **rango_y),
    )
    fig.update_xaxes(
        title=dict(text="Días de anticipación", font=dict(size=12, color=COLOR_EJE)),
        dtick=1,
        range=[0.7, HORIZONTE_MAXIMO + 0.3],
    )
    return fig


def construir_grafica_dumbbell_rangos(
    comparacion: pd.DataFrame,
    rango_actual: str,
    otro_rango: str,
    titulo: str,
    altura: int,
) -> go.Figure:
    """Gráfica tipo dumbbell con el MAE (cm) de ambos rangos por modelo unidos por segmento."""
    fig = go.Figure()
    modelos = comparacion["Modelo"].tolist()
    mae_a = (100.0 * comparacion["MAE_a"]).tolist()
    mae_b = (100.0 * comparacion["MAE_b"]).tolist()
    difs = [a - b for a, b in zip(mae_a, mae_b)]

    for mod, val_a, val_b, dif in zip(modelos, mae_a, mae_b, difs):
        if dif < -0.05:
            color_linea = "#0e7490"
        elif dif > 0.05:
            color_linea = "#f59e0b"
        else:
            color_linea = "#94a3b8"
        fig.add_trace(go.Scatter(
            x=[val_a, val_b],
            y=[mod, mod],
            mode="lines",
            line=dict(color=color_linea, width=2.8),
            hoverinfo="skip",
            showlegend=False,
        ))

    def _etiqueta_rango_corta(clave_rango: str) -> str:
        periodo = RANGOS_ENTRENAMIENTO[clave_rango]["descripcion"].split(" (")[0]
        partes = periodo.split("-")
        if len(partes) == 2 and len(partes[1]) == 4:
            periodo = f"{partes[0]}–{partes[1][2:]}"
        return f"{clave_rango.capitalize()} ({periodo})"

    etiqueta_a = _etiqueta_rango_corta(rango_actual)
    etiqueta_b = _etiqueta_rango_corta(otro_rango)

    hover_a = [
        f"<b>{mod}</b><br>{rango_actual.capitalize()}: {numero(a, 1)} cm<br>"
        f"{otro_rango.capitalize()}: {numero(b, 1)} cm<br>"
        f"Diferencia: {('+' if d > 0 else '')}{numero(d, 1)} cm"
        for mod, a, b, d in zip(modelos, mae_a, mae_b, difs)
    ]
    hover_b = [
        f"<b>{mod}</b><br>{otro_rango.capitalize()}: {numero(b, 1)} cm<br>"
        f"{rango_actual.capitalize()}: {numero(a, 1)} cm<br>"
        f"Diferencia: {('+' if d > 0 else '')}{numero(d, 1)} cm"
        for mod, a, b, d in zip(modelos, mae_a, mae_b, difs)
    ]

    fig.add_trace(go.Scatter(
        x=mae_b,
        y=modelos,
        name=etiqueta_b,
        mode="markers",
        marker=dict(size=10, color="#f59e0b", line=dict(color=COLOR_FONDO_GRAFICA, width=1.6)),
        hovertext=hover_b,
        hoverinfo="text",
    ))
    fig.add_trace(go.Scatter(
        x=mae_a,
        y=modelos,
        name=etiqueta_a,
        mode="markers",
        marker=dict(size=10, color="#0e7490", line=dict(color=COLOR_FONDO_GRAFICA, width=1.6)),
        hovertext=hover_a,
        hoverinfo="text",
    ))

    estilo_grafica(fig, titulo, eje_y="", altura=altura)
    max_val = max(mae_a + mae_b) if (mae_a or mae_b) else 10.0
    fig.update_layout(
        hovermode="closest",
        title=dict(text=titulo, x=0.03, xanchor="left", y=0.96, yanchor="top"),
        margin=dict(l=14, r=20, t=88, b=40),
        legend=dict(
            orientation="h",
            x=0.025,
            xref="container",
            xanchor="left",
            y=0.905,
            yref="container",
            yanchor="top",
            entrywidth=128,
            entrywidthmode="pixels",
            font=dict(size=10.5, color=COLOR_EJE),
        ),
        xaxis=dict(
            title=dict(text="MAE (cm)", font=dict(size=12, color=COLOR_EJE)),
            range=[0, max_val * 1.12],
            showgrid=True,
            gridcolor=COLOR_REJILLA,
            zeroline=True,
            zerolinecolor=COLOR_REJILLA,
        ),
        yaxis=dict(
            autorange="reversed",
            showgrid=True,
            gridcolor="rgba(12, 45, 72, 0.05)",
            automargin=True,
            tickfont=dict(size=11, color=COLOR_TEXTO_GRAFICA),
        ),
    )
    return fig


def formato_diferencia_cm(valor: float) -> str:
    """Formatea una diferencia en cm con signo explícito y coma decimal."""
    if abs(valor) < 0.05:
        return "0,0"
    signo = "+" if valor > 0 else "-"
    return f"{signo}{numero(abs(valor), 1)}"


def estilo_celda_diferencia(valor: float) -> str:
    """Colorea sutilmente la diferencia de MAE: teal si mejora el rango activo, ámbar si empeora."""
    if valor < -0.05:
        return "color: #0e7490; font-weight: 600;"
    if valor > 0.05:
        return "color: #b45309; font-weight: 600;"
    return "color: #4d6478;"


with pestana_ranking:
    st.markdown(ESTILO_CSS_RANKING, unsafe_allow_html=True)
    descripcion_rango_rank = RANGOS_ENTRENAMIENTO[rango_sel]["descripcion"].split(" (")[0]
    badge_rango_rank = (
        f'<span class="pr-badge-rango">Entrenamiento: <strong>{rango_sel}</strong> · {descripcion_rango_rank}</span>'
    )
    st.markdown(
        encabezado_pestana(
            "Ranking de modelos",
            "Error de cada modelo sobre toda la prueba (2020 a feb 2025), calculado solo con días observados.",
            extra_html=badge_rango_rank,
        ),
        unsafe_allow_html=True,
    )
    archivo_metricas = CARPETA_BASE_SALIDA / rango_sel / "metrics.json"
    metricas_rango = obtener_metricas(rango_sel, archivo_metricas.stat().st_mtime if archivo_metricas.exists() else 0.0)
    if metricas_rango.empty:
        st.warning("El rango seleccionado todavía no tiene resultados. Pulsa **Entrenar con este rango** en la barra lateral.")
    else:
        col_est, col_hor, col_chips = st.columns([1.15, 1.15, 2.7], vertical_alignment="bottom")
        with col_est:
            estacion_rank = st.selectbox(
                "Estación",
                sorted(metricas_rango["Estacion"].unique()),
                format_func=lambda e: NOMBRES_ESTACIONES.get(e, e),
                key="sb_rank_estacion",
            )
        with col_hor:
            opciones_horizonte = ["Promedio de 1 a " + str(HORIZONTE_MAXIMO)] + list(range(1, HORIZONTE_MAXIMO + 1))
            horizonte_rank = st.selectbox(
                "Horizonte del pronóstico",
                opciones_horizonte,
                index=HORIZONTE_MAXIMO,
                format_func=lambda h: h if isinstance(h, str) else str(h) + (" día" if h == 1 else " días"),
                key="sb_rank_horizonte",
            )

        horizonte_calculo = None if isinstance(horizonte_rank, str) else horizonte_rank
        ranking = armar_ranking(metricas_rango, estacion_rank, horizonte_calculo)
        persistencia_df = ranking[ranking["Modelo"] == "Persistencia"]
        persistencia_mae_cm = 100.0 * float(persistencia_df.iloc[0]["MAE"]) if not persistencia_df.empty else None
        dias_evaluados = contar_dias_evaluados_ranking(
            predicciones_rango, observados_datos, inicio_prueba_calc, estacion_rank, horizonte_calculo,
        )

        chips_ranking = [
            chip_estado("Modelos", str(len(ranking))),
            chip_estado("Días evaluados", entero_es(dias_evaluados)),
        ]
        if persistencia_mae_cm is not None:
            chips_ranking.append(chip_estado("Persistencia", f"{numero(persistencia_mae_cm, 1)} cm"))
        with col_chips:
            st.markdown('<div class="ranking-chips-barra">' + "".join(chips_ranking) + "</div>", unsafe_allow_html=True)

        st.markdown(cabecera_seccion("Podio de precisión", resalto=True), unsafe_allow_html=True)
        st.markdown(construir_html_podio_ranking(ranking, persistencia_mae_cm), unsafe_allow_html=True)

        etiqueta_horizonte = (
            "promedio 1–" + str(HORIZONTE_MAXIMO) + " días"
            if horizonte_calculo is None
            else str(horizonte_calculo) + (" día" if horizonte_calculo == 1 else " días")
        )
        st.markdown(cabecera_seccion("Clasificación completa y MAE por modelo"), unsafe_allow_html=True)
        altura_tabla = 35 * len(ranking) + 38
        altura_barras = altura_tabla

        col_tabla_rank, col_barras_rank = st.columns([1.78, 1.0], gap="medium")
        with col_tabla_rank:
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
                height=altura_tabla,
                hide_index=True,
                column_config={
                    "Posición": st.column_config.NumberColumn("#", format="%d", width=32),
                    "Modelo": st.column_config.TextColumn("Modelo", width=148),
                    "MAE (cm)": st.column_config.NumberColumn("MAE (cm)", format="%.1f", width=72),
                    "RMSE (cm)": st.column_config.NumberColumn("RMSE (cm)", format="%.1f", width=78),
                    "NSE": st.column_config.NumberColumn("NSE", format="%.3f", width=54),
                    "Mejora vs persistencia (%)": st.column_config.ProgressColumn(
                        "Mejora (%)", min_value=0, max_value=100, format="%.0f", width=84,
                    ),
                    "Brecha vs el mejor (cm)": st.column_config.NumberColumn("Brecha", format="%+.1f", width=62),
                },
            )
        with col_barras_rank:
            titulo_barras = f"MAE por modelo ({etiqueta_horizonte})"
            fig_barras = construir_grafica_barras_mae(ranking, titulo_barras, altura=altura_barras)
            st.plotly_chart(fig_barras, width="stretch", config=CONFIG_PLOTLY)

        st.markdown(cabecera_seccion("Evolución del error por horizonte"), unsafe_allow_html=True)
        fig_ranking = construir_grafica_error_horizonte(metricas_rango, ranking, estacion_rank, horizonte_calculo)
        st.plotly_chart(fig_ranking, width="stretch", config=CONFIG_PLOTLY)

        st.markdown(cabecera_seccion("Comparación de los dos rangos de entrenamiento"), unsafe_allow_html=True)
        otro_rango = [r for r in RANGOS_ENTRENAMIENTO if r != rango_sel][0]
        archivo_otro = CARPETA_BASE_SALIDA / otro_rango / "metrics.json"
        metricas_otro = obtener_metricas(otro_rango, archivo_otro.stat().st_mtime if archivo_otro.exists() else 0.0)
        if metricas_otro.empty:
            st.info("El rango " + otro_rango + " todavía no tiene resultados para comparar.")
        else:
            ranking_otro = armar_ranking(metricas_otro, estacion_rank, horizonte_calculo)
            comparacion = ranking.merge(ranking_otro, on="Modelo", suffixes=("_a", "_b"))
            altura_tabla_comp = 35 * len(comparacion) + 38
            altura_dumbbell = altura_tabla_comp

            col_dumb, col_comp_tab = st.columns([1.0, 1.04], gap="medium")
            with col_dumb:
                titulo_dumb = f"MAE por rango: {rango_sel} vs {otro_rango} ({etiqueta_horizonte})"
                fig_dumb = construir_grafica_dumbbell_rangos(
                    comparacion, rango_sel, otro_rango, titulo_dumb, altura=altura_dumbbell,
                )
                st.plotly_chart(fig_dumb, width="stretch", config=CONFIG_PLOTLY)
            with col_comp_tab:
                col_mae_a = rango_sel.capitalize() + " (cm)"
                col_mae_b = otro_rango.capitalize() + " (cm)"
                tabla_comparacion = pd.DataFrame({
                    "Modelo": comparacion["Modelo"],
                    col_mae_a: 100.0 * comparacion["MAE_a"],
                    col_mae_b: 100.0 * comparacion["MAE_b"],
                    "Dif. (cm)": 100.0 * (comparacion["MAE_a"] - comparacion["MAE_b"]),
                })
                estilo_comp = (
                    tabla_comparacion.style
                    .format({
                        col_mae_a: lambda v: numero(float(v), 1),
                        col_mae_b: lambda v: numero(float(v), 1),
                        "Dif. (cm)": lambda v: formato_diferencia_cm(float(v)),
                    })
                    .map(estilo_celda_diferencia, subset=["Dif. (cm)"])
                )
                st.dataframe(
                    estilo_comp,
                    width="stretch",
                    height=altura_tabla_comp,
                    hide_index=True,
                    column_config={
                        "Modelo": st.column_config.Column("Modelo", width=148),
                        col_mae_a: st.column_config.Column(col_mae_a, width=94),
                        col_mae_b: st.column_config.Column(col_mae_b, width=94),
                        "Dif. (cm)": st.column_config.Column("Dif. (cm)", width=68),
                    },
                )

            mejoran_actual = int((100.0 * (comparacion["MAE_a"] - comparacion["MAE_b"]) < -0.05).sum())
            st.caption(
                f"Una diferencia negativa indica menor error con el rango **{rango_sel}** que con **{otro_rango}** "
                f"({mejoran_actual} de {len(comparacion)} modelos mejoran con {rango_sel} en este horizonte)."
            )
