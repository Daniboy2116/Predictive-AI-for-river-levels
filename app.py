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
.stApp {
    background: #ffffff;
    color: #0f172a;
}
section[data-testid="stSidebar"] {
    background: #f8fafc;
    border-right: 1px solid #e2e8f0;
}
.header-container {
    padding: 1.3rem 1.6rem;
    border-radius: 16px;
    background: linear-gradient(135deg, #f0f9ff 0%, #f8fafc 100%);
    border: 1px solid #bae6fd;
    margin-bottom: 1.5rem;
}
.header-container h1 {
    font-size: 2.1rem;
    font-weight: 800;
    margin: 0;
    background: linear-gradient(90deg, #0369a1, #4f46e5, #047857);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.header-container p {
    color: #475569;
    margin: 0.3rem 0 0 0;
    font-size: 0.95rem;
}
.geo-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
}
.geo-card h4 {
    margin: 0 0 0.3rem 0;
    color: #0369a1;
    font-size: 1.05rem;
}
.geo-card p {
    margin: 0;
    color: #334155;
    font-size: 0.88rem;
}
.badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 9999px;
    font-size: 0.75rem;
    font-weight: 600;
    background: #e0f2fe;
    color: #0369a1;
    border: 1px solid #bae6fd;
    margin-bottom: 0.4rem;
}
.season-card {
    padding: 1rem 1.2rem;
    border-radius: 14px;
    margin-bottom: 1rem;
    border: 1px solid #e2e8f0;
}
.metric-box {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 0.75rem 0.6rem;
    text-align: center;
    min-width: 0;
    overflow: visible;
}
.model-label {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 5px solid #0284c7;
    border-radius: 10px;
    padding: 0.65rem 0.9rem;
    margin-bottom: 0.8rem;
    color: #0f172a;
    font-size: 1rem;
    font-weight: 700;
    line-height: 1.35;
    overflow-wrap: anywhere;
}
.metric-box h3 {
    margin: 0;
    font-size: 1.35rem;
    font-weight: 700;
    color: #0369a1;
    white-space: nowrap;
}
.metric-box p {
    margin: 0.25rem 0 0 0;
    color: #475569;
    font-size: 0.82rem;
    line-height: 1.25;
    word-wrap: break-word;
}
</style>
"""


def estilo_grafica(fig: go.Figure, titulo: str, eje_y: str = "Nivel (m)", altura: int = 520) -> None:
    fig.update_layout(
        template="plotly_white",
        height=altura,
        hovermode="x unified",
        hoverlabel=dict(
            namelength=-1,
            bgcolor="rgba(255, 255, 255, 0.97)",
            bordercolor="rgba(2, 132, 199, 0.5)",
            font=dict(size=12, color="#0f172a"),
        ),
        title=dict(text=titulo, x=0.01, y=0.98, yanchor="top", font=dict(size=16, color="#0f172a")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        yaxis=dict(title=eje_y, gridcolor="rgba(15,23,42,0.08)"),
        xaxis=dict(gridcolor="rgba(15,23,42,0.08)"),
        legend=dict(
            orientation="h",
            x=0.01,
            y=1.0,
            yanchor="bottom",
            font=dict(size=12, color="#475569"),
        ),
        margin=dict(l=20, r=20, t=115, b=20),  # espacio para el título y una leyenda de hasta dos filas
    )


def etiquetar(fig: go.Figure, x, texto: str, color: str, fila: int = 0, anclaje: str = "right") -> None:
    """Etiqueta dentro de la gráfica con fondo blanco; cada fila usa una altura distinta para que no se superpongan."""
    fig.add_annotation(
        x=x, xref="x", y=0.98 - 0.075 * fila, yref="paper", text=texto, showarrow=False,
        xanchor=anclaje, yanchor="top", font=dict(size=11, color=color),
        bgcolor="rgba(255,255,255,0.88)", borderpad=2,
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
                line=dict(color="#ef4444", dash="dash", width=1.8),
                annotation_text=f"Cota de alerta: {umbral:.1f} m",
                annotation_position="bottom left",
                annotation_font=dict(color="#ef4444", size=11),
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
    fig.add_vline(x=inicio_prueba, line=dict(color="#ef4444", width=2, dash="dash"))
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
    fig.update_layout(xaxis=dict(rangeslider=dict(visible=True, thickness=0.06)))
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
            line=dict(color="#0f172a", width=4.5, dash="dashdot"),
            marker=dict(size=9, symbol="diamond", color="#0f172a", line=dict(color="#ffffff", width=2)),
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
    etiquetar(fig, t14, "Días 8 a 14 (largo plazo)", "#0284c7", fila=1, anclaje="right")

    if nombre_est in UMBRALES_ALERTA:
        umbral = UMBRALES_ALERTA[nombre_est]
        fig.add_hline(
            y=umbral,
            line=dict(color="#ef4444", dash="dash", width=1.5),
            annotation_text=f"Alerta: {umbral:.1f} m",
            annotation_position="bottom right",
            annotation_font=dict(color="#ef4444", size=11),
        )

    if not es_multimodelo:
        titulo = f"Simulación Histórica: {modelos_lista[0]} en {NOMBRES_ESTACIONES.get(nombre_est, nombre_est)} (t₀ = {t0_dt.strftime('%d/%m/%Y')})"
    else:
        titulo = f"Comparativa Multimodelo ({len(modelos_lista)} modelos) en {NOMBRES_ESTACIONES.get(nombre_est, nombre_est)} (t₀ = {t0_dt.strftime('%d/%m/%Y')})"

    estilo_grafica(fig, titulo, "Nivel (m)", altura=500)
    return fig


def construir_mapa_cuenca() -> go.Figure:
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
        textfont=dict(size=12, color="#0f172a"),
        hovertext=textos,
        hoverinfo="text",
        marker=dict(
            size=tamanos,
            color=colores_marcadores,
            symbol=simbolos,
            line=dict(width=2, color="#ffffff"),
        ),
        name="Estaciones de Monitoreo",
    ))

    fig.update_layout(
        template="plotly_white",
        height=540,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        geo=dict(
            scope="south america",
            center=dict(lat=7.0, lon=-65.0),
            projection_scale=6.5,
            showland=True,
            landcolor="#f1f5f9",
            showocean=True,
            oceancolor="#e0f2fe",
            showrivers=True,
            rivercolor="#0ea5e9",
            showlakes=True,
            lakecolor="#e0f2fe",
            showcountries=True,
            countrycolor="#64748b",
            countrywidth=1,
            subunitcolor="#475569",
        ),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
    )
    return fig


st.set_page_config(page_title="Nivel del Orinoco - Pronósticos", layout="wide")
st.markdown(ESTILO_CSS, unsafe_allow_html=True)

st.markdown("""
<div class="header-container">
    <h1>Sistema de Predicción de Niveles del Río Orinoco</h1>
    <p>Visualización histórica y pronóstico por día de 1 a 14 días</p>
</div>
""", unsafe_allow_html=True)

opciones_estacion = ["Todas las estaciones"] + ESTACIONES

with st.sidebar:
    st.markdown("### Rango de entrenamiento")
    rango_sel = st.radio(
        "Datos con los que se entrenan los modelos",
        list(RANGOS_ENTRENAMIENTO),
        format_func=lambda r: r.capitalize() + ": " + RANGOS_ENTRENAMIENTO[r]["descripcion"],
        help="El rango completo dio menor error en la prueba (2020-2025) que usar solo 2009-2025.",
    )

niveles_datos, observados_datos = obtener_datos_hidrologicos(RANGOS_ENTRENAMIENTO[rango_sel]["inicio"])

# Partición cronológica por años: train hasta FECHA_FIN_TRAIN, validación hasta FECHA_FIN_VAL y prueba el resto.
inicio_train = niveles_datos.index.min()
fin_train = pd.Timestamp(FECHA_FIN_TRAIN)
inicio_validacion_calc = fin_train + pd.Timedelta(days=1)
inicio_prueba_calc = pd.Timestamp(FECHA_FIN_VAL) + pd.Timedelta(days=1)
fin_prueba_calc = niveles_datos.index.max()

with st.sidebar:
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

    st.markdown("---")
    st.markdown("### Visualización Histórica")
    seleccion_estacion = st.selectbox(
        "Estación hidrológica",
        opciones_estacion,
        format_func=lambda e: "Todas las estaciones" if e == "Todas las estaciones" else NOMBRES_ESTACIONES.get(e, e),
    )

    st.markdown("---")
    st.markdown("### Partición del Dataset")
    st.markdown(f"**Entrenamiento:** `{inicio_train.strftime('%d/%m/%Y')} a {fin_train.strftime('%d/%m/%Y')}`")
    st.markdown(f"**Validación:** `{inicio_validacion_calc.strftime('%d/%m/%Y')} a {(inicio_prueba_calc - pd.Timedelta(days=1)).strftime('%d/%m/%Y')}`")
    st.markdown(f"**Prueba:** `{inicio_prueba_calc.strftime('%d/%m/%Y')} a {fin_prueba_calc.strftime('%d/%m/%Y')}`")

    st.markdown("---")
    st.markdown("### Garantía Metodológica")
    st.caption("Cero fuga de información (*No Data Leakage*): climatología y escaladores se ajustan solo con entrenamiento y la prueba se evalúa únicamente sobre días observados.")

    st.markdown("---")
    if st.button("Actualizar Datos / Caché", width="stretch"):
        st.cache_data.clear()
        st.rerun()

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
    st.plotly_chart(fig_hist, width="stretch")

    st.markdown("#### Resumen Estadístico del Período de Entrenamiento")
    if seleccion_estacion == "Todas las estaciones":
        cols = st.columns(len(ESTACIONES))
        for idx, est in enumerate(ESTACIONES):
            s_train = niveles_datos.loc[niveles_datos.index < inicio_validacion_calc, est]
            s_train_obs = s_train[observados_datos.loc[niveles_datos.index < inicio_validacion_calc, est]]
            pct_obs = (len(s_train_obs) / len(s_train) * 100) if len(s_train) > 0 else 0
            with cols[idx]:
                st.markdown(f"""
                <div class="metric-box">
                    <p style="font-weight: 700; color: #0f172a; font-size: 0.95rem;">{NOMBRES_ESTACIONES.get(est, est)}</p>
                    <h3 style="color: {COLORES_ESTACIONES.get(est, '#0284c7')};">{s_train_obs.mean():.2f} m</h3>
                    <p>Media Train (Máx: {s_train_obs.max():.2f} m)</p>
                    <p style="color: #64748b; font-size: 0.75rem;">Cobertura obs: {pct_obs:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
    else:
        s_train = niveles_datos.loc[niveles_datos.index < inicio_validacion_calc, seleccion_estacion]
        s_train_obs = s_train[observados_datos.loc[niveles_datos.index < inicio_validacion_calc, seleccion_estacion]]
        pct_obs = (len(s_train_obs) / len(s_train) * 100) if len(s_train) > 0 else 0
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""
            <div class="metric-box">
                <h3>{s_train_obs.mean():.2f} m</h3>
                <p>Nivel Medio (Train)</p>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-box">
                <h3>{s_train_obs.max():.2f} m</h3>
                <p>Nivel Máximo (Train)</p>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-box">
                <h3>{s_train_obs.min():.2f} m</h3>
                <p>Nivel Mínimo (Train)</p>
            </div>
            """, unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="metric-box">
                <h3>{pct_obs:.1f}%</h3>
                <p>Días Observados Reales</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.info(
        "**Dónde están las predicciones:** esta gráfica solo muestra los niveles observados y la partición temporal. "
        "Los pronósticos de cada modelo, con la fecha de emisión y los días (1 a 14) que elijas, están en la pestaña "
        "**Pronóstico por día**. La prueba (2020-2025) no se usa para entrenar ni para elegir modelos."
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
        st.plotly_chart(fig_lluvia, width="stretch")
    else:
        st.info("Todavía no se ha descargado la lluvia. Ejecuta `python descargar_lluvia_gee.py --proyecto ID_DEL_PROYECTO`.")

with pestana_mapa:
    st.subheader("Geolocalización de las Estaciones en la Cuenca del Río Orinoco")
    fig_mapa = construir_mapa_cuenca()
    st.plotly_chart(fig_mapa, width="stretch")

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

    predicciones_rango = obtener_predicciones(
        rango_sel, archivo_predicciones.stat().st_mtime if archivo_predicciones.exists() else 0.0,
    )
    simulacion = None
    if predicciones_rango.empty:
        st.warning("El rango seleccionado todavía no tiene resultados. Pulsa **Entrenar con este rango** en la barra lateral "
                   "o ejecuta `python main.py --rango " + rango_sel + "`.")
    else:
        modelos_disponibles = sorted(predicciones_rango["Modelo"].unique(), key=list(COLORES_MODELOS).index)
        modelos_default_inicio = [m for m in ["Ensamble", "RandomForest", "LightGBM", "XGBoost", "Ridge", "Persistencia"]
                                  if m in modelos_disponibles]

        def _marcar_todos():
            for m in modelos_disponibles:
                st.session_state[f"cb_mod_{m}"] = True

        def _marcar_defecto():
            for m in modelos_disponibles:
                st.session_state[f"cb_mod_{m}"] = (m in modelos_default_inicio)

        def _desmarcar_todos():
            for m in modelos_disponibles:
                st.session_state[f"cb_mod_{m}"] = False

        for m in modelos_disponibles:
            if f"cb_mod_{m}" not in st.session_state:
                st.session_state[f"cb_mod_{m}"] = (m in modelos_default_inicio)

        c_head, c_acc = st.columns([2.0, 2.0])
        with c_head:
            st.markdown("<p style='margin:0; font-size:0.95rem; font-weight:700; color:#0284c7;'>Modelos a comparar</p>", unsafe_allow_html=True)
        with c_acc:
            b1, b2, b3 = st.columns(3)
            b1.button("Todos", on_click=_marcar_todos, width="stretch", key="btn_btest_all")
            b2.button("Top Modelos", on_click=_marcar_defecto, width="stretch", key="btn_btest_def")
            b3.button("Desmarcar todo", on_click=_desmarcar_todos, width="stretch", key="btn_btest_clr")

        grupos_modelos = {
            "Líneas Base & Lineal": ["Persistencia", "Climatologia", "AnomaliaAmortiguada", "Ridge"],
            "Ensambles de Árboles": ["RandomForest", "XGBoost", "LightGBM"],
            "Estadísticos & Aditivos": ["SARIMAX", "Prophet"],
            "Deep Learning & FM": ["TimesFM", "LSTM", "CNN1D", "Transformer", "Ensamble"],
        }
        cols_grupos = st.columns(4)
        for idx_g, (grupo_nombre, mods_grupo) in enumerate(grupos_modelos.items()):
            with cols_grupos[idx_g]:
                st.markdown(f"<p style='font-weight:600; font-size:0.84rem; color:#64748b; margin:4px 0 2px 0;'>{grupo_nombre}</p>", unsafe_allow_html=True)
                for m in mods_grupo:
                    if m in modelos_disponibles:
                        st.checkbox(m, key=f"cb_mod_{m}")

        modelos_sel = [m for m in modelos_disponibles if st.session_state.get(f"cb_mod_{m}", False)]
        if not modelos_sel:
            st.warning("No hay ningún modelo seleccionado. Marca una o más casillas arriba.")

        st.markdown("<hr style='margin: 12px 0; border: none; border-top: 1px solid rgba(15,23,42,0.12);'>", unsafe_allow_html=True)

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
            st.markdown(f"""
            <div class="season-card" style="background: rgba({int(info_temp['color'][1:3], 16)}, {int(info_temp['color'][3:5], 16)}, {int(info_temp['color'][5:7], 16)}, 0.12); border-left: 6px solid {info_temp['color']};">
                <h4 style="margin: 0; color: #0f172a;">Emisión: {t0_timestamp.strftime('%d/%m/%Y')} | Temporada: {info_temp['nombre']}</h4>
                <p style="margin: 0.3rem 0 0 0; color: #1e293b; font-size: 0.9rem;">
                    <b>Descripción:</b> {info_temp['descripcion']} | <b>Mes:</b> {info_temp['mes']} | <b>Día del año:</b> {info_temp['dia_del_anio']}
                </p>
            </div>
            """, unsafe_allow_html=True)

    if simulacion is not None:
        df_preds = simulacion["predicciones"]
        df_hist = simulacion["historia"]
        df_gt = simulacion["ground_truth"]
        df_mets = simulacion["metricas"]
        modelos_evaluados = simulacion.get("modelos", [simulacion.get("modelo")])

        st.markdown("---")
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
                st.markdown(f"""
                <div class="model-label" style="border-left-color: {color_modelo};">
                    Modelo evaluado: <span style="color: {color_modelo};">{modelo_nombre}</span>
                </div>
                """, unsafe_allow_html=True)
                mc1, mc2, mc3, mc4, mc5 = st.columns(5)
                with mc1:
                    st.markdown(f"""
                    <div class="metric-box">
                        <h3>{sub_met['MAE']:.3f} m</h3>
                        <p>MAE Global</p>
                    </div>
                    """, unsafe_allow_html=True)
                with mc2:
                    st.markdown(f"""
                    <div class="metric-box">
                        <h3>{sub_met['RMSE']:.3f} m</h3>
                        <p>RMSE Global</p>
                    </div>
                    """, unsafe_allow_html=True)
                with mc3:
                    r2_str = f"{sub_met['R2']:.2f}" if not pd.isna(sub_met['R2']) else "N/A"
                    st.markdown(f"""
                    <div class="metric-box">
                        <h3>{r2_str}</h3>
                        <p>Coeficiente R²</p>
                    </div>
                    """, unsafe_allow_html=True)
                with mc4:
                    st.markdown(f"""
                    <div class="metric-box">
                        <h3>{sub_met['MAE_corto']:.3f} m</h3>
                        <p>MAE Corto (h=1..7)</p>
                    </div>
                    """, unsafe_allow_html=True)
                with mc5:
                    st.markdown(f"""
                    <div class="metric-box">
                        <h3>{sub_met['MAE_largo']:.3f} m</h3>
                        <p>MAE Largo (h=8..14)</p>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                # Caso multimodelo: podio y tabla de ranking comparativo
                mets_ordenadas = sub_mets.sort_values("MAE").reset_index(drop=True)
                mejor_mod = mets_ordenadas.iloc[0]
                color_ganador = COLORES_MODELOS.get(mejor_mod["Modelo"], "#0284c7")

                st.markdown(f"""
                <div style="background: rgba(16, 185, 129, 0.08); border-left: 5px solid {color_ganador}; padding: 0.8rem 1.2rem; border-radius: 10px; margin-bottom: 1rem;">
                    <span style="font-size: 1.1rem; font-weight: 700; color: #0f172a;">Mejor Desempeño: <span style="color: {color_ganador};">{mejor_mod['Modelo']}</span></span>
                    <span style="color: #475569; margin-left: 1.5rem;"><b>MAE Global:</b> {mejor_mod['MAE']:.3f} m | <b>MAE Largo (h=8..14):</b> {mejor_mod['MAE_largo']:.3f} m | <b>RMSE:</b> {mejor_mod['RMSE']:.3f} m</span>
                </div>
                """, unsafe_allow_html=True)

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
            st.plotly_chart(fig_evento, width="stretch")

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
            st.markdown("<br>", unsafe_allow_html=True)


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
        st.markdown(f"""
        <div style="background: #f0fdf4; border-left: 5px solid {color_mejor}; padding: 0.8rem 1.2rem; border-radius: 10px; margin: 0.6rem 0 1rem 0;">
            <span style="font-size: 1.15rem; font-weight: 700; color: #0f172a;">Mejor modelo: <span style="color: {color_mejor};">{mejor['Modelo']}</span></span>
            <span style="color: #334155; margin-left: 1.5rem;">MAE {100 * mejor['MAE']:.1f} cm &nbsp;|&nbsp; RMSE {100 * mejor['RMSE']:.1f} cm &nbsp;|&nbsp; NSE {mejor['NSE']:.3f} &nbsp;|&nbsp; {mejor['Mejora']:.0f} % menos error que la persistencia ({100 * persistencia_fila['MAE']:.1f} cm)</span>
        </div>
        """, unsafe_allow_html=True)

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
            tabla_ranking.style.format({
                "MAE (cm)": "{:.1f}", "RMSE (cm)": "{:.1f}", "NSE": "{:.3f}",
                "Mejora vs persistencia (%)": "{:.0f}", "Brecha vs el mejor (cm)": "{:+.1f}",
            }).apply(lambda fila: ["background-color: #e0f2fe" if fila["Posición"] == 1 else "" for _ in fila], axis=1),
            width="stretch", hide_index=True,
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
        st.plotly_chart(fig_ranking, width="stretch")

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
