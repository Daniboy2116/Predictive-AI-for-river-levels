"""Extracción y validación de niveles diarios del río Orinoco desde PDFs de INAMEH.

Procesa todos los PDF archivados en ``data/inameh/pdf/`` (hidrogramas anuales
vectoriales, tablas de pronóstico a corto plazo y boletines hidrológicos mensuales),
aplica filtros de calidad física y de rachas planas sospechosas, exporta los datos
en formato largo a ``data/auditoria/inameh_extraido.csv`` y genera el reporte de
validación contra ``data/niveles_reales_1981_2025.csv`` en
``data/auditoria/inameh_validacion.md``.
"""

import calendar
import datetime as dt
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf

DIR_RAIZ = Path(__file__).resolve().parents[3]
DIR_PDF = DIR_RAIZ / "data" / "inameh" / "pdf"
RUTA_REF = DIR_RAIZ / "data" / "niveles_reales_1981_2025.csv"
RUTA_SALIDA_CSV = DIR_RAIZ / "data" / "auditoria" / "inameh_extraido.csv"
RUTA_REPORTE_MD = DIR_RAIZ / "data" / "auditoria" / "inameh_validacion.md"

ESTACIONES = ["Ayacucho", "Caicara", "Ciudad_Bolivar", "Palua"]

MESES_ES = {
    "enero": 1,
    "febrero": 2,
    "marzo": 3,
    "abril": 4,
    "mayo": 5,
    "junio": 6,
    "julio": 7,
    "agosto": 8,
    "septiembre": 9,
    "setiembre": 9,
    "octubre": 10,
    "noviembre": 11,
    "diciembre": 12,
}

# Colores típicos de series históricas (máximos, medios, mínimos) y ejes grises
COLORES_HISTORICOS = {
    (0.0, 0.0, 0.0),
    (0.56, 0.71, 0.89),
    (0.7, 0.63, 0.78),
    (0.61, 0.73, 0.35),
}

PATRON_FECHA = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
PATRON_NUMERO = re.compile(r"^-?\d+(?:[.,]\d+)?$")


def normalizar_texto(texto: str) -> str:
    """Elimina tildes, pasa a minúsculas y compacta espacios."""
    sin_tildes = "".join(
        c for c in unicodedata.normalize("NFD", str(texto))
        if unicodedata.category(c) != "Mn"
    )
    return re.sub(r"\s+", " ", sin_tildes).strip().lower()


def parsear_numero(texto: str) -> float | None:
    """Convierte un número decimal con coma o punto a flotante."""
    limpio = str(texto).strip().replace(",", ".")
    if not PATRON_NUMERO.fullmatch(limpio):
        return None
    try:
        return float(limpio)
    except ValueError:
        return None


def parsear_fecha_dmy(texto: str) -> dt.date | None:
    """Convierte una fecha ``d/m/aaaa`` o ``dd/mm/aaaa`` a ``datetime.date``."""
    coincidencia = PATRON_FECHA.search(str(texto))
    if not coincidencia:
        return None
    dia, mes, anio = map(int, coincidencia.groups())
    try:
        return dt.date(anio, mes, dia)
    except ValueError:
        return None


def detectar_estacion(texto: str) -> str | None:
    """Identifica el nombre canónico de estación a partir de un texto o nombre de archivo."""
    norm = normalizar_texto(texto).replace("_", " ")
    if "ayacucho" in norm:
        return "Ayacucho"
    if "caicara" in norm:
        return "Caicara"
    if "bolivar" in norm:
        return "Ciudad_Bolivar"
    if "palua" in norm:
        return "Palua"
    return None


def fecha_captura_desde_nombre(nombre_archivo: str) -> dt.date | None:
    """Extrae la fecha de captura del prefijo ``AAAAMMDDhhmmss__``."""
    coincidencia = re.match(r"^(\d{4})(\d{2})(\d{2})\d{6}__", nombre_archivo)
    if not coincidencia:
        return None
    anio, mes, dia = map(int, coincidencia.groups())
    try:
        return dt.date(anio, mes, dia)
    except ValueError:
        return None


def cargar_rangos_fisicos(
    ruta_ref: Path = RUTA_REF,
    margen: float = 1.0,
) -> dict[str, tuple[float, float]]:
    """Calcula los límites físicos por estación a partir de la serie histórica con margen."""
    df = pd.read_csv(ruta_ref)
    rangos: dict[str, tuple[float, float]] = {}
    for est in ESTACIONES:
        serie = pd.to_numeric(df[est], errors="coerce").dropna()
        rangos[est] = (float(serie.min()) - margen, float(serie.max()) + margen)
    return rangos


def esta_en_rango_fisico(
    valor: float,
    estacion: str,
    rangos: dict[str, tuple[float, float]],
) -> bool:
    """Verifica que un nivel sea positivo y esté dentro del rango físico de la estación."""
    if valor is None or np.isnan(valor) or valor <= 0.0:
        return False
    minimo, maximo = rangos[estacion]
    return minimo <= valor <= maximo


def filtrar_racha_plana_inicial(
    puntos: dict[int, float],
    min_dias: int = 5,
    tol_constante: float = 0.015,
    salto_minimo: float = 0.15,
) -> tuple[dict[int, float], int]:
    """Descarta rachas planas sospechosas al inicio de una curva que luego saltan.

    Si los primeros ``k >= min_dias`` vértices consecutivos tienen variación total
    ``<= tol_constante`` y el punto siguiente presenta un salto ``>= salto_minimo``,
    elimina esos ``k`` puntos iniciales.
    """
    if len(puntos) <= min_dias:
        return dict(puntos), 0
    dias = sorted(puntos)
    v0 = puntos[dias[0]]
    k = 1
    while k < len(dias) and abs(puntos[dias[k]] - v0) <= tol_constante:
        k += 1
    if k >= min_dias and k < len(dias):
        salto = abs(puntos[dias[k]] - v0)
        if salto >= salto_minimo:
            descartados = set(dias[:k])
            return {d: v for d, v in puntos.items() if d not in descartados}, k
    return dict(puntos), 0


def _extraer_marcas_eje_y(
    dibujos: list[dict],
    x_inicio: float,
    y_min_graf: float,
    y_max_graf: float,
) -> list[float]:
    """Localiza las coordenadas Y exactas de las marcas/cuadrículas horizontales del eje Y.

    Usar las marcas vectoriales evita el sesgo sistemático (~0.25 pt ≈ 2 cm) de
    usar el centro del cuadro tipográfico de los dígitos, que incluye espacio de descendente.
    """
    ys: list[float] = []
    for d in dibujos:
        color = _color_redondeado(d)
        if not color or not _es_gris_eje(color):
            continue
        r = d["rect"]
        # Marcas del eje Y (trazos cortos justo a la izquierda de x_inicio) o cuadrículas horizontales
        es_marcas = (x_inicio - 10.0) <= r.x0 <= (x_inicio + 1.0) and r.width <= 8.0 and r.height > 40.0
        es_cuadricula = abs(r.x0 - x_inicio) <= 3.0 and r.width > 100.0 and r.height > 40.0
        if not (es_marcas or es_cuadricula):
            continue
        for it in d["items"]:
            if it[0] == "l" and abs(float(it[1].y) - float(it[2].y)) < 0.5:
                y_val = float(it[1].y)
                if (y_min_graf - 60.0) <= y_val <= (y_max_graf + 55.0):
                    ys.append(y_val)
    if not ys:
        return []
    # Deduplicar coordenadas Y prácticamente coincidentes
    ys.sort()
    unicas = [ys[0]]
    for y in ys[1:]:
        if abs(y - unicas[-1]) > 1.0:
            unicas.append(y)
    return unicas


def calibrar_eje_y(etiquetas: list[tuple[float, float]]) -> tuple[float, float]:
    """Ajusta la transformación lineal ``nivel = a * y + b`` a partir de ``(valor, y)``.

    Valida que existan al menos dos etiquetas distintas y que la pendiente sea
    negativa (en coordenadas PDF el eje Y crece hacia abajo).
    """
    if len(etiquetas) < 2:
        raise ValueError("Se requieren al menos dos etiquetas numéricas para calibrar el eje Y.")
    arr = np.asarray(etiquetas, dtype=float)
    valores = arr[:, 0]
    ys = arr[:, 1]
    if np.ptp(ys) < 1e-6 or np.ptp(valores) < 1e-6:
        raise ValueError("Etiquetas degeneradas para calibrar el eje Y.")

    a, b = np.polyfit(ys, valores, 1)
    # Comprobar ajuste lineal y descartar posibles etiquetas atípicas (ej. texto fuera de escala)
    residuos = np.abs((a * ys + b) - valores)
    rango_v = float(np.ptp(valores))
    if len(etiquetas) >= 4 and float(np.max(residuos)) > 0.03 * rango_v:
        umbral = max(float(np.median(residuos)) * 5.0, 0.02 * rango_v)
        mascara = residuos <= umbral
        if int(np.sum(mascara)) >= 2:
            a, b = np.polyfit(ys[mascara], valores[mascara], 1)

    if a >= 0:
        raise ValueError(f"Pendiente inválida en calibración del eje Y: a={a:.6f}")
    return float(a), float(b)


def _color_redondeado(dibujo: dict) -> tuple[float, float, float] | None:
    """Devuelve la tupla RGB redondeada a 2 decimales de un trazo."""
    color = dibujo.get("color")
    if not color or len(color) < 3:
        return None
    return (round(float(color[0]), 2), round(float(color[1]), 2), round(float(color[2]), 2))


def _es_gris_eje(color: tuple[float, float, float]) -> bool:
    """Detecta colores grises típicos de ejes y cuadrículas."""
    r, g, b = color
    return abs(r - g) < 0.05 and abs(g - b) < 0.05 and 0.25 <= r <= 0.85


def _es_trazo_solido(dibujo: dict) -> bool:
    """Indica si el trazo vectorial es continuo (no discontinuo)."""
    return dibujo.get("dashes") in (None, "", "[] 0")


def _agrupar_palabras_por_linea(
    palabras: list[tuple],
    tolerancia_y: float = 4.0,
) -> list[list[tuple]]:
    """Agrupa las palabras de PyMuPDF por línea horizontal ordenadas de izquierda a derecha."""
    ordenadas = sorted(palabras, key=lambda w: ((w[1] + w[3]) / 2.0, w[0]))
    lineas: list[list[tuple]] = []
    for pal in ordenadas:
        yc = (pal[1] + pal[3]) / 2.0
        if not lineas:
            lineas.append([pal])
            continue
        yc_prev = float(np.mean([(w[1] + w[3]) / 2.0 for w in lineas[-1]]))
        if abs(yc - yc_prev) <= tolerancia_y:
            lineas[-1].append(pal)
        else:
            lineas.append([pal])
    for linea in lineas:
        linea.sort(key=lambda w: w[0])
    return lineas


def parsear_nota_hidrograma(palabras: list[tuple]) -> list[tuple[dt.date, float]]:
    """Extrae los dos registros de la nota 'El nivel para el dd/mm/aaaa es de X msnm...'.

    Reconstruye la frase superior del hidrograma manejando fechas flotantes que
    en el PDF aparecen ligeramente desalineadas verticalmente respecto al texto base.
    """
    palabras_sup = [w for w in palabras if w[1] < 250 and w[0] < 480]
    if not palabras_sup:
        return []
    lineas = _agrupar_palabras_por_linea(palabras_sup, tolerancia_y=6.5)
    texto_sup = " ".join(" ".join(w[4] for w in lin) for lin in lineas)

    # Caso estándar: "El nivel para el dd/mm/aaaa es de X msnm y para el dd/mm/aaaa [fue [de]] Y"
    patron_directo = re.compile(
        r"El\s+nivel\s+para\s+el\s+(\d{1,2}/\d{1,2}/\d{4})\s+es\s+de\s+(\d+(?:[.,]\d+)?)\s*msnm"
        r"\s+y\s+para\s+el\s+(\d{1,2}/\d{1,2}/\d{4})\s+(?:fue\s+(?:de\s+)?)?(\d+(?:[.,]\d+)?)",
        re.IGNORECASE,
    )
    m = patron_directo.search(texto_sup)
    if m:
        d1, v1, d2, v2 = m.groups()
        out = []
        for ds, vs in ((d1, v1), (d2, v2)):
            f = parsear_fecha_dmy(ds)
            val = parsear_numero(vs)
            if f and val is not None:
                out.append((f, val))
        return out

    # Caso con fecha flotante justo antes de "El nivel para el es de X msnm y para el dd/mm/aaaa..."
    patron_flotante = re.compile(
        r"(\d{1,2}/\d{1,2}/\d{4})\s+El\s+nivel\s+para\s+el\s+es\s+de\s+(\d+(?:[.,]\d+)?)\s*msnm"
        r"\s+y\s+para\s+el\s+(\d{1,2}/\d{1,2}/\d{4})\s+(?:fue\s+(?:de\s+)?)?(\d+(?:[.,]\d+)?)",
        re.IGNORECASE,
    )
    m2 = patron_flotante.search(texto_sup)
    if m2:
        d1, v1, d2, v2 = m2.groups()
        out = []
        for ds, vs in ((d1, v1), (d2, v2)):
            f = parsear_fecha_dmy(ds)
            val = parsear_numero(vs)
            if f and val is not None:
                out.append((f, val))
        return out

    # Respaldo: buscar por separado los dos fragmentos si hubo saltos atípicos
    resultados: list[tuple[dt.date, float]] = []
    for pat in (
        re.compile(r"nivel\s+para\s+el\s+(\d{1,2}/\d{1,2}/\d{4})\s+es\s+de\s+(\d+(?:[.,]\d+)?)", re.I),
        re.compile(r"y\s+para\s+el\s+(\d{1,2}/\d{1,2}/\d{4})\s+(?:fue\s+(?:de\s+)?)?(\d+(?:[.,]\d+)?)", re.I),
    ):
        mc = pat.search(texto_sup)
        if mc:
            f = parsear_fecha_dmy(mc.group(1))
            val = parsear_numero(mc.group(2))
            if f and val is not None:
                resultados.append((f, val))
    return resultados


def _emparejar_leyenda_anios(
    dibujos: list[dict],
    palabras: list[tuple],
) -> dict[tuple[float, float, float], int]:
    """Empareja el color de cada muestra sólida de la leyenda con el año indicado en su etiqueta."""
    muestras = []
    for d in dibujos:
        color = _color_redondeado(d)
        if not color or _es_gris_eje(color):
            continue
        items_l = [it for it in d["items"] if it[0] == "l"]
        r = d["rect"]
        if len(items_l) >= 1 and r.height < 2.0 and 5.0 < r.width < 45.0:
            muestras.append({
                "color": color,
                "solido": _es_trazo_solido(d),
                "x0": r.x0,
                "x1": r.x1,
                "y": (r.y0 + r.y1) / 2.0,
            })

    # Ordenar muestras por fila (y) y luego por x para delimitar el texto de cada entrada
    muestras.sort(key=lambda m: (round(m["y"] / 6.0), m["x0"]))
    mapa: dict[tuple[float, float, float], int] = {}
    for idx, m in enumerate(muestras):
        if not m["solido"]:
            continue
        # Limitar el límite derecho de búsqueda antes de la siguiente muestra en la misma fila
        x_max = m["x1"] + 150.0
        for otro in muestras[idx + 1:]:
            if abs(otro["y"] - m["y"]) < 7.0 and otro["x0"] > m["x1"]:
                x_max = min(x_max, otro["x0"] - 1.0)
                break

        etiqueta_pals = [
            w[4]
            for w in sorted(palabras, key=lambda z: z[0])
            if (m["x1"] - 2.0) <= w[0] <= x_max and abs((w[1] + w[3]) / 2.0 - m["y"]) < 7.0
        ]
        etiqueta = " ".join(etiqueta_pals)
        norm = normalizar_texto(etiqueta)
        if not norm:
            continue
        # Ignorar entradas que no son series anuales (cota de desborde, mínimos históricos, etc.)
        if any(k in norm for k in ("cota", "desbord", "historic", "maximo", "medio", "minimo")):
            continue
        m_anio = re.search(r"\b(20\d{2})\b", norm)
        if m_anio:
            mapa[m["color"]] = int(m_anio.group(1))
    return mapa


def _buscar_color_en_leyenda(
    color: tuple[float, float, float],
    mapa_leyenda: dict[tuple[float, float, float], int],
    tolerancia: float = 0.06,
) -> int | None:
    """Busca un color en el diccionario de leyenda exacto o dentro de una tolerancia RGB."""
    if color in mapa_leyenda:
        return mapa_leyenda[color]
    mejor_anio = None
    mejor_dist = tolerancia
    for c_leg, anio in mapa_leyenda.items():
        dist = max(abs(color[i] - c_leg[i]) for i in range(3))
        if dist <= mejor_dist:
            mejor_dist = dist
            mejor_anio = anio
    return mejor_anio


def extraer_hidrograma(
    pagina: pymupdf.Page,
    nombre_archivo: str,
    estacion: str,
    rangos: dict[str, tuple[float, float]],
    diagnosticos: list[str],
) -> list[dict]:
    """Extrae las curvas vectoriales anuales y la nota textual de un hidrograma INAMEH."""
    registros: list[dict] = []
    palabras = pagina.get_text("words")
    dibujos = pagina.get_drawings()

    # 1) Nota textual ("El nivel para el dd/mm/aaaa es de X msnm...") -> tabla_boletin
    notas = parsear_nota_hidrograma(palabras)
    fecha_nota_max: dt.date | None = None
    for fecha_n, nivel_n in notas:
        if fecha_nota_max is None or fecha_n > fecha_nota_max:
            fecha_nota_max = fecha_n
        if esta_en_rango_fisico(nivel_n, estacion, rangos):
            registros.append({
                "fecha": fecha_n,
                "estacion": estacion,
                "nivel": round(nivel_n, 2),
                "tipo_fuente": "tabla_boletin",
                "archivo": nombre_archivo,
            })

    # 2) Identificar trazos largos para acotar el área del gráfico y calibrar eje X
    trazos_grandes = []
    for d in dibujos:
        color = _color_redondeado(d)
        if not color or _es_gris_eje(color):
            continue
        items_l = [it for it in d["items"] if it[0] == "l"]
        if len(items_l) >= 100 and d["rect"].height > 10.0:
            trazos_grandes.append((d, color, items_l))

    if not trazos_grandes:
        diagnosticos.append(f"{nombre_archivo}: sin trazos vectoriales suficientes en hidrograma.")
        return registros

    # Agrupar por (color, dashes) para unir trazos divididos en bloques de 200 segmentos
    xs_por_grupo: dict[tuple, set[float]] = {}
    for d, color, items_l in trazos_grandes:
        clave = (color, d.get("dashes"))
        conjunto = xs_por_grupo.setdefault(clave, set())
        for it in items_l:
            conjunto.add(round(float(it[1].x), 3))
            conjunto.add(round(float(it[2].x), 3))

    # Preferir series discontinuas completas (365 vértices = 364 tramos); si no hay (2017/2020),
    # tomar el grupo con mayor cantidad de vértices distintos en X.
    grupos_discontinuos = {
        k: v for k, v in xs_por_grupo.items()
        if k[1] not in (None, "", "[] 0") and len(v) >= 350
    }
    candidatos_ref = grupos_discontinuos if grupos_discontinuos else xs_por_grupo
    clave_ref = max(candidatos_ref, key=lambda k: len(candidatos_ref[k]))
    xs_ref = sorted(candidatos_ref[clave_ref])
    if len(xs_ref) < 300:
        diagnosticos.append(f"{nombre_archivo}: serie de referencia X incompleta ({len(xs_ref)} puntos).")
        return registros

    x_inicio = xs_ref[0]
    x_fin = xs_ref[-1]
    paso_x = (x_fin - x_inicio) / 364.0

    y_min_graf = min(d["rect"].y0 for d, _, _ in trazos_grandes)
    y_max_graf = max(d["rect"].y1 for d, _, _ in trazos_grandes)

    # 3) Calibración lineal del eje Y con las etiquetas numéricas a la izquierda del gráfico
    marcas_y = _extraer_marcas_eje_y(dibujos, x_inicio, y_min_graf, y_max_graf)
    etiquetas_y: list[tuple[float, float]] = []
    for w in palabras:
        if (
            re.fullmatch(r"\d+(?:,\d+)?", w[4])
            and (x_inicio - 35.0) < w[2] < (x_inicio + 5.0)
            and (y_min_graf - 60.0) < w[1] < (y_max_graf + 45.0)
        ):
            val_eje = float(w[4].replace(",", "."))
            y_centro = (w[1] + w[3]) / 2.0
            # Si hay una marca vectorial exacta del eje Y a <= 2.5 pt, usar su coordenada exacta
            if marcas_y:
                y_cercana = min(marcas_y, key=lambda my: abs(my - y_centro))
                if abs(y_cercana - y_centro) <= 2.5:
                    y_centro = y_cercana
            etiquetas_y.append((val_eje, y_centro))
    try:
        pend_y, interc_y = calibrar_eje_y(etiquetas_y)
    except ValueError as exc:
        diagnosticos.append(f"{nombre_archivo}: fallo calibración eje Y ({exc}).")
        return registros

    # 4) Emparejar colores sólidos de la leyenda con años
    mapa_leyenda = _emparejar_leyenda_anios(dibujos, palabras)

    # 5) Recolectar vértices de curvas sólidas de datos dentro del área del gráfico
    # Agrupar por color (unifica particiones de 200+N segmentos y absorbe copias superpuestas)
    puntos_por_color: dict[tuple[float, float, float], dict[int, list[float]]] = {}
    for d in dibujos:
        color = _color_redondeado(d)
        if not color or _es_gris_eje(color) or color in COLORES_HISTORICOS:
            continue
        if not _es_trazo_solido(d):
            continue
        r = d["rect"]
        # Descartar líneas horizontales (cota de desborde, nivel mínimo histórico) y muestras de leyenda
        if r.height < 0.8 and r.width > 40.0:
            continue
        if r.x0 < (x_inicio - 2.5) or r.x1 > (x_fin + 2.5):
            continue
        if r.y0 < (y_min_graf - 45.0) or r.y1 > (y_max_graf + 45.0):
            continue
        items_l = [it for it in d["items"] if it[0] == "l"]
        if not items_l:
            continue
        # Ignorar segmentos aislados de 1 tramo muy cortos que puedan ser artefactos
        if len(items_l) == 1 and r.width < paso_x * 0.5:
            continue

        acum = puntos_por_color.setdefault(color, {})
        for it in items_l:
            # Cada vértice se asigna a su día redondeado; si un tramo salta varios días,
            # solo se registran los extremos (nunca se interpolan días intermedios).
            for pt in (it[1], it[2]):
                dia = int(round((float(pt.x) - x_inicio) / paso_x))
                if 0 <= dia <= 365:
                    nivel = pend_y * float(pt.y) + interc_y
                    acum.setdefault(dia, []).append(nivel)

    # Colapsar múltiples lecturas del mismo día (por vértices compartidos o gráficos duplicados)
    curvas_limpias: dict[tuple[float, float, float], dict[int, float]] = {}
    for color, dic_dias in puntos_por_color.items():
        if len(dic_dias) < 3:
            continue
        curvas_limpias[color] = {d: float(np.median(vals)) for d, vals in dic_dias.items()}

    # 6) Asignar año a cada curva (leyenda primero, respaldo por fecha de captura/nota)
    fecha_ref = fecha_nota_max or fecha_captura_desde_nombre(nombre_archivo)
    curvas_con_anio: dict[int, dict[int, float]] = {}
    sin_leyenda: list[tuple[tuple[float, float, float], dict[int, float]]] = []

    for color, pts in curvas_limpias.items():
        anio = _buscar_color_en_leyenda(color, mapa_leyenda)
        if anio is not None:
            curvas_con_anio[anio] = pts
        else:
            sin_leyenda.append((color, pts))

    # Evitar duplicados geométricos (p. ej. Caicara 2025 donde el año 2024 aparece en verde y naranja)
    for color, pts in sin_leyenda:
        es_duplicado = False
        for pts_ya in curvas_con_anio.values():
            comunes = set(pts) & set(pts_ya)
            if len(comunes) >= min(20, len(pts) // 2):
                dif = float(np.median([abs(pts[d] - pts_ya[d]) for d in comunes]))
                if dif < 0.03:
                    es_duplicado = True
                    break
        if es_duplicado:
            continue
        if fecha_ref is not None:
            doy_ref = (fecha_ref - dt.date(fecha_ref.year, 1, 1)).days
            dia_max = max(pts)
            # La curva que termina cerca del día de captura/nota corresponde al año en curso
            if abs(dia_max - doy_ref) <= 25 and fecha_ref.year not in curvas_con_anio:
                curvas_con_anio[fecha_ref.year] = pts
            elif dia_max >= 350 and (fecha_ref.year - 1) not in curvas_con_anio:
                curvas_con_anio[fecha_ref.year - 1] = pts

    # 7) Filtrado de calidad (racha plana inicial y rango físico) y emisión de filas
    for anio, pts in sorted(curvas_con_anio.items()):
        pts_sin_racha, n_planos = filtrar_racha_plana_inicial(pts)
        if n_planos > 0:
            diagnosticos.append(
                f"{nombre_archivo} ({estacion} {anio}): descartados {n_planos} días "
                f"por racha plana sospechosa al inicio de la curva."
            )
        fecha_base = dt.date(anio, 1, 1)
        for dia, nivel in sorted(pts_sin_racha.items()):
            fecha = fecha_base + dt.timedelta(days=dia)
            if fecha.year != anio:
                continue
            if not esta_en_rango_fisico(nivel, estacion, rangos):
                continue
            registros.append({
                "fecha": fecha,
                "estacion": estacion,
                "nivel": round(nivel, 3),
                "tipo_fuente": "grafico",
                "archivo": nombre_archivo,
            })

    return registros


def parsear_tabla_pronostico_texto(texto: str) -> list[tuple[dt.date, float]]:
    """Extrae fechas y niveles observados (``fecha <= t0``) desde texto de pronóstico INAMEH.

    Determina ``t0`` a partir de ``Realizado el`` y, cuando está presente,
    ``Validez del Pronóstico Desde`` (si el pronóstico inicia el mismo día o antes de la
    fecha de emisión, la última observación es ``Desde - 1 día``). También descarta
    filas puramente pronosticadas (6 columnas numéricas sin columna de nivel registrado).
    """
    m_real = re.search(r"Realizado\s+el\s*:?\s*(\d{1,2}/\d{1,2}/\d{4})", texto, re.IGNORECASE)
    fecha_real = parsear_fecha_dmy(m_real.group(1)) if m_real else None

    m_desde = re.search(
        r"Desde(?:\s+el)?\s*:?\s*(\d{1,2}/\d{1,2}/\d{4})",
        texto,
        re.IGNORECASE,
    )
    if not m_desde:
        m_desde = re.search(
            r"Validez\s+del\s+Pron[oó]stico\s+(\d{1,2}/\d{1,2}/\d{4})",
            texto,
            re.IGNORECASE,
        )
    fecha_desde = parsear_fecha_dmy(m_desde.group(1)) if m_desde else None

    if fecha_real and fecha_desde:
        if fecha_desde <= fecha_real:
            t0 = fecha_desde - dt.timedelta(days=1)
        else:
            t0 = fecha_real
    elif fecha_real:
        t0 = fecha_real
    elif fecha_desde:
        t0 = fecha_desde - dt.timedelta(days=1)
    else:
        t0 = None

    filas_raw: list[tuple[dt.date, list[float]]] = []
    for linea in texto.splitlines():
        tokens = linea.strip().split()
        if len(tokens) < 2 or not re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", tokens[0]):
            continue
        fecha = parsear_fecha_dmy(tokens[0])
        if not fecha:
            continue
        nums = [v for tok in tokens[1:] if (v := parsear_numero(tok)) is not None]
        if not nums:
            continue
        filas_raw.append((fecha, nums))

    # Detectar fecha de transición si existe fila de 7 columnas (observado + pronóstico + históricos)
    fechas_transicion = [f for f, nums in filas_raw if len(nums) == 7]
    if fechas_transicion:
        t_trans = max(fechas_transicion)
        t0 = min(t0, t_trans) if t0 is not None else t_trans

    observados: list[tuple[dt.date, float]] = []
    vistos: set[dt.date] = set()
    for fecha, nums in filas_raw:
        if t0 is not None and fecha > t0:
            continue
        # En el formato estándar INAMEH, las filas con exactamente 6 números no traen observado
        if fechas_transicion and len(nums) == 6:
            continue
        if fecha in vistos:
            continue
        vistos.add(fecha)
        observados.append((fecha, nums[0]))
    return observados


def extraer_pronostico(
    pagina: pymupdf.Page,
    nombre_archivo: str,
    estacion: str,
    rangos: dict[str, tuple[float, float]],
) -> list[dict]:
    """Extrae las filas observadas de un PDF de pronóstico a corto plazo de INAMEH."""
    lineas = _agrupar_palabras_por_linea(pagina.get_text("words"), tolerancia_y=4.0)
    texto_reconstruido = "\n".join(" ".join(w[4] for w in lin) for lin in lineas)
    pares = parsear_tabla_pronostico_texto(texto_reconstruido)

    registros = []
    for fecha, nivel in pares:
        if not esta_en_rango_fisico(nivel, estacion, rangos):
            continue
        registros.append({
            "fecha": fecha,
            "estacion": estacion,
            "nivel": round(nivel, 2),
            "tipo_fuente": "tabla_pronostico",
            "archivo": nombre_archivo,
        })
    return registros


def _identificar_columnas_encabezado_texto(encabezado: str) -> list[str]:
    """Convierte una línea de encabezado de boletín en la lista ordenada de columnas."""
    norm = normalizar_texto(encabezado)
    # Reemplazar nombres compuestos por tokens únicos preservando el orden
    reemplazos = [
        (r"ciudad[\s_]+bolivar", "Ciudad_Bolivar"),
        (r"puerto[\s_]+ayacucho", "Ayacucho"),
        (r"san[\s_]+fernando(?:\s+de\s+apure)?", "San_Fernando"),
        (r"\bcaicara\b", "Caicara"),
        (r"\bpalua\b", "Palua"),
        (r"\bcaroni\b", "Caroni"),
        (r"\bayacucho\b", "Ayacucho"),
        (r"\bvar\.?\b", "VAR"),
        (r"\bfecha\b", "FECHA"),
    ]
    posiciones: list[tuple[int, str]] = []
    mascara = list(norm)
    for patron, etiqueta in reemplazos:
        for m in re.finditer(patron, "".join(mascara)):
            posiciones.append((m.start(), etiqueta))
            for i in range(m.start(), m.end()):
                mascara[i] = " "
    posiciones.sort(key=lambda x: x[0])
    return [et for _, et in posiciones if et != "FECHA"]


def parsear_tabla_boletin_texto(texto: str) -> list[tuple[dt.date, str, float]]:
    """Extrae ``(fecha, estacion, nivel)`` desde el texto plano de una tabla de boletín.

    Lee dinámicamente el encabezado para determinar el orden de las columnas (con o sin
    columnas ``VAR``) y descarta valores ``0,00`` (sin lectura).
    """
    lineas = [ln.strip() for ln in texto.splitlines() if ln.strip()]
    columnas: list[str] = []
    for ln in lineas:
        norm = normalizar_texto(ln)
        if "fecha" in norm and any(k in norm for k in ("bolivar", "caicara", "ayacucho", "palua")):
            columnas = _identificar_columnas_encabezado_texto(ln)
            break
    if not columnas:
        return []

    resultados: list[tuple[dt.date, str, float]] = []
    for ln in lineas:
        tokens = ln.split()
        if len(tokens) < 2 or not re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", tokens[0]):
            continue
        fecha = parsear_fecha_dmy(tokens[0])
        if not fecha:
            continue
        valores = [v for tok in tokens[1:] if (v := parsear_numero(tok)) is not None]
        if len(valores) != len(columnas):
            continue
        for col, val in zip(columnas, valores):
            if col in ESTACIONES and val > 0.0:
                resultados.append((fecha, col, val))
    return resultados


def _construir_columnas_boletin_pdf(palabras_encabezado: list[tuple]) -> list[tuple[float, str]]:
    """Calcula la posición X y el nombre de cada columna en el encabezado de un boletín PDF.

    Soporta encabezados en una sola línea (2025-2026, con o sin ``VAR``) y encabezados
    apilados en varias filas (2021-2023, ej. ``CIUDAD`` encima de ``BOLÍVAR``).
    """
    palabras_norm = [
        ((w[0] + w[2]) / 2.0, (w[1] + w[3]) / 2.0, normalizar_texto(w[4]))
        for w in palabras_encabezado
    ]
    # Filtrar solo la banda cercana a FECHA
    fechas_hdr = [y for _, y, t in palabras_norm if t == "fecha"]
    if not fechas_hdr:
        return []
    y_fecha = fechas_hdr[0]
    banda = [(x, y, t) for x, y, t in palabras_norm if (y_fecha - 18.0) <= y <= (y_fecha + 22.0)]

    # Detectar si el encabezado es de una sola fila (2025-2026) o apilado
    ys_banda = [y for _, y, _ in banda]
    es_una_fila = (max(ys_banda) - min(ys_banda)) < 6.0

    columnas: list[tuple[float, str]] = []
    if es_una_fila:
        banda.sort(key=lambda z: z[0])
        i = 0
        while i < len(banda):
            x, _, t = banda[i]
            if t == "fecha":
                i += 1
            elif t == "ciudad" and i + 1 < len(banda) and banda[i + 1][2] == "bolivar":
                columnas.append(((x + banda[i + 1][0]) / 2.0, "Ciudad_Bolivar"))
                i += 2
            elif t == "puerto" and i + 1 < len(banda) and banda[i + 1][2] == "ayacucho":
                columnas.append(((x + banda[i + 1][0]) / 2.0, "Ayacucho"))
                i += 2
            elif t == "san" and i + 1 < len(banda) and banda[i + 1][2] == "fernando":
                xs = [x, banda[i + 1][0]]
                j = i + 2
                while j < len(banda) and banda[j][2] in ("de", "apure"):
                    xs.append(banda[j][0])
                    j += 1
                columnas.append((float(np.mean(xs)), "San_Fernando"))
                i = j
            elif t == "caicara":
                columnas.append((x, "Caicara"))
                i += 1
            elif t == "palua":
                columnas.append((x, "Palua"))
                i += 1
            elif t == "caroni":
                columnas.append((x, "Caroni"))
                i += 1
            elif t == "var":
                columnas.append((x, "VAR"))
                i += 1
            else:
                i += 1
    else:
        # Encabezado apilado: agrupar palabras cercanas en X (distancia <= 30 pt)
        palabras_cols = [
            (x, t) for x, _, t in banda
            if t not in ("fecha", "rio", "orinoco", "apure", "(msnm)", "msnm")
        ]
        palabras_cols.sort(key=lambda z: z[0])
        grupos: list[list[tuple[float, str]]] = []
        for x, t in palabras_cols:
            if not grupos:
                grupos.append([(x, t)])
                continue
            # Evitar juntar columnas distintas: unir solo si pertenecen a la misma columna
            x_ref = float(np.mean([g[0] for g in grupos[-1]]))
            textos_prev = " ".join(g[1] for g in grupos[-1])
            mismo_nombre = (
                (t == "bolivar" and "ciudad" in textos_prev)
                or (t == "ayacucho" and "puerto" in textos_prev)
                or (t == "fernando" and "san" in textos_prev)
                or (t in ("de", "apure") and "fernando" in textos_prev)
            )
            if abs(x - x_ref) <= 22.0 or (mismo_nombre and abs(x - x_ref) <= 45.0):
                grupos[-1].append((x, t))
            else:
                grupos.append([(x, t)])
        for grp in grupos:
            xm = float(np.mean([g[0] for g in grp]))
            txt = " ".join(g[1] for g in grp)
            est = detectar_estacion(txt)
            if est:
                columnas.append((xm, est))
            elif "fernando" in txt:
                columnas.append((xm, "San_Fernando"))
            elif "caroni" in txt:
                columnas.append((xm, "Caroni"))
            elif "var" in txt:
                columnas.append((xm, "VAR"))

    columnas.sort(key=lambda z: z[0])
    return columnas


def _detectar_mes_anio_titulo_boletin(palabras_titulo: list[tuple]) -> tuple[int, int] | None:
    """Extrae ``(mes, anio)`` del título superior de la tabla de un boletín si está presente."""
    texto = normalizar_texto(" ".join(w[4] for w in palabras_titulo))
    mes_hallado = None
    for nombre_mes, num_mes in MESES_ES.items():
        if re.search(rf"\b{nombre_mes}\b", texto):
            mes_hallado = num_mes
            break
    m_anio = re.search(r"\b(20\d{2})\b", texto)
    if mes_hallado and m_anio:
        return mes_hallado, int(m_anio.group(1))
    return None


def extraer_boletin(
    doc: pymupdf.Document,
    nombre_archivo: str,
    rangos: dict[str, tuple[float, float]],
    diagnosticos: list[str],
) -> list[dict]:
    """Extrae los niveles diarios de las 4 estaciones del Orinoco de un boletín mensual."""
    # Buscar la página con la tabla diaria (al menos 15 fechas dd/mm/aaaa y encabezado FECHA)
    pagina_tabla = None
    for pag in doc:
        txt = pag.get_text("text")
        fechas = PATRON_FECHA.findall(txt)
        if len(fechas) >= 15 and "fecha" in txt.lower():
            pagina_tabla = pag
            break

    if pagina_tabla is None:
        diagnosticos.append(f"{nombre_archivo}: sin tabla diaria de boletín mensual (posible alerta u otro formato).")
        return []

    palabras = pagina_tabla.get_text("words")
    palabras_fecha = [
        w for w in palabras
        if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", w[4]) and w[0] < 130.0
    ]
    if len(palabras_fecha) < 10:
        diagnosticos.append(f"{nombre_archivo}: muy pocas filas de fecha en tabla de boletín.")
        return []

    palabras_fecha.sort(key=lambda w: w[1])
    y_primera_fila = palabras_fecha[0][1]
    palabras_encabezado = [w for w in palabras if w[1] < y_primera_fila - 2.0]
    columnas = _construir_columnas_boletin_pdf(palabras_encabezado)
    estaciones_en_tabla = [c for _, c in columnas if c in ESTACIONES]
    if len(estaciones_en_tabla) < 2:
        diagnosticos.append(f"{nombre_archivo}: no se pudo identificar el encabezado de columnas.")
        return []

    # Comprobar si el título superior corrige un error tipográfico de mes en la columna de fechas
    titulo_mes_anio = _detectar_mes_anio_titulo_boletin(palabras_encabezado)
    fechas_crudas = [parsear_fecha_dmy(w[4]) for w in palabras_fecha]
    fechas_validas = [f for f in fechas_crudas if f is not None]
    mes_corregido: int | None = None
    if titulo_mes_anio and fechas_validas:
        mes_tit, anio_tit = titulo_mes_anio
        meses_tabla = {(f.year, f.month) for f in fechas_validas}
        if len(meses_tabla) == 1:
            anio_tab, mes_tab = next(iter(meses_tabla))
            max_dia = max(f.day for f in fechas_validas)
            dias_en_mes_tit = calendar.monthrange(anio_tit, mes_tit)[1]
            if anio_tab == anio_tit and mes_tab != mes_tit and max_dia <= dias_en_mes_tit:
                mes_corregido = mes_tit
                diagnosticos.append(
                    f"{nombre_archivo}: corregido mes de fechas en tabla "
                    f"({mes_tab:02d}/{anio_tab} -> {mes_tit:02d}/{anio_tit} según título del boletín)."
                )

    # Extraer todas las palabras numéricas dentro del bloque vertical de filas de fechas
    centros_fila = [(w[1] + w[3]) / 2.0 for w in palabras_fecha]
    paso_fila = float(np.median(np.diff(centros_fila))) if len(centros_fila) > 1 else 16.0
    tol_y_fila = max(6.5, paso_fila * 0.45)

    y_min_datos = min(centros_fila) - tol_y_fila
    y_max_datos = max(centros_fila) + tol_y_fila
    x_min_datos = max(w[2] for w in palabras_fecha) + 2.0

    # Asignar cada número a su fila de fecha más cercana y a su columna de encabezado más cercana
    celdas_por_fila: dict[int, list[tuple[float, float]]] = {i: [] for i in range(len(palabras_fecha))}
    for w in palabras:
        if w[0] < x_min_datos:
            continue
        yc = (w[1] + w[3]) / 2.0
        if not (y_min_datos <= yc <= y_max_datos):
            continue
        val = parsear_numero(w[4])
        if val is None:
            continue
        dists = [abs(yc - cy) for cy in centros_fila]
        idx_fila = int(np.argmin(dists))
        if dists[idx_fila] <= tol_y_fila:
            xc = (w[0] + w[2]) / 2.0
            celdas_por_fila[idx_fila].append((xc, val))

    # Tolerancia horizontal máxima para asociar un valor con su columna
    xs_cols = [x for x, _ in columnas]
    espaciado_min = float(np.min(np.diff(xs_cols))) if len(xs_cols) > 1 else 60.0
    tol_x_col = max(25.0, espaciado_min * 0.65)

    registros: list[dict] = []
    for idx_fila, w_fecha in enumerate(palabras_fecha):
        fecha = parsear_fecha_dmy(w_fecha[4])
        if fecha is None:
            continue
        if mes_corregido is not None:
            try:
                fecha = dt.date(fecha.year, mes_corregido, fecha.day)
            except ValueError:
                continue

        valores_fila: dict[str, float] = {}
        for xc, val in celdas_por_fila[idx_fila]:
            dists_x = [abs(xc - col_x) for col_x, _ in columnas]
            idx_col = int(np.argmin(dists_x))
            if dists_x[idx_col] > tol_x_col:
                continue
            nombre_col = columnas[idx_col][1]
            if nombre_col not in ESTACIONES:
                continue
            if val == 0.0:
                continue
            if esta_en_rango_fisico(val, nombre_col, rangos):
                valores_fila[nombre_col] = val

        for est, nivel in valores_fila.items():
            registros.append({
                "fecha": fecha,
                "estacion": est,
                "nivel": round(nivel, 2),
                "tipo_fuente": "tabla_boletin",
                "archivo": nombre_archivo,
            })

    return registros


def clasificar_pdf(ruta: Path, texto_pag0: str) -> str:
    """Clasifica un PDF de INAMEH en ``boletin``, ``pronostico`` o ``hidrograma``."""
    nombre_low = ruta.name.lower()
    txt_norm = normalizar_texto(texto_pag0)
    if "boletin_hidrologico_mensual" in nombre_low:
        return "boletin"
    if "pronostico" in nombre_low or "pronostico de niveles" in txt_norm or "pronostico a corto plazo" in txt_norm:
        return "pronostico"
    if "orinoco_en_" in nombre_low:
        return "hidrograma"
    return "desconocido"


def procesar_todos_los_pdf(
    dir_pdf: Path = DIR_PDF,
    ruta_ref: Path = RUTA_REF,
) -> tuple[pd.DataFrame, list[str]]:
    """Recorre todos los PDF de INAMEH y devuelve el DataFrame largo y los diagnósticos."""
    rangos = cargar_rangos_fisicos(ruta_ref, margen=1.0)
    registros: list[dict] = []
    diagnosticos: list[str] = []

    pymupdf.TOOLS.mupdf_display_errors(False)
    archivos = sorted(dir_pdf.glob("*.pdf"))
    for ruta in archivos:
        pymupdf.TOOLS.mupdf_warnings(reset=True)
        doc = pymupdf.open(ruta)
        texto_pag0 = doc[0].get_text("text") if len(doc) > 0 else ""
        # Tocar páginas clave para detectar PDFs con flujos corruptos (pérdida de dígitos repetidos)
        tipo = clasificar_pdf(ruta, texto_pag0)
        if tipo == "boletin":
            for p_idx in range(min(len(doc), 5)):
                _ = doc[p_idx].get_text("text")
        advertencias = pymupdf.TOOLS.mupdf_warnings(reset=True)

        if "object is not a stream" in advertencias or "non-page object in page tree" in advertencias:
            diagnosticos.append(
                f"{ruta.name}: PDF corrupto omitido (errores de flujo MuPDF que truncan dígitos repetidos)."
            )
            doc.close()
            continue

        if tipo == "boletin":
            registros.extend(extraer_boletin(doc, ruta.name, rangos, diagnosticos))
        elif tipo == "pronostico":
            est = detectar_estacion(ruta.name) or detectar_estacion(texto_pag0)
            if est:
                registros.extend(extraer_pronostico(doc[0], ruta.name, est, rangos))
            else:
                diagnosticos.append(f"{ruta.name}: no se identificó la estación en pronóstico.")
        elif tipo == "hidrograma":
            est = detectar_estacion(ruta.name) or detectar_estacion(texto_pag0)
            if est:
                registros.extend(extraer_hidrograma(doc[0], ruta.name, est, rangos, diagnosticos))
            else:
                diagnosticos.append(f"{ruta.name}: no se identificó la estación en hidrograma.")
        else:
            diagnosticos.append(f"{ruta.name}: tipo de PDF no reconocido.")

        doc.close()

    df = pd.DataFrame(
        registros,
        columns=["fecha", "estacion", "nivel", "tipo_fuente", "archivo"],
    )
    if not df.empty:
        df["fecha"] = pd.to_datetime(df["fecha"]).dt.strftime("%Y-%m-%d")
        df["nivel"] = df["nivel"].astype(float)
        df = df.drop_duplicates(
            subset=["fecha", "estacion", "tipo_fuente", "archivo"],
            keep="first",
        )
        df = df.sort_values(
            ["estacion", "fecha", "tipo_fuente", "archivo"],
        ).reset_index(drop=True)
    return df, diagnosticos


def evaluar_validacion(
    df_extraido: pd.DataFrame,
    ruta_ref: Path = RUTA_REF,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Valida lo extraído frente a la serie real (2016-2025) por estación y tipo de fuente.

    Devuelve tres DataFrames: ``tabla_metricas`` (por estación y tipo_fuente),
    ``tabla_anual`` (desglose anual por estación con prueba de desfase ±1 día) y
    ``tabla_cobertura`` (días únicos extraídos por estación y año).
    """
    ref_ancho = pd.read_csv(ruta_ref, parse_dates=["Fecha"])
    ref_ancho = ref_ancho[
        (ref_ancho["Fecha"] >= "2016-01-01") & (ref_ancho["Fecha"] <= "2025-12-31")
    ]
    ref_largo = ref_ancho.melt(
        id_vars=["Fecha"],
        value_vars=ESTACIONES,
        var_name="estacion",
        value_name="real",
    ).dropna(subset=["real"]).rename(columns={"Fecha": "fecha"})

    ext = df_extraido.copy()
    ext["fecha"] = pd.to_datetime(ext["fecha"])
    ext["anio"] = ext["fecha"].dt.year

    # Cobertura de días únicos por estación y año
    cobertura = (
        ext.groupby(["estacion", "anio"])["fecha"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(ESTACIONES, fill_value=0)
    )

    # Consolidar por (fecha, estacion, tipo_fuente) mediante mediana para no sobreponderar capturas duplicadas
    ext_unico = (
        ext.groupby(["estacion", "tipo_fuente", "fecha"], as_index=False)["nivel"]
        .median()
    )

    filas_val = []
    for est in ESTACIONES:
        ref_est = ref_largo[ref_largo["estacion"] == est].set_index("fecha")["real"]
        for fuente in ["grafico", "tabla_pronostico", "tabla_boletin"]:
            sub = ext_unico[
                (ext_unico["estacion"] == est) & (ext_unico["tipo_fuente"] == fuente)
            ].set_index("fecha")["nivel"]
            if sub.empty:
                continue

            comun = pd.DataFrame({"ext": sub, "real": ref_est}).dropna()
            n = len(comun)
            if n == 0:
                continue

            errores = comun["ext"] - comun["real"]
            mae_0 = float(errores.abs().mean())
            sesgo = float(errores.mean())
            pct_gt10 = float((errores.abs() > 0.10).mean() * 100.0)

            # Prueba de desfase ±1 día: desplazar fechas extraídas en k días y comparar con real
            maes_desfase = {0: mae_0}
            for desplazamiento in (-1, 1):
                sub_desp = sub.copy()
                sub_desp.index = sub_desp.index + pd.Timedelta(days=desplazamiento)
                c_desp = pd.DataFrame({"ext": sub_desp, "real": ref_est}).dropna()
                if len(c_desp) >= max(5, int(n * 0.5)):
                    maes_desfase[desplazamiento] = float((c_desp["ext"] - c_desp["real"]).abs().mean())
                else:
                    maes_desfase[desplazamiento] = np.nan

            mejor_k = min(
                (k for k, v in maes_desfase.items() if not np.isnan(v)),
                key=lambda k: maes_desfase[k],
            )
            mae_mejor = maes_desfase[mejor_k]
            mejora_desfase = (mejor_k != 0) and (mae_0 - mae_mejor > 0.01)

            filas_val.append({
                "estacion": est,
                "tipo_fuente": fuente,
                "n": n,
                "MAE_m": round(mae_0, 4),
                "sesgo_m": round(sesgo, 4),
                "pct_abs_gt_10cm": round(pct_gt10, 2),
                "MAE_menos1d": round(maes_desfase[-1], 4) if not np.isnan(maes_desfase[-1]) else np.nan,
                "MAE_mas1d": round(maes_desfase[1], 4) if not np.isnan(maes_desfase[1]) else np.nan,
                "desfase_optimo_d": mejor_k if mejora_desfase else 0,
                "mejora_desfase": "Sí" if mejora_desfase else "No",
            })

    tabla_val = pd.DataFrame(filas_val)

    # Desglose anual por estación (consolidando fuentes por mediana diaria) para detectar
    # desfases de 1 día o cambios de datum localizados en años concretos.
    ext_diario = ext.groupby(["estacion", "fecha"], as_index=False)["nivel"].median()
    ext_diario["anio"] = ext_diario["fecha"].dt.year
    filas_anuales = []
    for est in ESTACIONES:
        ref_est = ref_largo[ref_largo["estacion"] == est].set_index("fecha")["real"]
        for anio in sorted(ext_diario.loc[ext_diario["estacion"] == est, "anio"].unique()):
            if anio > 2025:
                continue
            sub = ext_diario[
                (ext_diario["estacion"] == est) & (ext_diario["anio"] == anio)
            ].set_index("fecha")["nivel"]
            comun = pd.DataFrame({"ext": sub, "real": ref_est}).dropna()
            n = len(comun)
            if n < 5:
                continue
            err = comun["ext"] - comun["real"]
            mae_0 = float(err.abs().mean())
            sesgo = float(err.mean())
            maes = {0: mae_0}
            for desp in (-1, 1):
                sub_d = sub.copy()
                sub_d.index = sub_d.index + pd.Timedelta(days=desp)
                cd = pd.DataFrame({"ext": sub_d, "real": ref_est}).dropna()
                maes[desp] = float((cd["ext"] - cd["real"]).abs().mean()) if len(cd) >= max(5, int(n * 0.5)) else np.nan
            mejor_k = min((k for k, v in maes.items() if not np.isnan(v)), key=lambda k: maes[k])
            mejora = (mejor_k != 0) and (mae_0 - maes[mejor_k] > 0.01)
            filas_anuales.append({
                "estacion": est,
                "anio": int(anio),
                "n": n,
                "MAE_m": round(mae_0, 4),
                "sesgo_m": round(sesgo, 4),
                "MAE_menos1d": round(maes[-1], 4) if not np.isnan(maes[-1]) else np.nan,
                "MAE_mas1d": round(maes[1], 4) if not np.isnan(maes[1]) else np.nan,
                "desfase_optimo_d": mejor_k if mejora else 0,
            })
    tabla_anual = pd.DataFrame(filas_anuales)
    return tabla_val, tabla_anual, cobertura


def _df_a_markdown(df: pd.DataFrame, incluir_indice: bool = False) -> str:
    """Formatea un DataFrame como tabla Markdown sin depender de tabulate."""
    datos = df.reset_index() if incluir_indice else df.copy()
    encabezados = [str(c) for c in datos.columns]
    lineas = [
        "| " + " | ".join(encabezados) + " |",
        "| " + " | ".join(["---"] * len(encabezados)) + " |",
    ]
    for _, fila in datos.iterrows():
        celdas = []
        for v in fila:
            if pd.isna(v):
                celdas.append("-")
            elif isinstance(v, float):
                celdas.append(f"{v:.4f}" if abs(v) < 10 else f"{v:.2f}")
            else:
                celdas.append(str(v))
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas)


def escribir_reporte_validacion(
    df_extraido: pd.DataFrame,
    tabla_val: pd.DataFrame,
    tabla_anual: pd.DataFrame,
    cobertura: pd.DataFrame,
    diagnosticos: list[str],
    ruta_md: Path = RUTA_REPORTE_MD,
) -> None:
    """Escribe el reporte de validación e incidencias en Markdown."""
    n_archivos = df_extraido["archivo"].nunique() if not df_extraido.empty else 0
    total_filas = len(df_extraido)
    pares_unicos = (
        df_extraido[["fecha", "estacion"]].drop_duplicates().shape[0]
        if not df_extraido.empty
        else 0
    )

    secciones = [
        "# Validación de extracción de niveles INAMEH (PDF)",
        "",
        "## Resumen general",
        f"- Filas extraídas totales (`inameh_extraido.csv`): **{total_filas:,}**",
        f"- Pares únicos `(fecha, estacion)`: **{pares_unicos:,}**",
        f"- Archivos PDF que aportaron registros: **{n_archivos}**",
        f"- Distribución por `tipo_fuente`: {df_extraido['tipo_fuente'].value_counts().to_dict()}",
        "",
        "## Cobertura extraída por estación y año (días únicos)",
        "",
        _df_a_markdown(cobertura, incluir_indice=True),
        "",
        "## Validación contra `data/niveles_reales_1981_2025.csv` (2016–2025)",
        "",
        "Métricas calculadas sobre fechas únicas por `(estacion, tipo_fuente)` "
        "(mediana cuando hay varias capturas del mismo día). "
        "El sesgo es `extraido - real`; la prueba de desfase desplaza las fechas "
        "extraídas en `-1` o `+1` día y compara el MAE resultante.",
        "",
        _df_a_markdown(tabla_val, incluir_indice=False),
        "",
        "## Desglose anual de validación y detección de desfases (2016–2025)",
        "",
        "Permite distinguir la precisión intrínseca de la extracción (MAE < 1 cm en años "
        "alineados) de anomalías propias de la serie de referencia en años específicos "
        "(desfase de −1 día en Ayacucho 2021–2022, Caicara 2021 y Palúa 2024; "
        "salto de datum de ≈ −0,43 m en Palúa 2020–2022).",
        "",
        _df_a_markdown(tabla_anual, incluir_indice=False),
        "",
        "## Incidencias y decisiones registradas durante la extracción",
        "",
    ]
    if diagnosticos:
        for item in diagnosticos:
            secciones.append(f"- {item}")
    else:
        secciones.append("- Sin incidencias registradas.")

    ruta_md.parent.mkdir(parents=True, exist_ok=True)
    ruta_md.write_text("\n".join(secciones) + "\n", encoding="utf-8")


def main() -> None:
    """Punto de entrada principal: extrae todos los PDF, guarda el CSV y genera la validación."""
    df_extraido, diagnosticos = procesar_todos_los_pdf(DIR_PDF, RUTA_REF)
    RUTA_SALIDA_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_extraido.to_csv(RUTA_SALIDA_CSV, index=False)

    tabla_val, tabla_anual, cobertura = evaluar_validacion(df_extraido, RUTA_REF)
    escribir_reporte_validacion(
        df_extraido, tabla_val, tabla_anual, cobertura, diagnosticos, RUTA_REPORTE_MD
    )

    print(f"Extraídas {len(df_extraido)} filas -> {RUTA_SALIDA_CSV}")
    print("\nCobertura (días únicos por estación y año):")
    print(cobertura.to_string())
    print("\nValidación (2016-2025):")
    print(tabla_val.to_string(index=False))
    print(f"\nIncidencias registradas ({len(diagnosticos)}):")
    for d in diagnosticos:
        print(" -", d)


if __name__ == "__main__":
    main()
