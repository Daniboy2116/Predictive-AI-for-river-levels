"""Niveles del Orinoco publicados por Protección Civil Venezuela en su canal público de Telegram.

Lee la vista web pública https://t.me/s/pcivil_venezuela (sin iniciar sesión) hacia atrás hasta marzo de 2025,
busca los partes de monitoreo del río ("... Ciudad Bolívar (Bolívar) 18,05 msnm ...") y guarda un valor por día
y estación en data/auditoria/telegram_pcivil.csv (fecha, estacion, nivel, mensaje).
La fecha es la de publicación en hora de Venezuela. Cubre sobre todo la crecida de 2025 (jul-oct).

Ejecutar:  python data/auditoria/scripts/10_telegram_pcivil.py
"""
import html
import re
import time
from pathlib import Path

import pandas as pd
import requests

CANAL = "pcivil_venezuela"
URL_CANAL = "https://t.me/s/" + CANAL
FECHA_LIMITE = "2025-03-01"  # Antes de esta fecha ya hay datos oficiales en niveles_reales_1981_2025.csv
RUTA_SALIDA = Path(__file__).resolve().parents[1] / "telegram_pcivil.csv"

# Cifra que sigue al nombre de cada estación, sin cruzar a la siguiente localidad (cada una empieza con 📍)
PATRONES = {
    "Ayacucho": r"Puerto Ayacucho[^0-9📍]{0,60}?(\d{2},\d{1,2})",
    "Caicara": r"Caicara del Orinoco[^0-9📍]{0,40}?(\d{2},\d{1,2})",
    "Ciudad_Bolivar": r"Ciudad Bol[ií]var[^0-9📍]{0,40}?(\d{1,2},\d{1,2})",
    "Palua": r"Pal[uú]a[^0-9📍]{0,40}?(\d{1,2},\d{1,2})",
}


def leer_pagina(antes: int | None) -> list[dict]:
    """Devuelve los mensajes (id, fecha ISO, texto plano) de una página del canal anterior al id dado."""
    url = URL_CANAL if antes is None else URL_CANAL + "?before=" + str(antes)
    pagina = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"}).text
    bloques = re.findall(r'data-post="' + CANAL + r'/(\d+)"(.*?)(?=data-post="' + CANAL + r'/|\Z)', pagina, re.S)
    mensajes = []
    for identificador, cuerpo in bloques:
        fecha = re.search(r'<time datetime="([^"]+)"', cuerpo)
        texto = re.search(r"tgme_widget_message_text[^>]*>(.*?)</div>", cuerpo, re.S)
        if fecha is None or texto is None:
            continue
        limpio = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", texto.group(1))).split())
        mensajes.append({"id": int(identificador), "fecha": fecha.group(1), "texto": limpio})
    return mensajes


def extraer_niveles(mensajes: list[dict]) -> pd.DataFrame:
    """Convierte los partes con 'msnm' en filas (fecha local, estacion, nivel, mensaje)."""
    filas = []
    for mensaje in mensajes:
        if "msnm" not in mensaje["texto"]:
            continue
        fecha = pd.Timestamp(mensaje["fecha"]).tz_convert("America/Caracas").date()
        for estacion, patron in PATRONES.items():
            encontrado = re.search(patron, mensaje["texto"])
            if encontrado:
                filas.append((fecha, estacion, float(encontrado.group(1).replace(",", ".")), mensaje["id"]))
    tabla = pd.DataFrame(filas, columns=["fecha", "estacion", "nivel", "mensaje"])
    return tabla.drop_duplicates(["fecha", "estacion", "nivel"]).sort_values(["estacion", "fecha"])


def main() -> None:
    """Recorre el canal hacia atrás y guarda los niveles encontrados."""
    mensajes = []
    antes = None
    while True:
        pagina = leer_pagina(antes)
        if not pagina:
            break
        mensajes.extend(pagina)
        antes = min(mensaje["id"] for mensaje in pagina)
        if min(mensaje["fecha"] for mensaje in pagina) < FECHA_LIMITE:
            break
        time.sleep(1)
    tabla = extraer_niveles(mensajes)
    conflictos = tabla[tabla.duplicated(["fecha", "estacion"], keep=False)]
    if not conflictos.empty:
        raise ValueError("Dos niveles distintos el mismo día:\n" + conflictos.to_string())
    tabla.to_csv(RUTA_SALIDA, index=False)
    print(len(mensajes), "mensajes leídos;", tabla.groupby("estacion").size().to_dict(), "->", RUTA_SALIDA)


if __name__ == "__main__":
    main()
