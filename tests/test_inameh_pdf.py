"""Pruebas unitarias rápidas para el extractor de PDFs de INAMEH (09_inameh_pdf.py)."""

import datetime as dt
import importlib.util
from pathlib import Path

import pytest

RUTA_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "auditoria"
    / "scripts"
    / "09_inameh_pdf.py"
)
_SPEC = importlib.util.spec_from_file_location("inameh_pdf", RUTA_SCRIPT)
inameh = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(inameh)


def test_parsear_tabla_pronostico_observados_vs_pronosticados():
    """Solo conserva fechas <= t0 con nivel registrado e ignora filas de pronóstico."""
    texto = """
    PRONÓSTICO A CORTO PLAZO
    NIVELES DIARIOS ORINOCO EN CAICARA
    Realizado el: 10/09/2021 Validez del Pronóstico Desde: 11/09/2021
    Por: Ing. Karla Mata Hasta: 23/09/2021
    Fecha Nivel Registrado Pronóstico Máximo Medio Mínimo
    08/09/2021 33,74 35,80 33,40 31,70
    09/09/2021 33,68 35,75 33,36 31,62
    10/09/2021 33,62 33,62 33,62 33,62 35,70 33,32 31,55
    11/09/2021 33,55 33,70 33,40 35,66 33,29 31,50
    12/09/2021 33,48 33,68 33,30 35,61 33,26 31,45
    """
    filas = inameh.parsear_tabla_pronostico_texto(texto)
    assert filas == [
        (dt.date(2021, 9, 8), 33.74),
        (dt.date(2021, 9, 9), 33.68),
        (dt.date(2021, 9, 10), 33.62),
    ]


def test_parsear_tabla_pronostico_cuando_desde_es_anterior_a_realizado():
    """Si 'Desde' <= 'Realizado el', corta en 'Desde - 1' y omite filas de 6 columnas."""
    texto = """
    Realizado el: 30/03/2024 Validez del Pronóstico Desde: 26/03/2024
    24/03/2024 40,35 42,80 40,90 39,70
    25/03/2024 40,36 40,36 40,36 40,36 42,82 40,92 39,71
    26/03/2024 40,40 40,20 40,60 42,84 40,94 39,72
    27/03/2024 40,45 40,22 40,68 42,85 40,96 39,73
    """
    filas = inameh.parsear_tabla_pronostico_texto(texto)
    assert filas == [
        (dt.date(2024, 3, 24), 40.35),
        (dt.date(2024, 3, 25), 40.36),
    ]


def test_parsear_tabla_boletin_con_var_y_ceros():
    """Lee columnas con VAR, omite San Fernando/Caroní y descarta lecturas 0,00."""
    texto = """
    FECHA CIUDAD_BOLIVAR VAR SAN_FERNANDO VAR PUERTO_AYACUCHO VAR CAICARA VAR PALUA VAR CARONI VAR
    1/11/2026 9,99 -0,07 0,00 0,00 45,32 -0,01 28,26 -0,09 5,49 -0,04 6,26 -0,07
    8/11/2026 9,28 -0,10 0,00 0,00 44,92 -0,03 27,53 -0,12 0,00 -4,97 0,00 -5,60
    """
    filas = inameh.parsear_tabla_boletin_texto(texto)
    assert filas == [
        (dt.date(2026, 11, 1), "Ciudad_Bolivar", 9.99),
        (dt.date(2026, 11, 1), "Ayacucho", 45.32),
        (dt.date(2026, 11, 1), "Caicara", 28.26),
        (dt.date(2026, 11, 1), "Palua", 5.49),
        (dt.date(2026, 11, 8), "Ciudad_Bolivar", 9.28),
        (dt.date(2026, 11, 8), "Ayacucho", 44.92),
        (dt.date(2026, 11, 8), "Caicara", 27.53),
    ]


def test_parsear_tabla_boletin_orden_alternativo_sin_var():
    """Respeta el orden real de columnas cuando varía entre años (p. ej. 2022)."""
    texto = """
    FECHA PALUA CIUDAD BOLIVAR CAICARA PUERTO AYACUCHO SAN FERNANDO
    01/05/2022 3,41 6,74 25,62 44,33 39,59
    02/05/2022 0,00 6,96 25,78 44,45 39,87
    """
    filas = inameh.parsear_tabla_boletin_texto(texto)
    assert filas == [
        (dt.date(2022, 5, 1), "Palua", 3.41),
        (dt.date(2022, 5, 1), "Ciudad_Bolivar", 6.74),
        (dt.date(2022, 5, 1), "Caicara", 25.62),
        (dt.date(2022, 5, 1), "Ayacucho", 44.33),
        (dt.date(2022, 5, 2), "Ciudad_Bolivar", 6.96),
        (dt.date(2022, 5, 2), "Caicara", 25.78),
        (dt.date(2022, 5, 2), "Ayacucho", 44.45),
    ]


def test_calibrar_eje_y_exacta_y_con_atipico():
    """Ajusta linealmente posición Y -> nivel y tolera una etiqueta atípica aislada."""
    # En PDF, y crece hacia abajo: nivel = -0.1 * y + 40.0
    etiquetas = [
        (20.0, 200.0),
        (16.0, 240.0),
        (12.0, 280.0),
        (8.0, 320.0),
        (4.0, 360.0),
        (0.0, 400.0),
    ]
    a, b = inameh.calibrar_eje_y(etiquetas)
    assert a == pytest.approx(-0.1, abs=1e-9)
    assert b == pytest.approx(40.0, abs=1e-9)
    assert a * 250.0 + b == pytest.approx(15.0, abs=1e-9)

    # Con un punto espurio fuera de escala, mantiene la recta real
    con_atipico = etiquetas + [(99.0, 260.0)]
    a2, b2 = inameh.calibrar_eje_y(con_atipico)
    assert a2 == pytest.approx(-0.1, abs=1e-6)
    assert b2 == pytest.approx(40.0, abs=1e-6)


def test_calibrar_eje_y_rechaza_entradas_invalidas():
    """Falla explícitamente con menos de 2 etiquetas o pendiente no negativa."""
    with pytest.raises(ValueError):
        inameh.calibrar_eje_y([(10.0, 300.0)])
    with pytest.raises(ValueError):
        inameh.calibrar_eje_y([(0.0, 200.0), (20.0, 400.0)])


def test_filtrar_racha_plana_inicial():
    """Descarta >=5 días constantes al inicio que luego saltan, conservando curvas normales."""
    curva_mala = {
        0: 3.75, 1: 3.75, 2: 3.75, 3: 3.75, 4: 3.75, 5: 3.75,
        28: 2.10, 29: 2.08,
    }
    limpia, descartados = inameh.filtrar_racha_plana_inicial(curva_mala)
    assert descartados == 6
    assert limpia == {28: 2.10, 29: 2.08}

    curva_normal = {0: 4.10, 1: 4.10, 2: 4.10, 3: 4.08, 4: 4.05, 5: 4.00}
    limpia2, descartados2 = inameh.filtrar_racha_plana_inicial(curva_normal)
    assert descartados2 == 0
    assert limpia2 == curva_normal
