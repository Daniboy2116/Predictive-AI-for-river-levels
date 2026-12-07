import copy
import random

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.configuracion import (
    ESTACIONES_OBJETIVO,
    HORIZONTE_MAXIMO,
    HORIZONTES,
    REENTRENAR_CON_VALIDACION,
    SEMILLA,
)
from src.evaluate import armar_predicciones, evaluar_y_guardar
from src.preprocessing import cambio_a_nivel, cargar_datos, preparar_datos, preparar_ventanas

LONGITUD_VENTANA = 60
MAXIMO_HORIZONTE = HORIZONTE_MAXIMO
EPOCAS_MAXIMAS = 150
TAMANO_LOTE = 64
TASA_APRENDIZAJE = 0.001
PACIENCIA = 10
DIAS_ATAJO = 31

NOMBRES_REDES = ["LSTM", "CNN1D", "Transformer"]

# Las redes se entrenan en la tarjeta gráfica si hay una disponible (mucho más rápido); los resultados pueden
# diferir en decimales respecto a la CPU por el orden de las operaciones en coma flotante.
# Cada red se entrena con varias semillas y se promedian sus predicciones: una sola semilla daba diferencias
# de hasta 2 cm entre corridas idénticas.
SEMILLAS_REDES = [SEMILLA, SEMILLA + 1, SEMILLA + 2, SEMILLA + 3, SEMILLA + 4]
DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RedLSTM(nn.Module):
    def __init__(self, numero_canales: int, numero_salidas: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size=numero_canales, hidden_size=64, num_layers=2,
                            batch_first=True, dropout=0.1)
        self.capa_densa = nn.Linear(64, 64)
        self.activacion = nn.ReLU()
        self.capa_salida = nn.Linear(64, numero_salidas)

    def forward(self, x):
        # [JUSTIFICACIÓN]: la LSTM de cuDNN con dropout entre capas hace que Python falle al cerrarse en Windows
        # (código 0xC0000409, PyTorch 2.14 + CUDA 13), y main.py --rango ambos se corta tras el primer rango.
        # Sin cuDNN la LSTM sigue corriendo en la GPU con la implementación nativa de PyTorch.
        with torch.backends.cudnn.flags(enabled=False):
            salidas_lstm, _ = self.lstm(x)
        ultimo_dia = salidas_lstm[:, -1, :]
        h = self.activacion(self.capa_densa(ultimo_dia))
        return self.capa_salida(h)


class BloqueConvolucionCausal(nn.Module):
    def __init__(self, canales_entrada: int, canales_salida: int, dilatacion: int):
        super().__init__()
        tamano_nucleo = 3
        relleno_izquierdo = (tamano_nucleo - 1) * dilatacion
        self.relleno = nn.ConstantPad1d((relleno_izquierdo, 0), 0.0)
        self.convolucion = nn.Conv1d(canales_entrada, canales_salida, kernel_size=tamano_nucleo,
                                     dilation=dilatacion)
        self.activacion = nn.ReLU()

    def forward(self, x):
        return self.activacion(self.convolucion(self.relleno(x)))


class RedCNN1D(nn.Module):
    def __init__(self, numero_canales: int, numero_salidas: int):
        super().__init__()
        self.bloque1 = BloqueConvolucionCausal(numero_canales, 32, dilatacion=1)
        self.bloque2 = BloqueConvolucionCausal(32, 32, dilatacion=2)
        self.pooling1 = nn.MaxPool1d(kernel_size=2)
        self.bloque3 = BloqueConvolucionCausal(32, 32, dilatacion=4)
        self.pooling2 = nn.MaxPool1d(kernel_size=2)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.capa_densa = nn.Linear(32, 64)
        self.activacion = nn.ReLU()
        self.capa_salida = nn.Linear(64, numero_salidas)

    def forward(self, x):
        h = x.permute(0, 2, 1)
        h = self.bloque1(h)
        h = self.bloque2(h)
        h = self.pooling1(h)
        h = self.bloque3(h)
        h = self.pooling2(h)
        h = self.global_pool(h).squeeze(-1)
        h = self.activacion(self.capa_densa(h))
        return self.capa_salida(h)


class RedTransformer(nn.Module):
    def __init__(self, numero_canales: int, numero_salidas: int):
        super().__init__()
        dimension = 32
        self.embedding = nn.Linear(numero_canales, dimension)
        self.posicion = nn.Parameter(torch.zeros(1, LONGITUD_VENTANA, dimension))
        capa_encoder = nn.TransformerEncoderLayer(d_model=dimension, nhead=4, dim_feedforward=64,
                                                  dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(capa_encoder, num_layers=2, enable_nested_tensor=False)
        self.capa_densa = nn.Linear(dimension, 64)
        self.activacion = nn.ReLU()
        self.capa_salida = nn.Linear(64, numero_salidas)

    def forward(self, x):
        h = self.embedding(x) + self.posicion
        h = self.encoder(h)
        ultimo_dia = h[:, -1, :]
        h = self.activacion(self.capa_densa(ultimo_dia))
        return self.capa_salida(h)


def crear_red(nombre_red: str, numero_canales: int, numero_salidas: int) -> nn.Module:
    if nombre_red == "LSTM":
        return RedLSTM(numero_canales, numero_salidas)
    if nombre_red == "CNN1D":
        return RedCNN1D(numero_canales, numero_salidas)
    if nombre_red == "Transformer":
        return RedTransformer(numero_canales, numero_salidas)
    raise ValueError(f"Red desconocida: {nombre_red}")


class RedConAtajoLineal(nn.Module):
    def __init__(self, red: nn.Module, numero_canales: int, numero_salidas: int):
        super().__init__()
        self.red = red
        self.atajo = nn.Linear(DIAS_ATAJO * numero_canales, numero_salidas)
        nn.init.zeros_(self.red.capa_salida.weight)
        nn.init.zeros_(self.red.capa_salida.bias)

    def forward(self, x):
        dias_recientes = x[:, -DIAS_ATAJO:, :]
        entrada_atajo = dias_recientes.reshape(x.shape[0], -1)
        return self.atajo(entrada_atajo) + self.red(x)


def fijar_semilla(semilla: int = SEMILLA) -> None:
    """Fija las semillas aleatorias de Python, NumPy y PyTorch para reproducibilidad."""
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)


def construir_modelo(nombre_red: str, numero_canales: int, numero_salidas: int) -> RedConAtajoLineal:
    """Crea la arquitectura neuronal solicitada envuelta con el atajo lineal."""
    red = crear_red(nombre_red, numero_canales, numero_salidas)
    return RedConAtajoLineal(red, numero_canales, numero_salidas)


def escalar_epocas(mejor_epoca: int, n_train: int, n_val: int) -> int:
    """Escala la mejor época proporcionalmente al tamaño de train + val."""
    if mejor_epoca <= 0:
        return 0
    factor = (n_train + n_val) / n_train
    return max(1, round(mejor_epoca * factor))


def _ejecutar_epoca(
    modelo: nn.Module,
    optimizador: torch.optim.Optimizer,
    funcion_perdida: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    generador: torch.Generator,
) -> None:
    """Ejecuta una época de descenso por lotes sobre (x, y)."""
    numero_muestras = len(x)
    modelo.train()
    orden_aleatorio = torch.randperm(numero_muestras, generator=generador)
    for inicio in range(0, numero_muestras, TAMANO_LOTE):
        indices_lote = orden_aleatorio[inicio:inicio + TAMANO_LOTE]
        optimizador.zero_grad()
        prediccion_lote = modelo(x[indices_lote])
        perdida = funcion_perdida(prediccion_lote, y[indices_lote])
        perdida.backward()
        optimizador.step()


def _configurar_etapa(modelo: RedConAtajoLineal, entrenar_atajo: bool):
    """Activa los gradientes de la etapa indicada (atajo lineal o cuerpo neuronal)."""
    for parametro in modelo.red.parameters():
        parametro.requires_grad = not entrenar_atajo
    for parametro in modelo.atajo.parameters():
        parametro.requires_grad = entrenar_atajo
    if entrenar_atajo:
        return modelo.atajo.parameters()
    return modelo.red.parameters()


def entrenar(modelo: nn.Module, parametros, x_train: torch.Tensor, y_train: torch.Tensor,
             x_val: torch.Tensor, y_val: torch.Tensor, semilla: int = SEMILLA) -> tuple[int, float, int]:
    """Entrena con parada temprana sobre validación y devuelve (épocas_usadas, mejor_mse_val, mejor_época)."""
    funcion_perdida = nn.MSELoss()
    optimizador = torch.optim.Adam(parametros, lr=TASA_APRENDIZAJE, weight_decay=1e-4)
    generador = torch.Generator().manual_seed(semilla)

    prediccion_inicial = torch.from_numpy(predecir_por_lotes(modelo, x_val)).to(y_val.device)
    mejor_perdida_val = funcion_perdida(prediccion_inicial, y_val).item()
    mejores_pesos = copy.deepcopy(modelo.state_dict())
    epocas_sin_mejora = 0
    epocas_usadas = 0
    mejor_epoca = 0

    for epoca in range(EPOCAS_MAXIMAS):
        epocas_usadas = epoca + 1
        _ejecutar_epoca(modelo, optimizador, funcion_perdida, x_train, y_train, generador)

        prediccion_val = torch.from_numpy(predecir_por_lotes(modelo, x_val)).to(y_val.device)
        perdida_val = funcion_perdida(prediccion_val, y_val).item()

        if perdida_val < mejor_perdida_val:
            mejor_perdida_val = perdida_val
            mejores_pesos = copy.deepcopy(modelo.state_dict())
            epocas_sin_mejora = 0
            mejor_epoca = epoca + 1
        else:
            epocas_sin_mejora += 1
            if epocas_sin_mejora >= PACIENCIA:
                break

    modelo.load_state_dict(mejores_pesos)
    return epocas_usadas, mejor_perdida_val, mejor_epoca


def entrenar_epocas_fijas(
    modelo: nn.Module,
    parametros,
    x: torch.Tensor,
    y: torch.Tensor,
    numero_epocas: int,
    semilla: int = SEMILLA,
) -> None:
    """Entrena un número fijo de épocas sin parada temprana."""
    if numero_epocas <= 0:
        return
    funcion_perdida = nn.MSELoss()
    optimizador = torch.optim.Adam(parametros, lr=TASA_APRENDIZAJE, weight_decay=1e-4)
    generador = torch.Generator().manual_seed(semilla)
    for _ in range(numero_epocas):
        _ejecutar_epoca(modelo, optimizador, funcion_perdida, x, y, generador)


def entrenar_y_reentrenar_red(
    nombre_red: str,
    numero_canales: int,
    modelo_val: RedConAtajoLineal,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    estacion: str,
    numero_salidas: int = MAXIMO_HORIZONTE,
    semilla: int = SEMILLA,
) -> tuple[RedConAtajoLineal, RedConAtajoLineal]:
    """Entrena una red en train con parada temprana y, si aplica, reentrena otra nueva en train + val."""
    modelo_val.to(DISPOSITIVO)
    x_train = x_train.to(DISPOSITIVO)
    y_train = y_train.to(DISPOSITIVO)
    x_val = x_val.to(DISPOSITIVO)
    y_val = y_val.to(DISPOSITIVO)

    params_atajo = _configurar_etapa(modelo_val, entrenar_atajo=True)
    epocas_lineal, perdida_lineal, mejor_epoca_lineal = entrenar(modelo_val, params_atajo, x_train, y_train, x_val, y_val, semilla)

    params_red = _configurar_etapa(modelo_val, entrenar_atajo=False)
    epocas_red, perdida_red, mejor_epoca_red = entrenar(modelo_val, params_red, x_train, y_train, x_val, y_val, semilla)
    print(
        f"{estacion.ljust(15)} {nombre_red.ljust(12)} MSE val: atajo lineal {perdida_lineal:.4f} "
        f"({epocas_lineal} épocas, mejor {mejor_epoca_lineal}) -> red {perdida_red:.4f} "
        f"({epocas_red} épocas, mejor {mejor_epoca_red})",
        flush=True,
    )

    if not REENTRENAR_CON_VALIDACION:
        return modelo_val, modelo_val

    epocas_lineal_refit = escalar_epocas(mejor_epoca_lineal, len(x_train), len(x_val))
    epocas_red_refit = escalar_epocas(mejor_epoca_red, len(x_train), len(x_val))
    x_train_val = torch.cat([x_train, x_val], dim=0)
    y_train_val = torch.cat([y_train, y_val], dim=0)

    fijar_semilla(semilla)
    modelo_test = construir_modelo(nombre_red, numero_canales, numero_salidas).to(DISPOSITIVO)
    params_atajo_test = _configurar_etapa(modelo_test, entrenar_atajo=True)
    entrenar_epocas_fijas(modelo_test, params_atajo_test, x_train_val, y_train_val, epocas_lineal_refit, semilla)

    params_red_test = _configurar_etapa(modelo_test, entrenar_atajo=False)
    entrenar_epocas_fijas(modelo_test, params_red_test, x_train_val, y_train_val, epocas_red_refit, semilla)
    return modelo_val, modelo_test


def predecir_por_lotes(modelo: nn.Module, ventanas: torch.Tensor) -> np.ndarray:
    """Ejecuta inferencia en lotes sin cálculo de gradientes."""
    modelo.eval()
    dispositivo = next(modelo.parameters()).device
    partes = []
    with torch.no_grad():
        for inicio in range(0, len(ventanas), 1024):
            lote = ventanas[inicio:inicio + 1024].to(dispositivo)
            partes.append(modelo(lote).cpu().numpy())
    return np.concatenate(partes)


def _predecir_cambios_en_metros(
    modelo: nn.Module,
    ventanas: torch.Tensor,
    escalador_objetivo,
    origenes: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Predice los cambios escalados para todas las ventanas y los devuelve en metros por horizonte."""
    cambios_escalados = predecir_por_lotes(modelo, ventanas)
    cambios_metros = escalador_objetivo.inverse_transform(cambios_escalados)
    return pd.DataFrame(cambios_metros, index=origenes, columns=range(1, MAXIMO_HORIZONTE + 1))


def ejecutar_red_neuronal(niveles: pd.DataFrame, observados: pd.DataFrame, estacion: str,
                          nombre_red: str) -> dict:
    """Entrena y evalúa una arquitectura neuronal (LSTM, CNN1D o Transformer) para una estación."""
    # === Preparación de datos ===
    datos = preparar_ventanas(niveles, observados, estacion, LONGITUD_VENTANA, MAXIMO_HORIZONTE)
    ventanas = torch.tensor(datos["ventanas"])
    objetivos = torch.tensor(datos["cambios_escalados"])
    x_train = ventanas[datos["en_train"]]
    y_train = objetivos[datos["en_train"]]
    x_val = ventanas[datos["en_val"]]
    y_val = objetivos[datos["en_val"]]
    numero_canales = ventanas.shape[2]

    # [JUSTIFICACIÓN]: los pasos 2 a 4 se repiten con cada semilla de SEMILLAS_REDES y se promedian los cambios
    # predichos, porque una sola red varía demasiado de una corrida a otra.
    cambios_val_por_semilla = []
    cambios_test_por_semilla = []
    for semilla in SEMILLAS_REDES:
        fijar_semilla(semilla)

        # === Definición del modelo ===
        modelo_val = construir_modelo(nombre_red, numero_canales, MAXIMO_HORIZONTE)

        # === Entrenamiento ===
        # [JUSTIFICACIÓN]: con las mejores épocas obtenidas por parada temprana en validación, el helper
        # compartido reentrena una red nueva con la misma semilla sobre train + val para prueba y futuro,
        # conservando modelo_val (solo train) para las predicciones de validación.
        modelo_val, modelo_test = entrenar_y_reentrenar_red(
            nombre_red, numero_canales, modelo_val, x_train, y_train, x_val, y_val, estacion, semilla=semilla
        )

        # === Predicción + inversión de escala ===
        cambios_val = _predecir_cambios_en_metros(modelo_val, ventanas, datos["escalador_objetivo"], datos["origenes"])
        cambios_test = _predecir_cambios_en_metros(modelo_test, ventanas, datos["escalador_objetivo"], datos["origenes"])
        cambios_val_por_semilla.append(cambios_val)
        cambios_test_por_semilla.append(cambios_test)

    cambios_metros_val = sum(cambios_val_por_semilla) / len(cambios_val_por_semilla)
    cambios_metros_test = sum(cambios_test_por_semilla) / len(cambios_test_por_semilla)

    # === Evaluación ===
    predicciones_val = []
    predicciones_test = []
    for horizonte in HORIZONTES:
        tablas = preparar_datos(niveles, observados, estacion, horizonte)
        for conjunto in ["val", "test", "futuro"]:
            tabla = tablas["tabla_" + conjunto]
            if conjunto == "val":
                cambios_activos = cambios_metros_val
            else:
                cambios_activos = cambios_metros_test
            cambio_predicho = cambios_activos.loc[tabla.index, horizonte].to_numpy()
            nivel_predicho = cambio_a_nivel(tabla["nivel_actual"], cambio_predicho)
            resultado = armar_predicciones(tabla, nivel_predicho, estacion, nombre_red, horizonte)
            if conjunto == "val":
                predicciones_val.append(resultado)
            else:
                predicciones_test.append(resultado)

    return evaluar_y_guardar(estacion, nombre_red, pd.concat(predicciones_val), pd.concat(predicciones_test))


def ejecutar() -> None:
    niveles, observados = cargar_datos()
    for estacion in ESTACIONES_OBJETIVO:
        for nombre_red in NOMBRES_REDES:
            ejecutar_red_neuronal(niveles, observados, estacion, nombre_red)


if __name__ == "__main__":
    ejecutar()
