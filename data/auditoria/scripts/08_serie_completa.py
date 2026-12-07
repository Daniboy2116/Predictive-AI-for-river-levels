"""Une la serie auditada de 1981-2008 con niveles_reales.xlsx (2009-2025) en data/niveles_reales_1981_2025.csv.

1981-2008 sale de dataset_real_1935_2025.csv sin los días aberrantes (dias_b_eliminar.csv).
2009-2025 se copia tal cual de niveles_reales.xlsx (ya trae anulados los 10 días de enero de 2019 de Ciudad Bolívar).
"""
from pathlib import Path

import pandas as pd

DATOS = Path(__file__).resolve().parents[2]

antigua = pd.read_csv(DATOS / "auditoria" / "dataset_real_1935_2025.csv", index_col=0, parse_dates=True)
for fila in pd.read_csv(DATOS / "auditoria" / "dias_b_eliminar.csv", parse_dates=["fecha"]).itertuples():
    antigua.loc[fila.fecha, fila.estacion] = float("nan")

reciente = pd.read_excel(DATOS / "niveles_reales.xlsx", sheet_name="Niveles",
                         usecols=["Fecha", "Ayacucho", "Caicara", "Ciudad_Bolivar", "Palua"])
reciente = reciente.set_index("Fecha").sort_index().loc[:"2025-02-24"]

serie = pd.concat([antigua.loc["1981-01-01":"2008-12-31"], reciente]).asfreq("D")
serie.index.name = "Fecha"
serie.round(4).to_csv(DATOS / "niveles_reales_1981_2025.csv")
print(serie.shape, serie.index.min().date(), serie.index.max().date(), serie.isna().sum().to_dict())
