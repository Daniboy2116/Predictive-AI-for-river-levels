"""Genera las gráficas (PNG) de la presentación de defensa a partir de los datos reales y outputs/completo."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OSCURO, CLARO, NARANJA, AZUL, GRIS = "#12302F", "#F6F3EA", "#D9822B", "#2F7F8F", "#8A9A97"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 22, "axes.edgecolor": GRIS,
                     "axes.labelcolor": OSCURO, "xtick.color": OSCURO, "ytick.color": OSCURO,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": CLARO, "axes.facecolor": CLARO})
SAL = "presentacion/imagenes/"

# 1) Pulso anual de inundación en Ciudad Bolívar
d = pd.read_csv("data/niveles_reales_1981_2025.csv", parse_dates=["Fecha"], index_col="Fecha")
cb = d["Ciudad_Bolivar"].dropna()
clim = cb.groupby(cb.index.day_of_year).mean().loc[1:365]
fig, ax = plt.subplots(figsize=(16, 7.5))
for anio, col, lw in [(2018, AZUL, 2.5), (2024, NARANJA, 2.5)]:
    s = cb[str(anio)]
    ax.plot(s.index.day_of_year, s.values, color=col, lw=lw, label=f"Año {anio}")
ax.plot(clim.index, clim.values, color=OSCURO, lw=5, label="Promedio 1981-2024")
meses = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
ax.set_xticks(meses, ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"])
ax.set_ylabel("Nivel del río (m)")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(SAL + "graf_pulso_anual.png", dpi=120); plt.close(fig)

# 2) Pronóstico a 14 días vs realidad (prueba, nunca vista por el modelo)
p = pd.read_csv("outputs/completo/predictions.csv", parse_dates=["Fecha"])
p = p[(p.Estacion == "Ciudad_Bolivar") & (p.Horizonte == 14) & (p.Observado)]
ens = p[p.Modelo == "Ensamble"].set_index("Fecha").sort_index()
per = p[p.Modelo == "Persistencia"].set_index("Fecha").sort_index()
ventana = slice("2022-01-01", "2023-06-30")
fig, ax = plt.subplots(figsize=(16, 7.5))
ax.plot(ens.loc[ventana].index, ens.loc[ventana, "Real"], color=OSCURO, lw=5, label="Nivel real")
ax.plot(ens.loc[ventana].index, ens.loc[ventana, "Prediccion"], color=NARANJA, lw=3, label="IA (dicho 14 días antes)")
ax.plot(per.loc[ventana].index, per.loc[ventana, "Prediccion"], color=GRIS, lw=2, ls="--", label="«Seguirá igual»")
ax.set_ylabel("Nivel del río (m)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
fig.tight_layout(); fig.savefig(SAL + "graf_pronostico.png", dpi=120); plt.close(fig)
print("ok")
