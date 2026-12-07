# Validación de extracción de niveles INAMEH (PDF)

## Resumen general
- Filas extraídas totales (`inameh_extraido.csv`): **15,172**
- Pares únicos `(fecha, estacion)`: **7,873**
- Archivos PDF que aportaron registros: **90**
- Distribución por `tipo_fuente`: {'grafico': 12956, 'tabla_boletin': 1684, 'tabla_pronostico': 532}

## Cobertura extraída por estación y año (días únicos)

| estacion | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ayacucho | 179 | 0 | 0 | 205 | 277 | 365 | 62 | 85 | 364 | 341 |
| Caicara | 179 | 0 | 0 | 0 | 289 | 365 | 62 | 364 | 365 | 341 |
| Ciudad_Bolivar | 240 | 192 | 0 | 200 | 322 | 228 | 62 | 364 | 107 | 68 |
| Palua | 160 | 0 | 332 | 206 | 273 | 228 | 99 | 285 | 329 | 335 |

## Validación contra `data/niveles_reales_1981_2025.csv` (2016–2025)

Métricas calculadas sobre fechas únicas por `(estacion, tipo_fuente)` (mediana cuando hay varias capturas del mismo día). El sesgo es `extraido - real`; la prueba de desfase desplaza las fechas extraídas en `-1` o `+1` día y compara el MAE resultante.

| estacion | tipo_fuente | n | MAE_m | sesgo_m | pct_abs_gt_10cm | MAE_menos1d | MAE_mas1d | desfase_optimo_d | mejora_desfase |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ayacucho | grafico | 1139 | 0.0358 | -0.0084 | 13.17 | 0.0391 | 0.1008 | 0 | No |
| Ayacucho | tabla_pronostico | 140 | 0.0231 | -0.0033 | 7.1400 | 0.0388 | 0.0791 | 0 | No |
| Ayacucho | tabla_boletin | 226 | 0.0565 | 0.0101 | 25.22 | 0.0158 | 0.1264 | -1 | Sí |
| Caicara | grafico | 1225 | 0.0158 | -0.0062 | 3.4300 | 0.0603 | 0.0856 | 0 | No |
| Caicara | tabla_pronostico | 106 | 0.0245 | 0.0164 | 2.8300 | 0.0507 | 0.0966 | 0 | No |
| Caicara | tabla_boletin | 225 | 0.0136 | 0.0047 | 2.2200 | 0.0624 | 0.0869 | 0 | No |
| Ciudad_Bolivar | grafico | 1529 | 0.0097 | -0.0011 | 2.3500 | 0.0868 | 0.0871 | 0 | No |
| Ciudad_Bolivar | tabla_pronostico | 152 | 0.0041 | 0.0014 | 1.9700 | 0.0952 | 0.0957 | 0 | No |
| Ciudad_Bolivar | tabla_boletin | 235 | 0.0019 | -0.0002 | 0.4300 | 0.0835 | 0.0846 | 0 | No |
| Palua | grafico | 1528 | 0.1944 | -0.1666 | 45.88 | 0.2011 | 0.2416 | 0 | No |
| Palua | tabla_boletin | 235 | 0.3074 | -0.2969 | 71.06 | 0.3183 | 0.3198 | 0 | No |

## Desglose anual de validación y detección de desfases (2016–2025)

Permite distinguir la precisión intrínseca de la extracción (MAE < 1 cm en años alineados) de anomalías propias de la serie de referencia en años específicos (desfase de −1 día en Ayacucho 2021–2022, Caicara 2021 y Palúa 2024; salto de datum de ≈ −0,43 m en Palúa 2020–2022).

| estacion | anio | n | MAE_m | sesgo_m | MAE_menos1d | MAE_mas1d | desfase_optimo_d |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ayacucho | 2017 | 179 | 0.0052 | -0.0012 | 0.0772 | 0.0771 | 0 |
| Ayacucho | 2020 | 205 | 0.0034 | -0.0006 | 0.0740 | 0.0742 | 0 |
| Ayacucho | 2021 | 277 | 0.0590 | -0.0264 | 0.0200 | 0.1261 | -1 |
| Ayacucho | 2022 | 365 | 0.0632 | -0.0025 | 0.0122 | 0.1300 | -1 |
| Ayacucho | 2023 | 62 | 0.0006 | -0.0003 | 0.0431 | 0.0460 | 0 |
| Ayacucho | 2024 | 85 | 0.0047 | 0.0014 | 0.0380 | 0.0392 | 0 |
| Ayacucho | 2025 | 55 | 0.0038 | -0.0028 | 0.0642 | 0.0627 | 0 |
| Caicara | 2017 | 179 | 0.0065 | 0.0013 | 0.0859 | 0.0902 | 0 |
| Caicara | 2021 | 289 | 0.0525 | -0.0309 | 0.0174 | 0.1168 | -1 |
| Caicara | 2022 | 365 | 0.0038 | 0.0006 | 0.0689 | 0.0701 | 0 |
| Caicara | 2023 | 62 | 0.0047 | 0.0002 | 0.0584 | 0.0640 | 0 |
| Caicara | 2024 | 364 | 0.0042 | 0.0017 | 0.0773 | 0.0814 | 0 |
| Caicara | 2025 | 55 | 0.0036 | -0.0015 | 0.0592 | 0.0626 | 0 |
| Ciudad_Bolivar | 2017 | 240 | 0.0117 | 0.0041 | 0.0944 | 0.0919 | 0 |
| Ciudad_Bolivar | 2018 | 192 | 0.0083 | -0.0045 | 0.0948 | 0.0951 | 0 |
| Ciudad_Bolivar | 2020 | 200 | 0.0071 | -0.0012 | 0.0737 | 0.0761 | 0 |
| Ciudad_Bolivar | 2021 | 322 | 0.0106 | -0.0024 | 0.0841 | 0.0821 | 0 |
| Ciudad_Bolivar | 2022 | 228 | 0.0152 | 0.0013 | 0.1016 | 0.1021 | 0 |
| Ciudad_Bolivar | 2023 | 62 | 0.0002 | -0.0002 | 0.0519 | 0.0511 | 0 |
| Ciudad_Bolivar | 2024 | 364 | 0.0059 | -0.0020 | 0.0854 | 0.0871 | 0 |
| Ciudad_Bolivar | 2025 | 55 | 0.0037 | -0.0005 | 0.0686 | 0.0726 | 0 |
| Palua | 2017 | 160 | 0.0159 | 0.0047 | 0.0775 | 0.0725 | 0 |
| Palua | 2019 | 332 | 0.0320 | -0.0195 | 0.1008 | 0.1124 | 0 |
| Palua | 2020 | 205 | 0.3448 | -0.3023 | 0.3253 | 0.3637 | -1 |
| Palua | 2021 | 273 | 0.4528 | -0.4342 | 0.4404 | 0.4713 | -1 |
| Palua | 2022 | 228 | 0.4325 | -0.4325 | 0.4307 | 0.4352 | 0 |
| Palua | 2023 | 99 | 0.0312 | -0.0050 | 0.0640 | 0.0808 | 0 |
| Palua | 2024 | 285 | 0.0773 | -0.0163 | 0.0317 | 0.1316 | -1 |
| Palua | 2025 | 27 | 0.0279 | 0.0212 | 0.0510 | 0.0494 | 0 |

## Incidencias y decisiones registradas durante la extracción

- 20210911143820__Boletin_Hidrologico_Mensual_Agosto.pdf: corregido mes de fechas en tabla (07/2021 -> 08/2021 según título del boletín).
- 20210916184925__Boletin_Hidrologico_Mensual_Agosto.pdf: PDF corrupto omitido (errores de flujo MuPDF que truncan dígitos repetidos).
- 20211004164558__Boletin_Hidrologico_Mensual_Septiembre.pdf: corregido mes de fechas en tabla (07/2021 -> 09/2021 según título del boletín).
- 20211019043917__Boletin_Hidrologico_Mensual_Septiembre.pdf: PDF corrupto omitido (errores de flujo MuPDF que truncan dígitos repetidos).
- 20211103120236__Boletin_Hidrologico_Mensual_Septiembre.pdf: corregido mes de fechas en tabla (07/2021 -> 09/2021 según título del boletín).
- 20220120131833__Boletin_Hidrologico_Mensual_Diciembre.pdf: PDF corrupto omitido (errores de flujo MuPDF que truncan dígitos repetidos).
- 20220802114752__Boletin_Hidrologico_Mensual_Junio.pdf: sin tabla diaria de boletín mensual (posible alerta u otro formato).
- 20261207190410__Rio_Orinoco_en_Palua.pdf (Palua 2025): descartados 8 días por racha plana sospechosa al inicio de la curva.
