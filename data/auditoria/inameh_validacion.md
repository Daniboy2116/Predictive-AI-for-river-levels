# Validación de extracción de niveles INAMEH (PDF)

## Resumen general
- Filas extraídas totales (`inameh_extraido.csv`): **28,189**
- Pares únicos `(fecha, estacion)`: **9,245**
- Archivos PDF que aportaron registros: **163**
- Distribución por `tipo_fuente`: {'grafico': 24055, 'tabla_boletin': 3089, 'tabla_pronostico': 1045}

## Cobertura extraída por estación y año (días únicos)

| estacion | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ayacucho | 179 | 0 | 0 | 320 | 327 | 365 | 160 | 285 | 364 | 341 |
| Caicara | 179 | 0 | 0 | 0 | 293 | 365 | 157 | 364 | 365 | 341 |
| Ciudad_Bolivar | 240 | 192 | 0 | 320 | 354 | 365 | 160 | 364 | 107 | 178 |
| Palua | 160 | 0 | 332 | 320 | 273 | 365 | 160 | 285 | 329 | 336 |

## Validación contra `data/niveles_reales_1981_2025.csv` (2016–2025)

Métricas calculadas sobre fechas únicas por `(estacion, tipo_fuente)` (mediana cuando hay varias capturas del mismo día). El sesgo es `extraido - real`; la prueba de desfase desplaza las fechas extraídas en `-1` o `+1` día y compara el MAE resultante.

| estacion | tipo_fuente | n | MAE_m | sesgo_m | pct_abs_gt_10cm | MAE_menos1d | MAE_mas1d | desfase_optimo_d | mejora_desfase |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ayacucho | grafico | 1553 | 0.0273 | -0.0065 | 9.5300 | 0.0485 | 0.0940 | 0 | No |
| Ayacucho | tabla_pronostico | 243 | 0.0333 | 0.0129 | 15.64 | 0.0354 | 0.0989 | 0 | No |
| Ayacucho | tabla_boletin | 359 | 0.5955 | -0.5535 | 33.15 | 0.5976 | 0.6471 | 0 | No |
| Caicara | grafico | 1321 | 0.0152 | -0.0057 | 3.4100 | 0.0601 | 0.0837 | 0 | No |
| Caicara | tabla_pronostico | 171 | 0.0178 | 0.0097 | 2.3400 | 0.0545 | 0.0839 | 0 | No |
| Caicara | tabla_boletin | 292 | 0.0111 | 0.0031 | 1.7100 | 0.0727 | 0.0911 | 0 | No |
| Ciudad_Bolivar | grafico | 1938 | 0.0088 | -0.0008 | 1.9600 | 0.0823 | 0.0830 | 0 | No |
| Ciudad_Bolivar | tabla_pronostico | 281 | 0.0025 | 0.0005 | 1.0700 | 0.0846 | 0.0846 | 0 | No |
| Ciudad_Bolivar | tabla_boletin | 364 | 0.0048 | 0.0029 | 1.3700 | 0.0921 | 0.0938 | 0 | No |
| Palua | grafico | 1832 | 0.2346 | -0.2114 | 54.59 | 0.2437 | 0.2707 | 0 | No |
| Palua | tabla_boletin | 302 | 0.2786 | -0.2691 | 65.23 | 0.2675 | 0.3100 | -1 | Sí |

## Desglose anual de validación y detección de desfases (2016–2025)

Permite distinguir la precisión intrínseca de la extracción (MAE < 1 cm en años alineados) de anomalías propias de la serie de referencia en años específicos (desfase de −1 día en Ayacucho 2021–2022, Caicara 2021 y Palúa 2024; salto de datum de ≈ −0,43 m en Palúa 2020–2022).

| estacion | anio | n | MAE_m | sesgo_m | MAE_menos1d | MAE_mas1d | desfase_optimo_d |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ayacucho | 2017 | 179 | 0.0052 | -0.0012 | 0.0772 | 0.0771 | 0 |
| Ayacucho | 2020 | 320 | 0.0039 | -0.0010 | 0.0715 | 0.0710 | 0 |
| Ayacucho | 2021 | 327 | 0.4006 | -0.3613 | 0.3663 | 0.4587 | -1 |
| Ayacucho | 2022 | 365 | 0.0631 | -0.0025 | 0.0122 | 0.1299 | -1 |
| Ayacucho | 2023 | 160 | 0.0018 | -0.0003 | 0.0635 | 0.0632 | 0 |
| Ayacucho | 2024 | 285 | 0.0042 | 0.0003 | 0.0774 | 0.0794 | 0 |
| Ayacucho | 2025 | 55 | 0.0039 | -0.0017 | 0.0636 | 0.0633 | 0 |
| Caicara | 2017 | 179 | 0.0065 | 0.0013 | 0.0859 | 0.0902 | 0 |
| Caicara | 2021 | 293 | 0.0522 | -0.0297 | 0.0176 | 0.1157 | -1 |
| Caicara | 2022 | 365 | 0.0040 | 0.0007 | 0.0690 | 0.0701 | 0 |
| Caicara | 2023 | 157 | 0.0045 | -0.0001 | 0.0764 | 0.0786 | 0 |
| Caicara | 2024 | 364 | 0.0043 | 0.0016 | 0.0772 | 0.0814 | 0 |
| Caicara | 2025 | 55 | 0.0036 | -0.0021 | 0.0594 | 0.0624 | 0 |
| Ciudad_Bolivar | 2017 | 240 | 0.0117 | 0.0041 | 0.0944 | 0.0919 | 0 |
| Ciudad_Bolivar | 2018 | 192 | 0.0083 | -0.0045 | 0.0948 | 0.0951 | 0 |
| Ciudad_Bolivar | 2020 | 320 | 0.0071 | 0.0003 | 0.0708 | 0.0742 | 0 |
| Ciudad_Bolivar | 2021 | 354 | 0.0129 | 0.0008 | 0.0844 | 0.0843 | 0 |
| Ciudad_Bolivar | 2022 | 365 | 0.0115 | 0.0006 | 0.0873 | 0.0882 | 0 |
| Ciudad_Bolivar | 2023 | 160 | 0.0025 | -0.0003 | 0.0837 | 0.0812 | 0 |
| Ciudad_Bolivar | 2024 | 364 | 0.0059 | -0.0020 | 0.0854 | 0.0871 | 0 |
| Ciudad_Bolivar | 2025 | 55 | 0.0037 | -0.0005 | 0.0686 | 0.0726 | 0 |
| Palua | 2017 | 160 | 0.0159 | 0.0047 | 0.0775 | 0.0725 | 0 |
| Palua | 2019 | 332 | 0.0320 | -0.0195 | 0.1008 | 0.1124 | 0 |
| Palua | 2020 | 319 | 0.3804 | -0.3529 | 0.3751 | 0.3864 | 0 |
| Palua | 2021 | 273 | 0.4530 | -0.4343 | 0.4406 | 0.4715 | -1 |
| Palua | 2022 | 365 | 0.4325 | -0.4325 | 0.4340 | 0.4316 | 0 |
| Palua | 2023 | 160 | 0.0600 | -0.0413 | 0.0447 | 0.1312 | -1 |
| Palua | 2024 | 285 | 0.0773 | -0.0163 | 0.0317 | 0.1316 | -1 |
| Palua | 2025 | 27 | 0.0276 | 0.0204 | 0.0508 | 0.0490 | 0 |

## Incidencias y decisiones registradas durante la extracción

- 20210904200311__Boletin_Hidrologico_Mensual_Agosto.pdf: corregido mes de fechas en tabla (07/2021 -> 08/2021 según título del boletín).
- 20210911143820__Boletin_Hidrologico_Mensual_Agosto.pdf: corregido mes de fechas en tabla (07/2021 -> 08/2021 según título del boletín).
- 20210916184925__Boletin_Hidrologico_Mensual_Agosto.pdf: PDF corrupto omitido (errores de flujo MuPDF que truncan dígitos repetidos).
- 20211004164558__Boletin_Hidrologico_Mensual_Septiembre.pdf: corregido mes de fechas en tabla (07/2021 -> 09/2021 según título del boletín).
- 20211019043917__Boletin_Hidrologico_Mensual_Septiembre.pdf: PDF corrupto omitido (errores de flujo MuPDF que truncan dígitos repetidos).
- 20211103120236__Boletin_Hidrologico_Mensual_Septiembre.pdf: corregido mes de fechas en tabla (07/2021 -> 09/2021 según título del boletín).
- 20220118052941__Boletin_Hidrologico_Mensual_Diciembre.pdf: PDF corrupto omitido (errores de flujo MuPDF que truncan dígitos repetidos).
- 20220120131833__Boletin_Hidrologico_Mensual_Diciembre.pdf: PDF corrupto omitido (errores de flujo MuPDF que truncan dígitos repetidos).
- 20220524111859__Boletin_Hidrologico_Mensual_Marzo.pdf: PDF corrupto omitido (errores de flujo MuPDF que truncan dígitos repetidos).
- 20220802114752__Boletin_Hidrologico_Mensual_Junio.pdf: sin tabla diaria de boletín mensual (posible alerta u otro formato).
- 20220814113932__Boletin_Hidrologico_Mensual_Junio.pdf: sin tabla diaria de boletín mensual (posible alerta u otro formato).
- 20220819200226__Boletin_Hidrologico_Mensual_Junio.pdf: sin tabla diaria de boletín mensual (posible alerta u otro formato).
- 20221007113352__Boletin_Hidrologico_Mensual_Agosto.pdf: PDF corrupto omitido (errores de flujo MuPDF que truncan dígitos repetidos).
- 20230529054017__Boletin_Hidrologico_Mensual_Abril_2023.pdf: PDF corrupto omitido (errores de flujo MuPDF que truncan dígitos repetidos).
- 20231001160936__Boletin_Hidrologico_Mensual_AGOSTO_2023.pdf: PDF corrupto omitido (errores de flujo MuPDF que truncan dígitos repetidos).
- 20260807221925__Rio_Orinoco_en_Palua.pdf (Palua 2025): descartados 8 días por racha plana sospechosa al inicio de la curva.
- 20261010190952__Rio_Orinoco_en_Palua.pdf (Palua 2025): descartados 8 días por racha plana sospechosa al inicio de la curva.
- 20261207190410__Rio_Orinoco_en_Palua.pdf (Palua 2025): descartados 8 días por racha plana sospechosa al inicio de la curva.
- 20261207192000__Rio_Orinoco_en_Palua.pdf (Palua 2025): descartados 8 días por racha plana sospechosa al inicio de la curva.
