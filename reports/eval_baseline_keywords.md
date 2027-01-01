# Evaluación: `baseline:keywords`

Datos: `data/labeled_tickets.csv` · 100 tickets · fallos de clasificación: 0

## Resumen

| Métrica | Valor |
|---|---|
| Precisión (accuracy) de categoría | **50.0%** |
| Macro-F1 de categoría | 0.417 |
| Accuracy de prioridad | 40.0% |
| Prioridad a ±1 nivel | 90.0% |
| Auto-aprobados (umbral 0.75) | 34.0% |
| Accuracy en auto-aprobados | 55.9% |
| Enviados a revisión humana | 66.0% |
| Latencia p50 / p95 | 0.0 s / 0.0 s |

## Por categoría

| Categoría | Precision | Recall | F1 | Soporte |
|---|---|---|---|---|
| billing | 0.80 | 0.80 | 0.80 | 10 |
| technical | 0.72 | 0.47 | 0.57 | 49 |
| account | 0.33 | 1.00 | 0.50 | 1 |
| feature_request | 0.14 | 0.40 | 0.21 | 5 |
| shipping | 0.00 | 0.00 | 0.00 | 0 |
| other | 0.39 | 0.46 | 0.42 | 35 |

## Matriz de confusión (filas = real, columnas = predicho)

| | billing | technical | account | feature_request | shipping | other |
|---|---|---|---|---|---|---|
| **billing** | 8 | 1 | 0 | 1 | 0 | 0 |
| **technical** | 0 | 23 | 2 | 1 | 0 | 23 |
| **account** | 0 | 0 | 1 | 0 | 0 | 0 |
| **feature_request** | 0 | 1 | 0 | 2 | 0 | 2 |
| **shipping** | 0 | 0 | 0 | 0 | 0 | 0 |
| **other** | 2 | 7 | 0 | 10 | 0 | 16 |
