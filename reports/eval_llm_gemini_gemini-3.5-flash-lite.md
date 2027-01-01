# Evaluación: `llm:gemini:gemini-3.5-flash-lite`

Datos: `data/labeled_tickets.csv` · 100 tickets · fallos de clasificación: 0

## Resumen

| Métrica | Valor |
|---|---|
| Precisión (accuracy) de categoría | **67.0%** |
| Macro-F1 de categoría | 0.479 |
| Accuracy de prioridad | 73.0% |
| Prioridad a ±1 nivel | 100.0% |
| Auto-aprobados (umbral 0.75) | 80.0% |
| Accuracy en auto-aprobados | 61.3% |
| Enviados a revisión humana | 20.0% |
| Latencia p50 / p95 | 6.51 s / 8.605 s |
| Tokens (entrada / salida) | 59,582 / 8,694 |

## Por categoría

| Categoría | Precision | Recall | F1 | Soporte |
|---|---|---|---|---|
| billing | 0.91 | 1.00 | 0.95 | 10 |
| technical | 0.85 | 0.96 | 0.90 | 49 |
| account | 0.33 | 1.00 | 0.50 | 1 |
| feature_request | 0.18 | 1.00 | 0.31 | 5 |
| shipping | 0.00 | 0.00 | 0.00 | 0 |
| other | 1.00 | 0.11 | 0.20 | 35 |

## Matriz de confusión (filas = real, columnas = predicho)

| | billing | technical | account | feature_request | shipping | other |
|---|---|---|---|---|---|---|
| **billing** | 10 | 0 | 0 | 0 | 0 | 0 |
| **technical** | 0 | 47 | 2 | 0 | 0 | 0 |
| **account** | 0 | 0 | 1 | 0 | 0 | 0 |
| **feature_request** | 0 | 0 | 0 | 5 | 0 | 0 |
| **shipping** | 0 | 0 | 0 | 0 | 0 | 0 |
| **other** | 1 | 8 | 0 | 22 | 0 | 4 |
