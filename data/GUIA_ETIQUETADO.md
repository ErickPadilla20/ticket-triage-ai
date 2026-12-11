# Guía de etiquetado (100 tickets)

Flujo de este repo: los tickets vienen pre-etiquetados (`propuesta_*`) y tú decides la etiqueta final en `data/revision_100.xlsx`. Para no quedarte con la propuesta por inercia, **lee el ticket y decide tú primero; después compara** con la propuesta. Si dudas entre dos, escribe por qué en `nota`.

## De dónde sacar los tickets

Elige una opción y anótala en el README (sección Resultados):

1. Tickets reales de un trabajo anterior, **anonimizados** (quita nombres, correos, teléfonos, números de pedido).
2. Un dataset público de tickets de soporte (por ejemplo, en Hugging Face o Kaggle). Respeta su licencia y cítalo.
3. Tickets escritos por ti a partir de casos reales que conoces. Dilo claramente: es un set más fácil que el real.

`data/demo_tickets.csv` (24 tickets sintéticos) **no sirve** como set de evaluación: solo es para probar que todo corre.

## Pasos

```bash
python -m eval.sample_for_labeling --input mis_tickets.csv --text-col texto --n 100
# abre data/to_label.csv, llena category y priority, guarda como data/labeled_tickets.csv
```

## Categorías

| Valor | Cuándo |
|---|---|
| `billing` | Cobros, cargos duplicados, facturas, reembolsos, planes y precios |
| `technical` | Errores, caídas, algo que no carga o no funciona |
| `account` | Acceso, contraseña, 2FA, cambio de correo, borrar cuenta |
| `feature_request` | Piden una función nueva |
| `shipping` | Envíos, paquetería, retrasos, dirección de entrega |
| `other` | No encaja en ninguna |

Si un ticket mezcla temas, elige el que **bloquea** al cliente (p. ej. "no puedo entrar y me cobraron" → `account` si sospecha acceso indebido).

## Prioridad

| Valor | Cuándo |
|---|---|
| `urgent` | El cliente está totalmente bloqueado o pierde dinero/datos ahora |
| `high` | Impacto fuerte, hay rodeo o el cliente está muy afectado |
| `medium` | Problema real sin urgencia |
| `low` | Dudas, sugerencias, nada bloqueado |

## Consejo

Intenta que ninguna categoría tenga menos de ~8 tickets; si no, la precision/recall de esa clase no dice mucho. Si puedes, pide a otra persona que etiquete 20 de los mismos tickets y anota cuántos coinciden contigo: eso te da el techo realista para el modelo.
