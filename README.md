# ticket-triage-ai

Asistente que **clasifica y resume tickets de soporte con un LLM** (Claude), con **salida estructurada validada** y **revisión humana** para los casos dudosos.

**Objetivo:** medir la precisión de clasificación contra **100 tickets etiquetados a mano**, y compararla con una línea base sin LLM.

![Clasificar](docs/img/01-clasificar.png)

## Cómo funciona

```mermaid
flowchart LR
    T[Ticket] --> L[Claude<br/>tool use forzado]
    L --> V{Pydantic<br/>valida esquema}
    V -- inválido --> L
    V -- válido --> R{Política de revisión}
    R -- confianza alta --> A[Auto-aprobado]
    R -- confianza baja / urgente / other --> H[Cola de revisión humana]
    H --> F[Etiqueta final + acuerdo IA vs humano]
```

- **Salida estructurada:** el modelo está obligado a responder con la herramienta `triage_ticket` cuyo JSON Schema se genera desde los modelos Pydantic (`triage/schema.py`). Si la respuesta no valida (categoría inexistente, confianza fuera de rango), se reintenta; si sigue fallando, el ticket va a revisión humana.
- **Campos:** `category` (billing, technical, account, feature_request, shipping, other), `priority` (low → urgent), `summary` (1-2 frases, sin datos personales), `confidence`, `rationale`.
- **Revisión humana:** va a la cola todo lo que tenga confianza menor al umbral (0.75 por defecto), prioridad `urgent` o categoría `other`. La cola se ordena por prioridad y luego por menor confianza. Se guarda en SQLite junto con la decisión del revisor, así se mide el acuerdo IA vs humano.
- **Línea base:** `KeywordBaseline` (palabras clave) para saber cuánto aporta realmente el LLM.

| Revisión humana | Historial y métricas |
|---|---|
| ![Revisión](docs/img/02-revision.png) | ![Historial](docs/img/03-historial.png) |

> Las capturas están tomadas en modo `baseline` con los tickets de demo. Cámbialas por capturas en modo `llm` cuando corras la evaluación real.

## Instalación

```bash
git clone https://github.com/<tu-usuario>/ticket-triage-ai && cd ticket-triage-ai
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # pon tu ANTHROPIC_API_KEY
export $(cat .env | xargs)   # o configúralas a mano en Windows
```

## Uso

```bash
# Interfaz web (clasificar, revisar, historial)
streamlit run app.py

# Un ticket desde la terminal
python -m triage.cli "Me cobraron dos veces la suscripción"
python -m triage.cli --classifier baseline "No puedo iniciar sesión"

# Pruebas (no necesitan API key)
pytest -q
```

## Evaluación

1. Prepara 100 tickets etiquetados a mano siguiendo [data/GUIA_ETIQUETADO.md](data/GUIA_ETIQUETADO.md) → `data/labeled_tickets.csv` (`id,text,category,priority`).
2. Corre ambos clasificadores:

```bash
python -m eval.evaluate --data data/labeled_tickets.csv --classifier baseline
python -m eval.evaluate --data data/labeled_tickets.csv --classifier llm
```

Se generan `reports/eval_*.md` y `.json` con accuracy y macro-F1 de categoría, precision/recall por clase, matriz de confusión, accuracy de prioridad (exacta y a ±1 nivel), porcentaje auto-aprobado vs enviado a revisión, **accuracy dentro de lo auto-aprobado** (lo que llegaría al cliente sin que lo vea nadie), latencia y tokens.

Las predicciones se guardan en caché (`reports/preds_*.jsonl`): si se corta a la mitad, retoma sin volver a pagar llamadas. `--fresh` la ignora.

## Resultados

> Pendiente: se llena al correr la evaluación con los 100 tickets reales.

| | Línea base (palabras clave) | LLM (`claude-haiku-5-5`) |
|---|---|---|
| Accuracy de categoría | — | — |
| Macro-F1 | — | — |
| Accuracy de prioridad (±1 nivel) | — | — |
| Auto-aprobados / accuracy en auto-aprobados | — | — |
| Latencia p50 | — | — |

Origen de los 100 tickets: _(describe aquí: dataset público X / tickets reales anonimizados / escritos a mano)_.

## Estructura

```
triage/schema.py       Modelos Pydantic + JSON Schema para el tool use
triage/classifiers.py  LLMClassifier (Claude) y KeywordBaseline
triage/review.py       Política de enrutamiento + cola de revisión en SQLite
triage/cli.py          CLI
app.py                 Interfaz Streamlit
eval/evaluate.py       Métricas contra el set etiquetado
eval/sample_for_labeling.py  Muestra aleatoria de N tickets para etiquetar
data/demo_tickets.csv  24 tickets sintéticos, solo para pruebas
tests/                 15 pruebas (esquema, reintentos, enrutamiento, cola, métricas)
```

## Limitaciones

- 100 tickets es un set chico: una diferencia de 2-3 puntos entre modelos puede ser ruido.
- La prioridad es más subjetiva que la categoría; por eso se reporta también la accuracy a ±1 nivel.
- El texto de los tickets se envía a la API de Anthropic: con datos reales, anonimiza antes.
