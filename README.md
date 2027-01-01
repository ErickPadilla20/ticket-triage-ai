# ticket-triage-ai

Asistente que **clasifica y resume tickets de soporte con un LLM** (Gemini en su plan gratuito, o Claude), con **salida estructurada validada** y **revisión humana** para los casos dudosos.

**Objetivo:** medir la precisión de clasificación contra **100 tickets etiquetados a mano**, y compararla con una línea base sin LLM.

![Clasificar](docs/img/01-clasificar.png)

## Cómo funciona

```mermaid
flowchart LR
    T[Ticket] --> L[LLM<br/>llamada a función forzada]
    L --> V{Pydantic<br/>valida esquema}
    V -- inválido --> L
    V -- válido --> R{Política de revisión}
    R -- confianza alta --> A[Auto-aprobado]
    R -- confianza baja / urgente / other --> H[Cola de revisión humana]
    H --> F[Etiqueta final + acuerdo IA vs humano]
```

- **Proveedores:** `TRIAGE_PROVIDER=gemini` (gratis con llave de Google AI Studio), `anthropic` (Claude) u `ollama` (modelo local, sin llave). Gemini y Ollama usan su API compatible con OpenAI.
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
cp .env.example .env    # pon tu GEMINI_API_KEY (gratis: https://aistudio.google.com/apikey)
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

El set de evaluación son **100 tickets públicos**, pre-etiquetados y **revisados a mano fila por fila**:

```bash
# 1. Muestra aleatoria de 100 tickets del dataset público Tobi-Bueck/customer-support-tickets
python -m eval.fetch_public_tickets --n 100 --language en --seed 42

# 2. Hoja de revisión: propuesta de etiqueta + listas desplegables para corregir
python -m eval.review_sheet build --tickets data/public_sample.csv --prelabels data/prelabels.csv

# 3. Revisar data/revision_100.xlsx en Excel (marcar 'revisado' = si) y exportar
python -m eval.review_sheet export

# 4. Evaluar
python -m eval.evaluate --data data/labeled_tickets.csv --classifier baseline
python -m eval.evaluate --data data/labeled_tickets.csv --classifier llm
```

En GitHub Actions: `fetch-tickets.yml` genera la muestra (paso 1) y `evaluate.yml` corre el paso 4 cada vez que cambia `data/labeled_tickets.csv`, con la llave en el secreto `GEMINI_API_KEY` (sin llave, corre solo la línea base). Los reportes quedan versionados en `reports/`.

Las pre-etiquetas (`data/prelabels.csv`) las propuso un modelo distinto al que se evalúa; la revisión humana es la que define la etiqueta final, y `export` cuenta cuántas se corrigieron (`data/labeled_tickets.review.json`). Las etiquetas originales del dataset usan otra taxonomía y se conservan solo como referencia.

Se generan `reports/eval_*.md` y `.json` con accuracy y macro-F1 de categoría, precision/recall por clase, matriz de confusión, accuracy de prioridad (exacta y a ±1 nivel), porcentaje auto-aprobado vs enviado a revisión, **accuracy dentro de lo auto-aprobado** (lo que llegaría al cliente sin que lo vea nadie), latencia y tokens.

Las predicciones se guardan en caché (`reports/preds_*.jsonl`): si se corta a la mitad, retoma sin volver a pagar llamadas. `--fresh` la ignora.

## Resultados

> Pendiente: se llena al correr la evaluación con los 100 tickets reales.

| | Línea base (palabras clave) | LLM (`gemini-3.5-flash-lite`) |
|---|---|---|
| Accuracy de categoría | — | — |
| Macro-F1 | — | — |
| Accuracy de prioridad (±1 nivel) | — | — |
| Auto-aprobados / accuracy en auto-aprobados | — | — |
| Latencia p50 | — | — |

Origen de los 100 tickets: muestra aleatoria (semilla 42) del dataset público [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (tickets sintéticos en inglés), re-etiquetados con la taxonomía de este proyecto y revisados a mano. Pre-etiquetas corregidas en la revisión: —.

## Estructura

```
triage/schema.py       Modelos Pydantic + JSON Schema para el tool use
triage/classifiers.py  LLMClassifier (Claude) y KeywordBaseline
triage/review.py       Política de enrutamiento + cola de revisión en SQLite
triage/cli.py          CLI
app.py                 Interfaz Streamlit
eval/evaluate.py       Métricas contra el set etiquetado
eval/fetch_public_tickets.py Descarga una muestra del dataset público
eval/review_sheet.py   Hoja de Excel para revisar pre-etiquetas y exportar a CSV
eval/sample_for_labeling.py  Muestra de N tickets desde un CSV propio
data/demo_tickets.csv  24 tickets sintéticos, solo para pruebas
tests/                 19 pruebas (esquema, reintentos, enrutamiento, cola, métricas)
```

## Limitaciones

- 100 tickets es un set chico: una diferencia de 2-3 puntos entre modelos puede ser ruido.
- La prioridad es más subjetiva que la categoría; por eso se reporta también la accuracy a ±1 nivel.
- El texto de los tickets se envía al proveedor del LLM. En el plan gratuito de Gemini, Google puede usar los datos para mejorar sus productos: úsalo solo con datos públicos o anonimizados.
- Los tickets del dataset son sintéticos y en inglés; con tickets reales en español la precisión puede ser distinta.
- La muestra está desbalanceada: casi la mitad es `technical` y no trae tickets de `shipping` y casi ninguno de `account`, así que la precision/recall de esas clases no se puede medir con este set.
- El plan gratuito limita las peticiones por minuto; el clasificador espera entre llamadas (`TRIAGE_MIN_INTERVAL`), así que 100 tickets tardan ~11 min.
