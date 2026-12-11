"""Clasificadores intercambiables.

- LLMClassifier: Claude con tool use forzado -> salida estructurada validada.
- KeywordBaseline: reglas simples, sirve de línea base para comparar.
"""
from __future__ import annotations

import os
import re
import time
from typing import Protocol

from pydantic import ValidationError

from .schema import Category, Priority, TriageResult, tool_input_schema

SYSTEM_PROMPT = """Eres un analista de soporte. Clasificas tickets de clientes.
Reglas:
- Elige UNA categoría; si el ticket mezcla temas, elige la que bloquea al cliente y baja la confianza.
- La prioridad depende del impacto para el cliente, no de lo enojado que suene.
- El resumen va en el idioma del ticket, 1-2 frases, sin nombres, correos ni números de tarjeta.
- Responde SIEMPRE usando la herramienta triage_ticket."""

TOOL_NAME = "triage_ticket"


class Classifier(Protocol):
    name: str

    def classify(self, text: str) -> TriageResult: ...


class ClassificationError(RuntimeError):
    pass


class LLMClassifier:
    """Clasificador con Claude. La salida se fuerza a un esquema y se valida con Pydantic."""

    def __init__(self, model: str | None = None, client=None, max_retries: int = 2):
        self.model = model or os.getenv("TRIAGE_MODEL", "claude-haiku-5-5")
        self.name = f"llm:{self.model}"
        self.max_retries = max_retries
        if client is None:
            import anthropic  # import tardío: los tests no lo necesitan

            client = anthropic.Anthropic()  # usa ANTHROPIC_API_KEY
        self.client = client
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def classify(self, text: str) -> TriageResult:
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.messages.create(
                    model=self.model,
                    max_tokens=500,
                    temperature=0,
                    system=SYSTEM_PROMPT,
                    tools=[{
                        "name": TOOL_NAME,
                        "description": "Registra la clasificación del ticket.",
                        "input_schema": tool_input_schema(),
                    }],
                    tool_choice={"type": "tool", "name": TOOL_NAME},
                    messages=[{"role": "user", "content": f"<ticket>\n{text}\n</ticket>"}],
                )
                self._track(resp)
                block = next(b for b in resp.content if getattr(b, "type", None) == "tool_use")
                return TriageResult.model_validate(block.input)
            except (StopIteration, ValidationError) as e:
                last_err = e  # salida mal formada: reintentar
            except Exception as e:  # errores de red / rate limit
                last_err = e
                time.sleep(min(2**attempt, 8))
        raise ClassificationError(f"No se pudo clasificar tras {self.max_retries + 1} intentos: {last_err}")

    def _track(self, resp) -> None:
        usage = getattr(resp, "usage", None)
        self.usage["calls"] += 1
        if usage is not None:
            self.usage["input_tokens"] += getattr(usage, "input_tokens", 0) or 0
            self.usage["output_tokens"] += getattr(usage, "output_tokens", 0) or 0


_RULES: list[tuple[Category, list[str]]] = [
    (Category.BILLING, ["cobr", "cargo", "factura", "reembols", "pago", "tarjeta", "precio", "plan",
                        "suscrip", "charge", "invoice", "refund", "billing", "payment"]),
    (Category.SHIPPING, ["envío", "envio", "paquete", "entrega", "llegó", "llego", "guía", "rastreo",
                         "paquetería", "shipping", "delivery", "package", "tracking"]),
    (Category.ACCOUNT, ["contraseña", "password", "iniciar sesión", "login", "acceso", "cuenta",
                        "2fa", "verificación", "correo", "account", "sign in"]),
    (Category.FEATURE_REQUEST, ["sería bueno", "seria bueno", "podrían agregar", "podrian agregar",
                                "sugerencia", "sugiero", "me gustaría que", "feature", "would be nice"]),
    (Category.TECHNICAL, ["error", "falla", "no funciona", "no carga", "se cae", "bug", "crash",
                          "lento", "pantalla", "app", "500", "timeout"]),
]
_URGENT = ["urgente", "no puedo trabajar", "todo caído", "caido", "caído", "perdí", "perdi", "fraude",
           "urgent", "down"]
_HIGH = ["no puedo", "bloquead", "cobro doble", "duplicad", "dos veces", "cannot", "can't"]


class KeywordBaseline:
    """Línea base sin LLM: palabras clave. Sirve para saber cuánto aporta el modelo."""

    name = "baseline:keywords"

    def classify(self, text: str) -> TriageResult:
        t = text.lower()
        scores = {cat: sum(1 for kw in kws if kw in t) for cat, kws in _RULES}
        best_cat, best = max(scores.items(), key=lambda kv: kv[1])
        total = sum(scores.values())
        category = best_cat if best > 0 else Category.OTHER
        confidence = (best / total) if total else 0.3
        if any(k in t for k in _URGENT):
            priority = Priority.URGENT
        elif any(k in t for k in _HIGH):
            priority = Priority.HIGH
        elif category == Category.FEATURE_REQUEST:
            priority = Priority.LOW
        else:
            priority = Priority.MEDIUM
        first = re.split(r"(?<=[.!?])\s+", text.strip())[0]
        summary = (first[:200] + "…") if len(first) > 200 else first
        if len(summary) < 5:
            summary = text.strip()[:200].ljust(5, ".")
        return TriageResult(category=category, priority=priority, summary=summary,
                            confidence=round(confidence, 2), rationale="Coincidencia de palabras clave")


def get_classifier(kind: str) -> Classifier:
    if kind == "llm":
        return LLMClassifier()
    if kind == "baseline":
        return KeywordBaseline()
    raise ValueError(f"Clasificador desconocido: {kind} (usa 'llm' o 'baseline')")
