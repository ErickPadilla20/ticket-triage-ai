"""Contrato de salida estructurada del triage.

Todo lo que devuelve el LLM se valida contra estos modelos; si no cumple,
se reintenta o el ticket se manda a revisión humana.
"""
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class Category(StrEnum):
    BILLING = "billing"              # cobros, facturas, reembolsos
    TECHNICAL = "technical"          # errores, fallas, algo no funciona
    ACCOUNT = "account"              # acceso, contraseña, datos de la cuenta
    FEATURE_REQUEST = "feature_request"  # piden algo nuevo
    SHIPPING = "shipping"            # envíos, entregas, paquetes
    OTHER = "other"                  # nada de lo anterior


class Priority(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


CATEGORY_HELP = {
    Category.BILLING: "Cobros, cargos duplicados, facturas, reembolsos, planes y precios.",
    Category.TECHNICAL: "Errores, caídas, algo que no carga o no funciona como debería.",
    Category.ACCOUNT: "Acceso, contraseña, 2FA, cambio de correo, borrar o bloquear cuenta.",
    Category.FEATURE_REQUEST: "Sugerencias o peticiones de funciones nuevas.",
    Category.SHIPPING: "Envíos, paquetería, retrasos, direcciones de entrega, devoluciones físicas.",
    Category.OTHER: "Cualquier cosa que no encaje claramente en las anteriores.",
}

PRIORITY_HELP = {
    Priority.URGENT: "Bloquea por completo al cliente o hay pérdida de dinero/datos ahora mismo.",
    Priority.HIGH: "Impacto fuerte pero con rodeo posible, o cliente muy molesto.",
    Priority.MEDIUM: "Problema real sin urgencia.",
    Priority.LOW: "Dudas, sugerencias, nada bloqueado.",
}


class TriageResult(BaseModel):
    category: Category
    priority: Priority
    summary: str = Field(min_length=5, max_length=300, description="Resumen de 1-2 frases")
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(default="", max_length=400)

    @field_validator("summary", "rationale")
    @classmethod
    def strip(cls, v: str) -> str:
        return v.strip()


class Ticket(BaseModel):
    id: str
    text: str = Field(min_length=1)


def tool_input_schema() -> dict:
    """JSON Schema que se le pasa al LLM como herramienta obligatoria."""
    return {
        "type": "object",
        "properties": {
            "category": {
                "type": "string",
                "enum": [c.value for c in Category],
                "description": "; ".join(f"{c.value}: {h}" for c, h in CATEGORY_HELP.items()),
            },
            "priority": {
                "type": "string",
                "enum": [p.value for p in Priority],
                "description": "; ".join(f"{p.value}: {h}" for p, h in PRIORITY_HELP.items()),
            },
            "summary": {
                "type": "string",
                "description": "Resumen de 1-2 frases, en el idioma del ticket, sin datos personales.",
            },
            "confidence": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
                "description": "Qué tan seguro estás de la categoría (0-1). Sé honesto: "
                "usa < 0.7 si el ticket es ambiguo o mezcla temas.",
            },
            "rationale": {
                "type": "string",
                "description": "Una frase con la razón principal de la categoría elegida.",
            },
        },
        "required": ["category", "priority", "summary", "confidence", "rationale"],
    }
