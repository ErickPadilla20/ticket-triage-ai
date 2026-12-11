from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from eval.evaluate import compute_metrics, load_labeled
from eval.evaluate import main as eval_main
from triage.classifiers import ClassificationError, KeywordBaseline, LLMClassifier
from triage.review import ReviewQueue, RoutingPolicy
from triage.schema import Category, Priority, TriageResult, tool_input_schema

DEMO = "data/demo_tickets.csv"


def result(cat="billing", pri="medium", conf=0.9):
    return TriageResult(category=cat, priority=pri, summary="Resumen de prueba", confidence=conf, rationale="x")


# ---------- esquema ----------
def test_schema_rejects_unknown_category():
    with pytest.raises(ValidationError):
        TriageResult(category="sales", priority="low", summary="algo pasa", confidence=0.5)


def test_schema_rejects_confidence_out_of_range():
    with pytest.raises(ValidationError):
        result(conf=1.4)


def test_tool_schema_enums_match_models():
    s = tool_input_schema()
    assert s["properties"]["category"]["enum"] == [c.value for c in Category]
    assert s["properties"]["priority"]["enum"] == [p.value for p in Priority]


# ---------- LLM con cliente simulado ----------
class FakeClient:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = 0
        self.messages = self

    def create(self, **kwargs):
        self.calls += 1
        assert kwargs["tool_choice"] == {"type": "tool", "name": "triage_ticket"}
        payload = self.payloads.pop(0)
        return SimpleNamespace(
            content=[SimpleNamespace(type="tool_use", input=payload)],
            usage=SimpleNamespace(input_tokens=100, output_tokens=40),
        )


def test_llm_classifier_parses_tool_output():
    good = {"category": "account", "priority": "high", "summary": "No puede entrar a su cuenta",
            "confidence": 0.92, "rationale": "Problema de acceso"}
    clf = LLMClassifier(model="test-model", client=FakeClient([good]))
    r = clf.classify("no puedo entrar")
    assert r.category == Category.ACCOUNT and r.priority == Priority.HIGH
    assert clf.usage == {"input_tokens": 100, "output_tokens": 40, "calls": 1}


def test_llm_classifier_retries_on_malformed_output():
    bad = {"category": "nope", "priority": "high", "summary": "xxxxx", "confidence": 0.9, "rationale": ""}
    good = {"category": "billing", "priority": "low", "summary": "Pide factura", "confidence": 0.8,
            "rationale": "Factura"}
    client = FakeClient([bad, good])
    r = LLMClassifier(model="m", client=client).classify("factura")
    assert r.category == Category.BILLING and client.calls == 2


def test_llm_classifier_gives_up():
    bad = {"category": "nope", "priority": "x", "summary": "xxxxx", "confidence": 2, "rationale": ""}
    with pytest.raises(ClassificationError):
        LLMClassifier(model="m", client=FakeClient([bad] * 3), max_retries=2).classify("x")


# ---------- enrutamiento y revisión ----------
@pytest.mark.parametrize("res,expected", [
    (result(conf=0.5), True),
    (result(pri="urgent"), True),
    (result(cat="other"), True),
    (result(), False),
])
def test_routing(res, expected):
    assert RoutingPolicy(confidence_threshold=0.75).needs_review(res)[0] is expected


def test_review_queue_flow(tmp_path):
    q = ReviewQueue(tmp_path / "t.db")
    assert q.add("A", "texto", result(), "m") == "auto_approved"
    assert q.add("B", "texto", result(conf=0.4), "m") == "pending_review"
    assert [r["id"] for r in q.pending()] == ["B"]
    q.decide("B", Category.TECHNICAL, Priority.LOW)
    s = q.stats()
    assert s["pending_review"] == 0 and s["reviewed"] == 1 and s["reviewer_agreement"] == 0.0


# ---------- evaluación ----------
def test_baseline_runs_on_demo():
    clf = KeywordBaseline()
    for row in load_labeled(__import__("pathlib").Path(DEMO)):
        assert isinstance(clf.classify(row["text"]), TriageResult)


def test_metrics_perfect_classifier():
    rows = [{"id": "1", "text": "a", "category": "billing", "priority": "low"},
            {"id": "2", "text": "b", "category": "technical", "priority": "urgent"}]
    preds = {
        "1": {"id": "1", "ok": True, "result": result("billing", "low").model_dump(mode="json"), "latency_s": 0.1},
        "2": {"id": "2", "ok": True, "result": result("technical", "urgent").model_dump(mode="json"),
              "latency_s": 0.2},
    }
    m = compute_metrics(rows, preds, RoutingPolicy())
    assert m["category"]["accuracy"] == 1.0
    assert m["priority"]["accuracy"] == 1.0
    assert m["human_review"]["sent_to_review_pct"] == 0.5  # el urgente va a revisión


def test_failed_prediction_counts_as_error():
    rows = [{"id": "1", "text": "a", "category": "billing", "priority": "low"}]
    preds = {"1": {"id": "1", "ok": False, "error": "boom", "latency_s": 1.0}}
    m = compute_metrics(rows, preds, RoutingPolicy())
    assert m["failures"] == 1 and m["category"]["accuracy"] == 0.0


def test_evaluate_end_to_end(tmp_path):
    m = eval_main(["--data", DEMO, "--classifier", "baseline", "--out", str(tmp_path)])
    assert m["n_tickets"] == 24
    assert (tmp_path / "eval_baseline_keywords.md").exists()
