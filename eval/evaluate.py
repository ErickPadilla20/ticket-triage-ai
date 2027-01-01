#!/usr/bin/env python3
"""Evalúa un clasificador contra tickets etiquetados a mano.

Entrada: CSV con columnas id,text,category,priority
Salida:  reports/eval_<clasificador>.md y .json (+ caché de predicciones .jsonl)

Uso:
  python -m eval.evaluate --data data/labeled_tickets.csv --classifier llm
  python -m eval.evaluate --data data/labeled_tickets.csv --classifier baseline
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from triage.classifiers import ClassificationError, Classifier, get_classifier
from triage.review import RoutingPolicy
from triage.schema import Category, Priority, TriageResult

PRIORITY_ORDER = [p.value for p in Priority]


def load_labeled(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    required = {"id", "text", "category", "priority"}
    if not rows or not required <= set(rows[0]):
        raise SystemExit(f"{path} debe tener columnas {sorted(required)}")
    valid_c, valid_p = {c.value for c in Category}, set(PRIORITY_ORDER)
    for r in rows:
        r["category"], r["priority"] = r["category"].strip(), r["priority"].strip()
        if r["category"] not in valid_c or r["priority"] not in valid_p:
            raise SystemExit(f"Etiqueta inválida en id={r['id']}: {r['category']}/{r['priority']}")
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("Hay ids duplicados en el CSV")
    return rows


def predict_all(
    clf: Classifier, rows: list[dict], cache: Path, max_consecutive_failures: int = 3
) -> dict[str, dict]:
    """Predice con caché: si se interrumpe, retoma sin volver a pagar llamadas."""
    done: dict[str, dict] = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done[rec["id"]] = rec
    consecutive_failures = 0
    with cache.open("a", encoding="utf-8") as out:
        for i, r in enumerate(rows, 1):
            if r["id"] in done:
                continue
            t0 = time.perf_counter()
            try:
                res = clf.classify(r["text"])
                rec = {"id": r["id"], "ok": True, "result": res.model_dump(mode="json")}
            except ClassificationError as e:
                rec = {"id": r["id"], "ok": False, "error": str(e)}
                consecutive_failures += 1
                print(f"\n{r['id']}: {e}", file=sys.stderr)
                if consecutive_failures >= max_consecutive_failures:
                    msg = f"{consecutive_failures} fallos seguidos; se detiene la evaluación. Último: {e}"
                    raise SystemExit(msg) from e
            else:
                consecutive_failures = 0
            rec["latency_s"] = round(time.perf_counter() - t0, 3)
            done[r["id"]] = rec
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(f"\r{i}/{len(rows)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    return done


def compute_metrics(rows: list[dict], preds: dict[str, dict], policy: RoutingPolicy) -> dict:
    labels = [c.value for c in Category]
    y_true, y_pred, p_true, p_pred, routed, latencies = [], [], [], [], [], []
    failures = 0
    for r in rows:
        rec = preds[r["id"]]
        latencies.append(rec.get("latency_s", 0))
        if not rec["ok"]:
            failures += 1
            # Un fallo cuenta como error y va a revisión humana
            y_true.append(r["category"])
            y_pred.append("__error__")
            p_true.append(r["priority"])
            p_pred.append("__error__")
            routed.append(True)
            continue
        res = TriageResult.model_validate(rec["result"])
        y_true.append(r["category"])
        y_pred.append(res.category.value)
        p_true.append(r["priority"])
        p_pred.append(res.priority.value)
        routed.append(policy.needs_review(res)[0])

    n = len(rows)
    prec, rec_, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {
        lab: {"precision": round(float(p), 3), "recall": round(float(r), 3),
              "f1": round(float(f), 3), "support": int(s)}
        for lab, p, r, f, s in zip(labels, prec, rec_, f1, sup, strict=True)
    }

    def within_one(a: str, b: str) -> bool:
        return b in PRIORITY_ORDER and abs(PRIORITY_ORDER.index(a) - PRIORITY_ORDER.index(b)) <= 1

    auto_idx = [i for i, r in enumerate(routed) if not r]
    review_idx = [i for i, r in enumerate(routed) if r]

    def acc_on(idx: list[int]) -> float | None:
        return round(sum(y_true[i] == y_pred[i] for i in idx) / len(idx), 3) if idx else None

    return {
        "n_tickets": n,
        "failures": failures,
        "category": {
            "accuracy": round(accuracy_score(y_true, y_pred), 3),
            "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                             zero_division=0)), 3),
            "per_class": per_class,
            "confusion_matrix": {"labels": labels,
                                 "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()},
        },
        "priority": {
            "accuracy": round(accuracy_score(p_true, p_pred), 3),
            "within_one_level": round(sum(within_one(a, b) for a, b in zip(p_true, p_pred, strict=True)) / n, 3),
        },
        "human_review": {
            "threshold": policy.confidence_threshold,
            "auto_approved_pct": round(len(auto_idx) / n, 3),
            "accuracy_auto_approved": acc_on(auto_idx),
            "sent_to_review_pct": round(len(review_idx) / n, 3),
            "accuracy_sent_to_review": acc_on(review_idx),
        },
        "latency_s": {
            "p50": round(statistics.median(latencies), 3) if latencies else None,
            "p95": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 3) if latencies else None,
        },
    }


def render_markdown(name: str, data_path: str, m: dict, usage: dict | None) -> str:
    c, p, h = m["category"], m["priority"], m["human_review"]
    pct = lambda x: "—" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    lines = [
        f"# Evaluación: `{name}`",
        "",
        f"Datos: `{data_path}` · {m['n_tickets']} tickets · fallos de clasificación: {m['failures']}",
        "",
        "## Resumen",
        "",
        "| Métrica | Valor |",
        "|---|---|",
        f"| Precisión (accuracy) de categoría | **{pct(c['accuracy'])}** |",
        f"| Macro-F1 de categoría | {c['macro_f1']:.3f} |",
        f"| Accuracy de prioridad | {pct(p['accuracy'])} |",
        f"| Prioridad a ±1 nivel | {pct(p['within_one_level'])} |",
        f"| Auto-aprobados (umbral {h['threshold']}) | {pct(h['auto_approved_pct'])} |",
        f"| Accuracy en auto-aprobados | {pct(h['accuracy_auto_approved'])} |",
        f"| Enviados a revisión humana | {pct(h['sent_to_review_pct'])} |",
        f"| Latencia p50 / p95 | {m['latency_s']['p50']} s / {m['latency_s']['p95']} s |",
    ]
    if usage and usage.get("calls"):
        lines.append(f"| Tokens (entrada / salida) | {usage['input_tokens']:,} / {usage['output_tokens']:,} |")
    lines += ["", "## Por categoría", "",
              "| Categoría | Precision | Recall | F1 | Soporte |", "|---|---|---|---|---|"]
    for lab, v in c["per_class"].items():
        lines.append(f"| {lab} | {v['precision']:.2f} | {v['recall']:.2f} | {v['f1']:.2f} | {v['support']} |")
    labs = c["confusion_matrix"]["labels"]
    lines += ["", "## Matriz de confusión (filas = real, columnas = predicho)", "",
              "| | " + " | ".join(labs) + " |", "|---" * (len(labs) + 1) + "|"]
    for lab, row in zip(labs, c["confusion_matrix"]["matrix"], strict=True):
        lines.append(f"| **{lab}** | " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None, classifier: Classifier | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/labeled_tickets.csv")
    ap.add_argument("--classifier", default="llm", choices=["llm", "baseline"])
    ap.add_argument("--threshold", type=float, default=0.75)
    ap.add_argument("--out", default="reports")
    ap.add_argument("--fresh", action="store_true", help="Ignora la caché de predicciones")
    args = ap.parse_args(argv)

    rows = load_labeled(Path(args.data))
    clf = classifier or get_classifier(args.classifier)
    slug = clf.name.replace(":", "_").replace("/", "_")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / f"preds_{slug}.jsonl"
    if args.fresh and cache.exists():
        cache.unlink()

    preds = predict_all(clf, rows, cache)
    metrics = compute_metrics(rows, preds, RoutingPolicy(confidence_threshold=args.threshold))
    usage = getattr(clf, "usage", None)
    metrics["classifier"] = clf.name
    metrics["data"] = args.data
    metrics["usage"] = usage

    (out / f"eval_{slug}.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    md = render_markdown(clf.name, args.data, metrics, usage)
    (out / f"eval_{slug}.md").write_text(md, encoding="utf-8")
    print(md)
    return metrics


if __name__ == "__main__":
    main()
