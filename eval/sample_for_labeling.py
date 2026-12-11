#!/usr/bin/env python3
"""Toma una muestra aleatoria de N tickets para etiquetarlos a mano.

Uso:
  python -m eval.sample_for_labeling --input tickets_crudos.csv --text-col body --n 100

Genera data/to_label.csv con columnas id,text,category,priority (las dos últimas vacías).
Llénalas a mano en Excel/Sheets y guarda como data/labeled_tickets.csv.
Valores válidos:
  category: billing | technical | account | feature_request | shipping | other
  priority: low | medium | high | urgent
"""
import argparse
import csv
import random
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--id-col", default=None)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default="data/to_label.csv")
    args = ap.parse_args()

    with open(args.input, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r.get(args.text_col) or "").strip()]
    random.Random(args.seed).shuffle(rows)
    sample = rows[: args.n]

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "text", "category", "priority"])
        for i, r in enumerate(sample, 1):
            tid = r[args.id_col] if args.id_col else f"T{i:03d}"
            w.writerow([tid, r[args.text_col].strip(), "", ""])
    print(f"{len(sample)} tickets escritos en {args.output} (semilla {args.seed})")


if __name__ == "__main__":
    main()
