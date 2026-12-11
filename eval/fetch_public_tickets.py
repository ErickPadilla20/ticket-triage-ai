#!/usr/bin/env python3
"""Descarga una muestra aleatoria de tickets de un dataset público de Hugging Face.

Por defecto: Tobi-Bueck/customer-support-tickets (tickets sintéticos multilingües,
licencia indicada en la página del dataset). Usa la API pública del visor de datasets,
sin dependencias extra.

  python -m eval.fetch_public_tickets --n 100 --language en --seed 42

Escribe data/public_sample.csv con id,text,language,orig_queue,orig_priority.
Las columnas orig_* son las etiquetas del dataset original (otra taxonomía);
quedan solo como referencia, NO como etiquetas de evaluación.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://datasets-server.huggingface.co"


def get(path: str, **params) -> dict:
    url = f"{API}/{path}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Tobi-Bueck/customer-support-tickets")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--language", default="en", help="en, de, ... o 'any'")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pages", type=int, default=12, help="bloques de 100 filas a muestrear")
    ap.add_argument("--output", default="data/public_sample.csv")
    args = ap.parse_args()

    split = get("splits", dataset=args.dataset)["splits"][0]
    config, split_name = split["config"], split["split"]
    size = get("size", dataset=args.dataset)["size"]
    total = next(s["num_rows"] for s in size["splits"] if s["config"] == config and s["split"] == split_name)
    print(f"{args.dataset} [{config}/{split_name}]: {total} filas")

    rng = random.Random(args.seed)
    offsets = sorted(rng.sample(range(0, max(total - 100, 1), 100), k=min(args.pages, total // 100 or 1)))
    pool: list[dict] = []
    for off in offsets:
        rows = get("rows", dataset=args.dataset, config=config, split=split_name, offset=off, length=100)["rows"]
        for r in rows:
            row = r["row"]
            body = (row.get("body") or "").strip()
            if not body or len(body) > 1500:
                continue
            if args.language != "any" and row.get("language") != args.language:
                continue
            subject = (row.get("subject") or "").strip()
            pool.append({
                "id": f"HF-{r['row_idx']}",
                "text": f"{subject}\n\n{body}" if subject else body,
                "language": row.get("language", ""),
                "orig_queue": row.get("queue", ""),
                "orig_priority": row.get("priority", ""),
            })

    if len(pool) < args.n:
        raise SystemExit(f"Solo hay {len(pool)} tickets válidos; sube --pages")
    sample = rng.sample(pool, args.n)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sample[0]))
        w.writeheader()
        w.writerows(sample)
    print(f"{len(sample)} tickets en {args.output} (semilla {args.seed})")


if __name__ == "__main__":
    main()
