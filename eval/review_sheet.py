#!/usr/bin/env python3
"""Hoja de Excel para revisar a mano las pre-etiquetas, y conversión de vuelta a CSV.

1) Crear la hoja (pre-etiquetas en columnas propuesta_*; las finales empiezan iguales):
   python -m eval.review_sheet build --tickets data/public_sample.csv \
       --prelabels data/prelabels.csv --out data/revision_100.xlsx

2) Revisas en Excel: corriges category/priority con las listas desplegables y marcas
   'revisado' = si en cada fila.

3) Exportar a CSV para la evaluación (falla si falta revisar alguna fila):
   python -m eval.review_sheet export --sheet data/revision_100.xlsx --out data/labeled_tickets.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from triage.schema import Category, Priority

COLS = ["id", "text", "propuesta_category", "propuesta_priority", "category", "priority",
        "revisado", "nota"]
CATS = [c.value for c in Category]
PRIS = [p.value for p in Priority]


def build(tickets: Path, prelabels: Path, out: Path) -> None:
    with tickets.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with prelabels.open(encoding="utf-8") as f:
        pre = {r["id"]: r for r in csv.DictReader(f)}

    wb = Workbook()
    ws = wb.active
    ws.title = "revision"
    ws.append(COLS)
    for r in rows:
        p = pre.get(r["id"], {})
        pc, pp = p.get("category", ""), p.get("priority", "")
        ws.append([r["id"], r["text"], pc, pp, pc, pp, "no", p.get("nota", "")])

    head_fill = PatternFill("solid", fgColor="1F2937")
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = head_fill
    edit_fill = PatternFill("solid", fgColor="FEF3C7")
    for row in ws.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
        for c in (row[4], row[5], row[6], row[7]):
            c.fill = edit_fill
    for col, width in zip("ABCDEFGH", [10, 90, 16, 14, 18, 12, 10, 30], strict=True):
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "C2"

    n = len(rows) + 1
    for col, values in (("E", CATS), ("F", PRIS), ("G", ["si", "no"])):
        dv = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=False,
                            showErrorMessage=True, errorTitle="Valor inválido",
                            error="Elige un valor de la lista")
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{n}")

    guide = wb.create_sheet("guia")
    guide.append(["Campo", "Valor", "Cuándo"])
    from triage.schema import CATEGORY_HELP, PRIORITY_HELP

    for c, h in CATEGORY_HELP.items():
        guide.append(["category", c.value, h])
    for p, h in PRIORITY_HELP.items():
        guide.append(["priority", p.value, h])
    guide.column_dimensions["C"].width = 90
    wb.save(out)
    print(f"Hoja creada: {out} ({len(rows)} tickets)")


def export(sheet: Path, out: Path) -> None:
    ws = load_workbook(sheet)["revision"]
    header = [c.value for c in ws[1]]
    idx = {h: i for i, h in enumerate(header)}
    rows, pending, changed = [], [], 0
    for r in ws.iter_rows(min_row=2, values_only=True):
        if not r[idx["id"]]:
            continue
        cat, pri = (r[idx["category"]] or "").strip(), (r[idx["priority"]] or "").strip()
        if (r[idx["revisado"]] or "").strip().lower() != "si" or cat not in CATS or pri not in PRIS:
            pending.append(r[idx["id"]])
            continue
        if cat != r[idx["propuesta_category"]] or pri != r[idx["propuesta_priority"]]:
            changed += 1
        rows.append({"id": r[idx["id"]], "text": r[idx["text"]], "category": cat, "priority": pri})
    if pending:
        raise SystemExit(f"Faltan {len(pending)} filas por revisar o con valores inválidos: {pending[:10]}…")
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "category", "priority"])
        w.writeheader()
        w.writerows(rows)
    stats = {"tickets": len(rows), "corregidos_vs_preetiqueta": changed}
    Path(out).with_suffix(".review.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"{len(rows)} tickets exportados a {out}; corregiste {changed} pre-etiquetas")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--tickets", default="data/public_sample.csv")
    b.add_argument("--prelabels", default="data/prelabels.csv")
    b.add_argument("--out", default="data/revision_100.xlsx")
    e = sub.add_parser("export")
    e.add_argument("--sheet", default="data/revision_100.xlsx")
    e.add_argument("--out", default="data/labeled_tickets.csv")
    a = ap.parse_args()
    if a.cmd == "build":
        build(Path(a.tickets), Path(a.prelabels), Path(a.out))
    else:
        export(Path(a.sheet), Path(a.out))


if __name__ == "__main__":
    main()
