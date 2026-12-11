"""Interfaz de triage con revisión humana.

streamlit run app.py
"""
import csv
import io
import os
import uuid

import pandas as pd
import streamlit as st

from triage.classifiers import ClassificationError, get_classifier
from triage.review import ReviewQueue, RoutingPolicy
from triage.schema import Category, Priority

st.set_page_config(page_title="Ticket Triage AI", page_icon="🎫", layout="wide")

with st.sidebar:
    st.header("Configuración")
    has_key = any(os.getenv(k) for k in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "TRIAGE_API_KEY"))
    default_kind = "llm" if has_key or os.getenv("TRIAGE_PROVIDER") == "ollama" else "baseline"
    kind = st.radio("Clasificador", ["llm", "baseline"], index=0 if default_kind == "llm" else 1,
                    help="llm usa TRIAGE_PROVIDER (gemini por defecto); baseline = palabras clave")
    threshold = st.slider("Umbral de confianza para auto-aprobar", 0.5, 0.95, 0.75, 0.05)
    reviewer = st.text_input("Revisor", value="analista")


@st.cache_resource
def get_queue(threshold: float) -> ReviewQueue:
    return ReviewQueue(os.getenv("TRIAGE_DB", "triage.db"), RoutingPolicy(confidence_threshold=threshold))


@st.cache_resource
def get_clf(kind: str):
    return get_classifier(kind)


queue = get_queue(threshold)

st.title("🎫 Ticket Triage AI")
tab_in, tab_review, tab_all = st.tabs(["Clasificar", "Revisión humana", "Historial y métricas"])

with tab_in:
    text = st.text_area("Pega un ticket", height=140,
                        placeholder="Hola, me cobraron dos veces la suscripción de este mes…")
    up = st.file_uploader("…o sube un CSV con columnas id,text", type="csv")
    if st.button("Clasificar", type="primary"):
        items: list[tuple[str, str]] = []
        if text.strip():
            items.append((f"M-{uuid.uuid4().hex[:6]}", text.strip()))
        if up is not None:
            reader = csv.DictReader(io.StringIO(up.getvalue().decode("utf-8")))
            items += [(r.get("id") or f"U-{i}", r["text"]) for i, r in enumerate(reader) if r.get("text")]
        if not items:
            st.warning("No hay tickets para clasificar.")
        clf = get_clf(kind)
        prog = st.progress(0.0)
        for i, (tid, t) in enumerate(items, 1):
            try:
                res = clf.classify(t)
                status = queue.add(tid, t, res, clf.name)
                icon = "🟢" if status == "auto_approved" else "🟡"
                with st.container(border=True):
                    st.markdown(f"{icon} **{tid}** · `{res.category}` · prioridad `{res.priority}` · "
                                f"confianza {res.confidence:.2f}")
                    st.write(res.summary)
                    st.caption(res.rationale)
            except ClassificationError as e:
                st.error(f"{tid}: {e}")
            prog.progress(i / len(items))

with tab_review:
    pending = queue.pending()
    st.subheader(f"Pendientes de revisión: {len(pending)}")
    cats, pris = [c.value for c in Category], [p.value for p in Priority]
    for row in pending:
        with st.container(border=True):
            st.markdown(f"**{row['id']}** · motivo: _{row['route_reason']}_ · modelo: `{row['model']}`")
            st.write(row["text"])
            st.info(f"Resumen IA: {row['summary']}")
            c1, c2, c3 = st.columns([2, 2, 1])
            cat = c1.selectbox("Categoría", cats, index=cats.index(row["pred_category"]), key=f"c-{row['id']}")
            pri = c2.selectbox("Prioridad", pris, index=pris.index(row["pred_priority"]), key=f"p-{row['id']}")
            if c3.button("Confirmar", key=f"b-{row['id']}"):
                queue.decide(row["id"], Category(cat), Priority(pri), reviewer)
                st.rerun()

with tab_all:
    s = queue.stats()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total", s["total"])
    m2.metric("Auto-aprobados", s["auto_approved"])
    m3.metric("Pendientes", s["pending_review"])
    agree = s["reviewer_agreement"]
    m4.metric("Acuerdo IA vs revisor", "—" if agree is None else f"{agree:.0%}")
    rows = queue.all()
    if rows:
        st.dataframe(pd.DataFrame([dict(r) for r in rows]), use_container_width=True, hide_index=True)
