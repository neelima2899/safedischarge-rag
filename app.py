"""SafeDischarge UI.  Run:  streamlit run app.py"""
from __future__ import annotations

import streamlit as st

from src.extractor import extract_medications, extract_red_flags
from src.generator import ExtractiveGenerator, OllamaGenerator, SafeDischargeAssistant
from src.retriever import Retriever, load_chunks

st.set_page_config(page_title="SafeDischarge", page_icon="💊", layout="wide")
st.warning("Demo with synthetic data only. Not medical advice. In an emergency call 911 (108 in India).")


@st.cache_resource
def get_assistant(use_llm: bool) -> SafeDischargeAssistant:
    gen = OllamaGenerator() if use_llm else ExtractiveGenerator()
    return SafeDischargeAssistant(Retriever(load_chunks()), gen)


chunks = load_chunks()
docs = sorted({c.source_doc for c in chunks})

with st.sidebar:
    st.header("Patient")
    doc = st.selectbox("Discharge papers", docs)
    use_llm = st.toggle("Use local LLM (Ollama)", value=False,
                        help="Off: answers are copied sentences from the papers. On: simpler wording, verified.")

patient_chunks = [c for c in chunks if c.source_doc == doc]
assistant = get_assistant(use_llm)

st.title("💊 SafeDischarge")
tab_ask, tab_meds, tab_flags = st.tabs(["Ask a question", "My medicines", "Warning signs"])

with tab_ask:
    q = st.text_input("Ask about your discharge papers", placeholder="When should I take my medicine?")
    if q:
        with st.spinner("Checking your papers..."):
            a = assistant.ask(q, source_docs=[doc])
        (st.info if a.refused else st.success)(a.text)
        c1, c2, c3 = st.columns(3)
        c1.metric("Reading grade", a.grade_level)
        c2.metric("Sources cited", len(a.citations))
        c3.metric("Answered by", a.generator)
        for note in a.notes:
            st.caption(f"ℹ️ {note}")
        if a.sources:
            st.subheader("Sources")
            for h in a.sources:
                with st.expander(f"{h.chunk.chunk_id} · {h.chunk.section} · score {h.score:.2f}"):
                    st.text(h.chunk.text)

with tab_meds:
    meds = extract_medications(patient_chunks)
    if meds:
        st.dataframe(
            [{"Medicine": m.name, "Dose": m.dose, "How often": m.frequency, "When": m.timing,
              "How long": m.duration, "Limit": m.limit, "Check with doctor": "⚠️" if m.needs_review else "", "Source": m.source_chunk}
             for m in meds],
            use_container_width=True, hide_index=True,
        )
    else:
        st.write("No medicine list found in these papers.")

with tab_flags:
    icon = {"emergency": "🚨", "urgent": "📞", "info": "ℹ️"}
    for f in extract_red_flags(patient_chunks):
        st.markdown(f"{icon[f.level]} **{f.level.title()}**: {f.text}  \n<sub>{f.source_chunk}</sub>", unsafe_allow_html=True)
