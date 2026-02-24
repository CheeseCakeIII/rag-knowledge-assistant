import os
import time
import json
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://api:8000" if os.getenv("DOCKER") else "http://localhost:8000")

st.set_page_config(page_title="RAG Knowledge Assistant", layout="wide")

st.title("RAG Knowledge Assistant")
st.caption("Upload docs → ask questions → get answers with citations. Works with OpenAI key or local stub.")

with st.sidebar:
    st.header("Settings")
    mode = st.selectbox("Retrieval mode", ["hybrid", "dense", "bm25"], index=0)
    top_k = st.slider("Top K chunks", min_value=2, max_value=12, value=6, step=1)
    st.divider()
    st.write("API:", API_URL)
    if st.button("Ping /health"):
        r = requests.get(f"{API_URL}/health", timeout=10)
        st.success(r.json())

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1) Upload document")
    up = st.file_uploader("Upload .txt or .md", type=["txt", "md"])
    if up is not None:
        if st.button("Ingest", type="primary"):
            files = {"file": (up.name, up.getvalue())}
            with st.spinner("Indexing..."):
                r = requests.post(f"{API_URL}/ingest", files=files, timeout=120)
            if r.status_code >= 400:
                st.error(r.text)
            else:
                st.success("Ingested")
                st.json(r.json())

    st.subheader("Indexed docs")
    if st.button("Refresh docs"):
        r = requests.get(f"{API_URL}/docs", timeout=20)
        if r.status_code < 400:
            st.json(r.json())
        else:
            st.error(r.text)

with col2:
    st.subheader("2) Ask a question")
    q = st.text_area("Question", height=100, placeholder="Ask about your uploaded document...")
    if st.button("Ask", type="primary", disabled=not q.strip()):
        payload = {"question": q.strip(), "mode": mode, "top_k": int(top_k)}
        with st.spinner("Thinking..."):
            t0 = time.time()
            r = requests.post(f"{API_URL}/query", json=payload, timeout=120)
            dt = time.time() - t0
        if r.status_code >= 400:
            st.error(r.text)
        else:
            data = r.json()
            st.success(f"Done in {dt:.2f}s | provider: {data.get('provider')}")
            st.markdown("### Answer")
            st.write(data["answer"])

            st.markdown("### Sources (citations)")
            for s in data.get("sources", []):
                with st.expander(f"{s['filename']} · chunk {s['chunk_id']} · score {s['score']:.3f}"):
                    st.write(s["text"])
