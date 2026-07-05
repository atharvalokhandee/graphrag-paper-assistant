"""Streamlit UI for the GraphRAG Research Paper Assistant.

Run with: streamlit run src/app.py
"""
import streamlit as st
from pyvis.network import Network
import streamlit.components.v1 as components

from graph_builder import GraphBuilder
from vector_store import PaperVectorStore
from retrieval_router import answer_question

st.set_page_config(page_title="GraphRAG Paper Assistant", layout="wide")
st.title("📚 GraphRAG Research Paper Assistant")
st.caption("Ask questions across your paper graph -- method discovery, comparisons, and evidence-backed summaries.")


@st.cache_resource
def get_backends():
    return GraphBuilder(), PaperVectorStore()


graph_builder, vector_store = get_backends()

query = st.text_input(
    "Ask a question",
    placeholder="e.g. Which papers use graph-based retrieval for hallucination reduction?",
)

if query:
    with st.spinner("Routing query and retrieving evidence..."):
        result = answer_question(query, graph_builder, vector_store)

    st.subheader("Answer")
    st.write(result["answer"])

    st.caption(f"Retrieval route used: **{result['route']}**")

    col1, col2 = st.columns(2)

    with col1:
        if result["graph_results"]:
            st.subheader("Graph matches")
            st.table(result["graph_results"])

    with col2:
        if result["semantic_results"]:
            st.subheader("Relevant text snippets")
            for r in result["semantic_results"]:
                with st.expander(f"{r['metadata'].get('title', 'Unknown')} (chunk {r['metadata'].get('chunk_index')})"):
                    st.write(r["text"])

st.divider()
st.subheader("Explore the graph")
method_filter = st.text_input("Filter papers by method keyword", placeholder="e.g. graph-based retrieval")

if method_filter:
    matches = graph_builder.papers_using_method(method_filter)
    if matches:
        net = Network(height="500px", width="100%", bgcolor="#111111", font_color="white")
        for m in matches:
            net.add_node(m["arxiv_id"], label=m["title"][:40], color="#5B8DEF")
            net.add_node(m["method"], label=m["method"], color="#EF8A5B")
            net.add_edge(m["arxiv_id"], m["method"])
            for d in m.get("datasets", []):
                net.add_node(d, label=d, color="#5BEF8A")
                net.add_edge(m["arxiv_id"], d)
        net.save_graph("/tmp/graph.html")
        components.html(open("/tmp/graph.html").read(), height=520)
    else:
        st.info("No papers found for that method keyword yet -- try ingesting more papers first.")
