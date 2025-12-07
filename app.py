# app.py
import streamlit as st
import os
from dotenv import load_dotenv
from typing import List

# load env
load_dotenv()

# Use the local files you already have
from pdfreader import read_pdf                            
from chunker import chunk_pages                           
from embedder import embed_chunks, embed_User_query       
from vectorstore import store_in_pinecone, search_in_pinecone  
from llm import query_llm_with_context                     

# config
st.set_page_config(page_title="RAG Resume / Doc Query", layout="centered")
st.title("Chatbot QA — LLM-powered RAG Document Assistant")

DOC_PATH = "resources/HRPolicy.pdf"  # adjust if your file lives elsewhere

st.markdown(
    "This app uses the local `HRPolicy.pdf` (no upload). Click **Reindex documents** if you changed the file."
)

# ---- Reindex section ----
if st.button("Reindex documents (read → chunk → embed → upsert)"):
    if not os.path.exists(DOC_PATH):
        st.error(f"Document not found at: {DOC_PATH}")
    else:
        try:
            st.info("Reading document...")
            pages = read_pdf(DOC_PATH)  # returns list of page texts
            st.success(f"Read {len(pages)} pages from {os.path.basename(DOC_PATH)}")
        except Exception as e:
            st.error(f"Error reading PDF: {e}")
            pages = []

        if pages:
            st.info("Chunking document...")
            chunks = chunk_pages(pages, chunk_size=900, chunk_overlap=150)
            st.success(f"Created {len(chunks)} chunks")

            st.info("Embedding chunks (this may take a while)...")
            try:
                embeddings = embed_chunks(chunks)
                st.success("Embedding completed")
            except Exception as e:
                st.error(f"Embedding failed: {e}")
                embeddings = None

            if embeddings:
                try:
                    store_in_pinecone(chunks, embeddings, namespace="")  # use default namespace
                    st.success("Chunks stored in Pinecone ✅")
                except Exception as e:
                    st.error(f"Storing to Pinecone failed: {e}")

st.markdown("---")

# ---- Query UI ----
st.subheader("Ask a question about the HR policy")
query = st.text_input("Enter your query", value="how many working day in week?")
top_k = st.number_input("Top K matches to retrieve", min_value=1, max_value=10, value=4, step=1)

if st.button("Run Query"):
    if not query.strip():
        st.warning("Please type a query.")
    else:
        with st.spinner("Embedding query and searching..."):
            try:
                qvec = embed_User_query(query)  # embed query vector
            except Exception as e:
                st.error(f"Error embedding query: {e}")
                qvec = None

        matched_chunks: List[str] = []
        if qvec is not None:
            try:
                matched_chunks = search_in_pinecone(qvec, top_k=top_k, namespace="")
            except Exception as e:
                st.error(f"Error searching Pinecone: {e}")
                matched_chunks = []

        # EXACT terminal-like output format
        st.write("")  # small spacer
        st.markdown(f"**Found {len(matched_chunks)} matches for the query.**")

        # Build the context and call LLM for the final answer
        if matched_chunks:
            context = "\n\n---\n\n".join(matched_chunks)
            try:
                answer = query_llm_with_context(query, context)
            except Exception as e:
                st.error(f"Error calling LLM: {e}")
                answer = ""

            # Display LLM output with same style as terminal
            if answer:
                st.write(answer)
            else:
                st.write("No answer generated from LLM based on retrieved context.")
        else:
            st.write("No matches found; cannot generate an answer.")

# Optional: show the raw matched chunks below for debugging/copy
if st.checkbox("Show retrieved chunks (debug)"):
    try:
        # If you did a query in this session, matched_chunks may exist in memory.
        # We'll attempt to show them; otherwise just an empty list.
        from streamlit import session_state as ss
    except Exception:
        ss = None

    # try to display last search results if available (best-effort)
    if "matched_chunks" in globals() and matched_chunks:
        for i, chunk in enumerate(matched_chunks, start=1):
            st.markdown(f"**Match {i}:**")
            st.write(chunk)
    else:
        st.write("No chunks available to show in this run.")

st.caption("Notes: Uses local HRPolicy.pdf & your existing embedding/search/LLM functions. Reindex when the source file changes.")
