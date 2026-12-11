"""Shared cached clients and models for the RAG chatbot."""

import os

import chromadb
import streamlit as st
from sentence_transformers import SentenceTransformer

from config import CHROMA_DIR, EMBEDDING_MODEL_NAME, GEMINI_MODEL_NAME


@st.cache_resource
def get_embedding_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it across app reruns."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@st.cache_resource
def get_chroma_client():
    """Reuse the persistent Chroma client across app reruns."""
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


@st.cache_resource
def get_gemini_model():
    """Configure and reuse the Gemini model across app reruns."""
    import google.generativeai as genai

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in the .env file.")

    genai.configure(api_key=api_key)
    return genai.GenerativeModel(model_name=GEMINI_MODEL_NAME)
