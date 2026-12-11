# Domain Knowledge Assistant

A Streamlit RAG chatbot that answers questions from uploaded PDFs, shows its sources and similarity scores, and declines to answer when retrieval finds no sufficiently relevant context.

**[Live Demo](https://itzmelk-rag-chatbot-app-p9nqez.streamlit.app)**

## Features

- Session-specific Chroma collections; documents from one app session are not included in another session's retrieval.
- Automatic PDF indexing on upload, with progress shown in Streamlit.
- Page-aware chunk metadata and a library showing page and chunk counts.
- Include or exclude individual library documents from retrieval, or delete them from the collection.
- Grounded Gemini answers with a green, amber, or red confidence badge and an expandable source list containing document, page, similarity, and snippet.
- No Gemini request when no retrieved chunk meets the similarity threshold; the app displays a fallback instead.
- Suggested questions after indexing, a clear-chat control, and an empty state that reflects whether the collection contains documents.
- A main-area uploader when the current session has no indexed documents, including on mobile layouts where the sidebar may be hidden.

Each session uses its own Chroma collection under `chroma_db/`. Documents are stored in that local persistent database until deleted; the session-specific collection keeps retrieval isolated.

## Run locally

1. Create and activate a Python virtual environment.
2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Configure `GEMINI_API_KEY` in your environment or `.env` file.
4. Start Streamlit:

   ```powershell
   python -m streamlit run app.py
   ```

## Retrieval behavior

PDF text is extracted page by page, split into roughly 800-character chunks with 150-character overlap, embedded with the local `all-MiniLM-L6-v2` model, and stored in Chroma. The default minimum similarity is `0.15` (`SIMILARITY_THRESHOLD` can override it). Only chunks at or above the threshold are passed to Gemini.

To re-index documents stored before the current chunking settings, delete them from the Library, clear all files from the uploader, then upload the PDFs again. Existing collection entries are not automatically replaced by files with the same name.
