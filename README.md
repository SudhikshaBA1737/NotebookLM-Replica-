# NotebookLM

A simplified NotebookLM-style application built with Streamlit, Python, Ollama, LangChain, LangGraph, ChromaDB, and Tavily. Users can upload PDFs, chat with their documents using RAG, optionally bring in web search, and save study notes from assistant responses.

## Features

### Day 1 to Day 5 Concept Mapping

- Day 1: Persona-style prompt design for answering and note summarization.
- Day 2: PDF upload and processing with `PyPDFLoader` plus chunking via `RecursiveCharacterTextSplitter`.
- Day 3: Retrieval-Augmented Generation with ChromaDB, Ollama embeddings, metadata, and filtered retrieval by selected documents.
- Day 4: Tool-enabled workflow with document search, optional Tavily web search, and note saving.
- Day 5: LangGraph workflow with conditional routing across `classify_intent`, `retrieve_documents`, `web_search`, `generate_response`, and `save_note`.

## Tech Stack

- Frontend: Streamlit
- LLM: Ollama `llama3.2:3b`
- Embeddings: Ollama `nomic-embed-text`
- Framework: LangChain
- Orchestration: LangGraph
- Vector Database: ChromaDB
- Web Search: Tavily API
- Storage: Local filesystem

## Project Structure

```text
notebook-lm/
├── app.py
├── requirements.txt
├── .env
├── .env.example
├── config.py
├── components/
│   ├── sidebar.py
│   ├── chat.py
│   └── notes.py
├── core/
│   ├── prompts.py
│   ├── document_processor.py
│   ├── vector_store.py
│   ├── rag_chain.py
│   ├── agents.py
│   └── graph.py
├── storage/
│   ├── uploads/
│   ├── chroma_db/
│   └── notes/
└── utils/
    └── helpers.py
```

## Ollama Setup

1. Install Ollama from [ollama.com](https://ollama.com/).
2. Pull the required models:

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

3. Verify the Ollama server:

```bash
curl http://localhost:11434/api/tags
```

## Environment Variables

Copy `.env.example` to `.env` and fill in your real values:

```env
TAVILY_API_KEY=tvly-your-key-here
OLLAMA_BASE_URL=http://localhost:11434
```

## How To Run Locally

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the app:

```bash
streamlit run app.py
```

## UI Overview

- Sidebar: PDF upload, document selection, and web search toggle.
- Chat area: Streamlit chat interface using `st.chat_message` and `st.chat_input`.
- Notes panel: Saved markdown notes shown as collapsible cards plus a `Download All Notes` button.

## LangGraph Diagram

The app displays the generated Mermaid graph directly inside the UI. The workflow includes:

- `classify_intent`
- `retrieve_documents`
- `web_search`
- `generate_response`
- `save_note`

## Screenshots

Add screenshots after you run the project locally:

- `screenshots/ui.png` for the 3-panel interface
- `screenshots/langgraph.png` for the graph view

## Notes

- Retrieval uses top-`k=4` chunks.
- PDF chunks include `filename`, `page_number`, and `upload_date` metadata.
- Chroma filtering is applied using selected document filenames.
- Web search is only used when enabled from the sidebar.
