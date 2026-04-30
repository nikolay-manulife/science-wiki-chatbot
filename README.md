# Science Wiki Chatbot

A fully local RAG (Retrieval-Augmented Generation) chatbot that answers science questions using Wikipedia articles as its knowledge base. It runs entirely on your machine — no cloud APIs required.

## How it works

1. **Ingest** — Wikipedia science articles (~500 topics across Physics, Chemistry, Biology, Earth Science, and more) are fetched, split into chunks, embedded with a HuggingFace model, and stored in a local ChromaDB vector store.
2. **Query** — When you ask a question, relevant chunks are retrieved from ChromaDB and passed as context to a local Ollama LLM, which generates a grounded answer.

## Repo structure

```
ingest.py          # One-time ingestion script: fetches Wikipedia → ChromaDB
setup_llm.py       # Downloads a GGUF model and registers it with Ollama
app.py             # Streamlit web UI
api.py             # FastAPI REST API (alternative interface)
requirements.txt   # Python dependencies
chroma_db/         # Generated vector store (created by ingest.py)
```

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate    # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Install and start Ollama

Download from [ollama.com](https://ollama.com), then start it:

```bash
ollama serve
```

### 4. Download and register the LLM

```bash
python setup_llm.py
```

This downloads the default Llama 3.2 3B (Q4_K_M) GGUF from HuggingFace and registers it with Ollama. Run `python setup_llm.py --list` to see other model options.

### 5. Ingest Wikipedia articles

```bash
python ingest.py
```

This fetches ~500 science articles and builds the vector store in `chroma_db/`. Expect 20–40 minutes on first run. You only need to do this once.

To ingest specific topics only:

```bash
python ingest.py --topics "Gravity" "DNA" "Black hole"
```

## Running the UI

```bash
streamlit run app.py
```

Opens a browser at `http://localhost:8501`. From there you can:
- Ask any science question
- Pick from example questions
- Add new Wikipedia topics to the knowledge base on the fly

## Running the REST API (optional)

```bash
python api.py
```

API available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

Example request:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How does CRISPR work?"}'
```

## Models

| Key | Model | RAM | Notes |
|-----|-------|-----|-------|
| `llama3.2-3b-q4` | Llama 3.2 3B | ~3 GB | Default, recommended |
| `llama3.2-3b-q8` | Llama 3.2 3B | ~4.5 GB | Higher quality |
| `llama3.2-1b-q4` | Llama 3.2 1B | ~1 GB | Fastest, minimal RAM |
| `llama3.1-8b-q4` | Llama 3.1 8B | ~6 GB | Best quality |
| `mistral-7b-q4`  | Mistral 7B   | ~5.5 GB | Great quality |

To use a different model:

```bash
python setup_llm.py --list                  # see all options
python setup_llm.py llama3.1-8b-q4         # download and register
```
