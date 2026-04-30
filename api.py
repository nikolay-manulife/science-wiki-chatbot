"""
Science Wiki Chatbot — REST API
Run:  python api.py
Docs: http://localhost:8000/docs
"""

import os
from pathlib import Path

import truststore
truststore.inject_into_ssl()

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

# ── Config ─────────────────────────────────────────────────────────────────────
PERSIST_DIR = str(Path(__file__).parent / "chroma_db")
DEFAULT_LLM_MODEL = "llama3.2"
DEFAULT_EMBED_MODEL = "BAAI/bge-base-en-v1.5"

SYSTEM_PROMPT = (
    "You are an expert science educator. Answer the user's question using ONLY "
    "the Wikipedia context provided below. If the answer is not covered by the "
    "context, say so clearly instead of guessing. Be accurate, educational, and "
    "well-structured.\n\nContext:\n{context}"
)

# ── Lazy-loaded singletons ─────────────────────────────────────────────────────
_embeddings: HuggingFaceEmbeddings | None = None
_vectorstore: Chroma | None = None
_llm: ChatOllama | None = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=DEFAULT_EMBED_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def get_vectorstore() -> Chroma:
    global _vectorstore
    if _vectorstore is None:
        if not os.path.exists(PERSIST_DIR) or not os.listdir(PERSIST_DIR):
            raise RuntimeError(
                "Knowledge base not found. Run `python ingest.py` first."
            )
        _vectorstore = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=get_embeddings(),
        )
    return _vectorstore


def get_llm(model: str) -> ChatOllama:
    global _llm
    if _llm is None or _llm.model != model:
        _llm = ChatOllama(model=model, temperature=0.3)
    return _llm


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Science Wiki Chatbot API",
    description="RAG-based Q&A over Wikipedia science articles using a local LLM.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ────────────────────────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=3, example="How does quantum entanglement work?")
    model: str = Field(DEFAULT_LLM_MODEL, example="llama3.2")
    k: int = Field(5, ge=1, le=20, description="Number of context chunks to retrieve")


class Source(BaseModel):
    title: str
    url: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]


class StatusResponse(BaseModel):
    status: str
    articles: int
    chunks: int
    embed_model: str
    llm_model: str


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/", summary="Health check")
def root():
    return {"status": "ok", "service": "Science Wiki Chatbot API"}


def _get_db_stats(vs: Chroma) -> tuple[int, int]:
    """Return (num_articles, num_chunks) safely using paginated reads."""
    chunks = vs._collection.count()
    titles: set[str] = set()
    batch = 500
    offset = 0
    while offset < chunks:
        page = vs._collection.get(
            limit=batch, offset=offset, include=["metadatas"]
        )
        for m in page["metadatas"]:
            titles.add(m.get("title", ""))
        offset += batch
    return len(titles), chunks


@app.get("/status", response_model=StatusResponse, summary="Knowledge base stats")
def status():
    try:
        vs = get_vectorstore()
        articles, chunks = _get_db_stats(vs)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return StatusResponse(
        status="ready",
        articles=articles,
        chunks=chunks,
        embed_model=DEFAULT_EMBED_MODEL,
        llm_model=DEFAULT_LLM_MODEL,
    )


@app.post("/ask", response_model=AnswerResponse, summary="Ask a science question")
def ask(body: QuestionRequest):
    try:
        vs = get_vectorstore()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    retriever = vs.as_retriever(search_kwargs={"k": body.k})
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", "{input}")]
    )
    try:
        chain = create_retrieval_chain(
            retriever,
            create_stuff_documents_chain(get_llm(body.model), prompt),
        )
        result = chain.invoke({"input": body.question})
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"LLM error: {e}. Is Ollama running? Is model '{body.model}' registered?",
        )

    # Deduplicate sources while preserving title + url
    seen = set()
    sources: list[Source] = []
    for doc in result.get("context", []):
        title = doc.metadata.get("title", "Unknown")
        url = doc.metadata.get("url", f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}")
        if title not in seen:
            seen.add(title)
            sources.append(Source(title=title, url=url))

    return AnswerResponse(
        question=body.question,
        answer=result["answer"],
        sources=sorted(sources, key=lambda s: s.title),
    )


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
