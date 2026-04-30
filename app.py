"""
Science Wiki Chatbot — RAG chatbot powered by Wikipedia + a local Ollama LLM.
Embeddings use HuggingFace sentence-transformers (no Ollama pull required).

Run:  streamlit run app.py
"""

import os
from pathlib import Path

import truststore
truststore.inject_into_ssl()  # use macOS/Windows native trust store — handles Zscaler CA

import streamlit as st
import wikipedia
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Config ─────────────────────────────────────────────────────────────────────
PERSIST_DIR = str(Path(__file__).parent / "chroma_db")
DEFAULT_LLM_MODEL = "llama3.2"          # registered via setup_llm.py
DEFAULT_EMBED_MODEL = "BAAI/bge-base-en-v1.5"

DEFAULT_TOPICS = [
    "Quantum mechanics", "General relativity", "Evolution", "DNA",
    "Photosynthesis", "Black hole", "Periodic table", "Thermodynamics",
    "Cell biology", "Climate change", "Big Bang", "Nervous system",
    "Plate tectonics", "Nuclear fusion", "CRISPR", "Vaccine",
    "Electromagnetic radiation", "Newton's laws of motion", "Gravity", "Atom",
]

SYSTEM_PROMPT = (
    "You are an expert science educator. Answer the user's question using ONLY "
    "the Wikipedia context provided below. If the answer is not covered by the "
    "context, say so clearly instead of guessing. Be accurate, educational, and "
    "well-structured.\n\nContext:\n{context}"
)

EXAMPLE_QUESTIONS = [
    "How does quantum entanglement work?",
    "What is the theory of evolution?",
    "How does photosynthesis convert light to energy?",
    "What happens at the event horizon of a black hole?",
    "How does CRISPR-Cas9 edit genes?",
    "What causes the greenhouse effect and climate change?",
    "What is DNA and how does it store genetic information?",
    "Explain the Big Bang theory",
]

# ── Page setup ─────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Science Wiki Chatbot", page_icon="🔬", layout="wide")
wikipedia.set_lang("en")


# ── Core helpers ───────────────────────────────────────────────────────────────
@st.cache_resource
def get_embeddings(embed_model: str) -> HuggingFaceEmbeddings:
    """Load HuggingFace embedding model (cached; downloads once on first run)."""
    return HuggingFaceEmbeddings(
        model_name=embed_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@st.cache_resource
def load_vectorstore(embed_model: str) -> Chroma | None:
    """Load ChromaDB vector store (cached across reruns)."""
    if not os.path.exists(PERSIST_DIR) or not os.listdir(PERSIST_DIR):
        return None
    return Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=get_embeddings(embed_model),
    )


@st.cache_resource
def get_llm(model: str) -> ChatOllama:
    """Initialise the Ollama chat model (cached across reruns)."""
    return ChatOllama(model=model, temperature=0.3)


def fetch_wikipedia_article(topic: str) -> Document | None:
    """Fetch a Wikipedia article as a LangChain Document."""
    def _make_doc(page) -> Document:
        return Document(
            page_content=page.content,
            metadata={"title": page.title, "url": page.url, "source": "wikipedia"},
        )
    try:
        return _make_doc(wikipedia.page(topic, auto_suggest=False))
    except wikipedia.DisambiguationError as e:
        best = next((o for o in e.options if topic.lower() in o.lower()), e.options[0])
        try:
            return _make_doc(wikipedia.page(best, auto_suggest=False))
        except Exception:
            return None
    except wikipedia.PageError:
        try:
            results = wikipedia.search(topic, results=3)
            for r in results:
                try:
                    return _make_doc(wikipedia.page(r, auto_suggest=False))
                except Exception:
                    continue
        except Exception:
            pass
        return None
    except Exception:
        return None


def ingest_topic(topic: str, embed_model: str) -> tuple[bool, str]:
    """Fetch a Wikipedia topic and add it to ChromaDB. Returns (success, message)."""
    doc = fetch_wikipedia_article(topic)
    if doc is None:
        return False, f"Could not fetch a Wikipedia article for '{topic}'"

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents([doc])
    embeddings = get_embeddings(embed_model)

    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        vs = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
        vs.add_documents(chunks)
    else:
        Chroma.from_documents(chunks, embedding=embeddings, persist_directory=PERSIST_DIR)

    # Invalidate cached vectorstore so next query picks up new data
    load_vectorstore.clear()
    return True, f"Added **{doc.metadata['title']}** ({len(chunks)} chunks)"


def answer_question(
    question: str, embed_model: str, llm_model: str, k: int
) -> tuple[str, list[str]]:
    """Run the RAG pipeline. Returns (answer, list_of_source_titles)."""
    vs = load_vectorstore(embed_model)
    if vs is None:
        return (
            "No knowledge base found. Add topics via the sidebar or run `python ingest.py`.",
            [],
        )

    retriever = vs.as_retriever(search_kwargs={"k": k})
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", "{input}")]
    )
    chain = create_retrieval_chain(
        retriever, create_stuff_documents_chain(get_llm(llm_model), prompt)
    )
    result = chain.invoke({"input": question})
    sources = list(
        {doc.metadata.get("title", "Unknown") for doc in result.get("context", [])}
    )
    return result["answer"], sources


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")

    llm_model = st.text_input(
        "LLM model (Ollama)", DEFAULT_LLM_MODEL,
        help="Model registered in Ollama via setup_llm.py  (e.g. llama3.2, mistral)"
    )
    embed_model = st.text_input(
        "Embedding model (HuggingFace)", DEFAULT_EMBED_MODEL,
        help="HuggingFace model ID — downloaded automatically on first use"
    )
    retrieval_k = st.slider(
        "Context chunks to retrieve", min_value=3, max_value=10, value=5,
        help="More chunks = more context, but slower responses"
    )

    st.divider()

    # ── Knowledge base status ───────────────────────────────────────────────────
    st.subheader("📚 Knowledge Base")
    kb_exists = os.path.exists(PERSIST_DIR) and bool(os.listdir(PERSIST_DIR))
    if kb_exists:
        # Show chunk/article count using paginated reads to avoid SQLite variable limit
        try:
            from langchain_chroma import Chroma as _Chroma
            _vs = _Chroma(persist_directory=PERSIST_DIR, embedding_function=get_embeddings(embed_model))
            n_chunks = _vs._collection.count()
            titles: set[str] = set()
            batch, offset = 500, 0
            while offset < n_chunks:
                page = _vs._collection.get(limit=batch, offset=offset, include=["metadatas"])
                for m in page["metadatas"]:
                    titles.add(m.get("title", ""))
                offset += batch
            st.success(f"Ready — {len(titles)} articles · {n_chunks:,} chunks")
        except Exception:
            st.success("Ready")
    else:
        st.warning("Empty — run `python ingest.py` in your terminal to load 500 topics")
        st.code("python ingest.py", language="bash")

    # ── Add a single topic ──────────────────────────────────────────────────────
    st.subheader("➕ Add a Topic")
    new_topic = st.text_input(
        "Wikipedia topic", placeholder="e.g. Quantum entanglement",
        key="new_topic_input"
    )
    if st.button("Add Topic", use_container_width=True):
        if new_topic.strip():
            with st.spinner(f"Fetching '{new_topic}' from Wikipedia and embedding…"):
                try:
                    ok, msg = ingest_topic(new_topic.strip(), embed_model)
                    (st.success if ok else st.error)(msg)
                except Exception as exc:
                    st.error(f"Error: {exc}")
        else:
            st.warning("Enter a topic name first.")

    st.divider()
    st.caption("Built with LangChain · ChromaDB · HuggingFace · Ollama · Wikipedia")


# ── Main UI ────────────────────────────────────────────────────────────────────
st.title("🔬 Science Wiki Chatbot")
st.caption(
    "Answers grounded in Wikipedia science articles — "
    "embeddings via HuggingFace, generation via a local Ollama LLM (GGUF)."
)

# ── Example questions ───────────────────────────────────────────────────────────
with st.expander("💡 Example questions — click to ask"):
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLE_QUESTIONS):
        if cols[i % 2].button(example, key=f"ex{i}", use_container_width=True):
            st.session_state["pending"] = example

# ── Session state init ─────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending" not in st.session_state:
    st.session_state.pending = None

# ── Render chat history ────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Resolve user input (typed or clicked example) ─────────────────────────────
user_input: str | None = None
if st.session_state.pending:
    user_input = st.session_state.pending
    st.session_state.pending = None
else:
    user_input = st.chat_input("Ask a science question…")

# ── Process message ────────────────────────────────────────────────────────────
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base and generating answer…"):
            try:
                answer, sources = answer_question(
                    user_input, embed_model, llm_model, retrieval_k
                )
                response = answer
                if sources:
                    links = " · ".join(
                        f"[{s}](https://en.wikipedia.org/wiki/{s.replace(' ', '_')})"
                        for s in sorted(sources)
                    )
                    response += f"\n\n---\n📖 **Sources:** {links}"
            except Exception as exc:
                response = (
                    f"⚠️ **Error:** {exc}\n\n"
                    "Please check that:\n"
                    "- Ollama is running: `ollama serve`\n"
                    f"- LLM is registered: `python setup_llm.py`\n"
                    "- Knowledge base exists: `python ingest.py`"
                )
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})

# ── First-run setup guide ──────────────────────────────────────────────────────
if not kb_exists and not st.session_state.messages:
    st.info(
        "**Knowledge base is empty.** Run this in your terminal first:\n\n"
        "```bash\n"
        "python ingest.py\n"
        "```\n"
        "This fetches ~500 Wikipedia science articles and builds the vector store. "
        "Expect **20–40 min** on first run (embedding model downloads, then processes all articles). "
        "Once done, reload this page and start asking questions.\n\n"
        "To add a single topic without re-running, use the **➕ Add a Topic** box in the sidebar."
    )
