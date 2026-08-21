import streamlit as st
from foundry_local_sdk import Configuration, FoundryLocalManager
from docx import Document as DocxDocument
import math, sqlite3, json, os
from pypdf import PdfReader
from dotenv import load_dotenv
from groq import Groq

st.set_page_config(
    page_title="Local RAG Assistant",
    page_icon="🧠",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.main {
    background: linear-gradient(180deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
}

.stApp {
    background: linear-gradient(180deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
}

.hero-title {
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a18cd1, #fbc2eb);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 0.2rem;
}

.hero-subtitle {
    text-align: center;
    color: #cfc9e8;
    font-size: 1.05rem;
    margin-bottom: 1.5rem;
}

section[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.04);
    border-right: 1px solid rgba(255,255,255,0.08);
}

.stChatMessage {
    background: rgba(255, 255, 255, 0.06) !important;
    border-radius: 14px !important;
    border: 1px solid rgba(255,255,255,0.08);
}

div[data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,0.05);
    border-radius: 12px;
    border: 1px dashed #a18cd1;
}

.status-pill {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 999px;
    font-size: 0.8rem;
    background: rgba(161, 140, 209, 0.2);
    color: #d9c9f5;
    margin: 2px 4px 2px 0;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero-title">🧠 Local RAG Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">Upload your documents. Ask anything. Runs 100% on your own machine.</div>', unsafe_allow_html=True)


def cosine_similarity(a, b):
    dotProduct = sum(a[i] * b[i] for i in range(len(a)))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    return dotProduct / (norm_a * norm_b) if norm_a and norm_b else 0.0


def find_relevant(query_embedding, doc_embeddings, top_k=3):
    scores = []
    for i, doc_emb in enumerate(doc_embeddings):
        score = cosine_similarity(query_embedding, doc_emb)
        scores.append((i, score))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


def chunk_text(text, chunk_size=500):
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i + chunk_size])
    return chunks


def extract_text(filepath, filename):
    if filename.endswith(".txt") or filename.endswith(".md"):
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    elif filename.endswith(".pdf"):
        reader = PdfReader(filepath)
        full_text = ""
        for page in reader.pages:
            text = page.extract_text()
            if text:
                full_text += text
        return full_text
    elif filename.endswith(".docx"):
        doc = DocxDocument(filepath)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return ""


CASUAL_PHRASES = ["thank you", "thanks", "hello", "hi", "bye", "goodbye", "ok", "okay"]
LOCAL_CHAT_MODEL = "qwen2.5-1.5b"
GROQ_CHAT_MODEL = "openai/gpt-oss-120b"


def stream_local_response(chat_client, messages):
    for chunk in chat_client.complete_streaming_chat(messages):
        if not getattr(chunk, "choices", None):
            continue
        delta = chunk.choices[0].delta
        content = getattr(delta, "content", None)
        if content:
            yield content


def stream_groq_response(groq_client, messages, model):
    stream = groq_client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
    )
    for chunk in stream:
        if not getattr(chunk, "choices", None):
            continue
        delta = chunk.choices[0].delta
        content = getattr(delta, "content", None)
        if content:
            yield content


def stream_response(chat_client, groq_client, provider_mode, messages):
    if provider_mode == "Local":
        yield from stream_local_response(chat_client, messages)
        return

    if groq_client is None:
        raise RuntimeError("GROQ_API_KEY missing. Set it in .env to use Groq mode.")
    yield from stream_groq_response(groq_client, messages, GROQ_CHAT_MODEL)


def render_streamed_reply(placeholder, response_hint, chat_client, groq_client, provider_mode, messages):
    full_response = ""
    try:
        for content in stream_response(chat_client, groq_client, provider_mode, messages):
            full_response += content
            placeholder.markdown(response_hint + full_response + "▌")
    except Exception as exc:
        full_response = f"Generation failed: {exc}"
    placeholder.markdown(response_hint + full_response)
    return full_response


@st.cache_resource(show_spinner=False)
def load_models():
    manager = FoundryLocalManager.instance
    if manager is None:
        config = Configuration(app_name="streamlit_rag")
        FoundryLocalManager.initialize(config)
        manager = FoundryLocalManager.instance

    try:
        manager.start_web_service()
    except Exception:
        pass

    chat_model = manager.catalog.get_model(LOCAL_CHAT_MODEL)
    chat_model.download(lambda p: None)
    chat_model.load()
    chat_client = chat_model.get_chat_client()

    embedding_model = manager.catalog.get_model("qwen3-embedding-0.6b")
    embedding_model.download(lambda p: None)
    embedding_model.load()
    embedding_client = embedding_model.get_embedding_client()

    return chat_client, embedding_client


@st.cache_resource(show_spinner=False)
def get_db_connection():
    conn = sqlite3.connect("knowledge.db", check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY,
            filename TEXT,
            content TEXT,
            embedding TEXT
        )
    """)
    conn.commit()
    return conn


if "messages" not in st.session_state:
    st.session_state.messages = []


load_dotenv(override=True)
groq_api_key = os.getenv("GROQ_API_KEY")
groq_client = Groq(api_key=groq_api_key) if groq_api_key else None


with st.spinner("Loading models (check your terminal for progress)..."):
    chat_client, embedding_client = load_models()

conn = get_db_connection()


with st.sidebar:
    st.markdown("### 📂 Your Documents")
    uploaded_files = st.file_uploader(
        "Upload .txt, .pdf, .docx, or .md files",
        type=["txt", "pdf", "docx", "md"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        os.makedirs("uploads", exist_ok=True)
        if st.button("📥 Index these documents", use_container_width=True):
            progress = st.progress(0, text="Starting...")
            for idx, uploaded_file in enumerate(uploaded_files):
                filepath = os.path.join("uploads", uploaded_file.name)
                with open(filepath, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                already_indexed = conn.execute(
                    "SELECT COUNT(*) FROM documents WHERE filename = ?", (uploaded_file.name,)
                ).fetchone()[0] > 0

                if already_indexed:
                    progress.progress((idx + 1) / len(uploaded_files), text=f"{uploaded_file.name} already indexed")
                    continue

                text = extract_text(filepath, uploaded_file.name)
                if not text.strip():
                    progress.progress((idx + 1) / len(uploaded_files), text=f"{uploaded_file.name}: no text found")
                    continue

                progress.progress((idx + 1) / len(uploaded_files), text=f"Indexing {uploaded_file.name}...")
                for chunk in chunk_text(text):
                    response = embedding_client.generate_embedding(chunk)
                    embedding = response.data[0].embedding
                    conn.execute(
                        "INSERT INTO documents (filename, content, embedding) VALUES (?, ?, ?)",
                        (uploaded_file.name, chunk, json.dumps(embedding))
                    )
            conn.commit()
            progress.empty()
            st.success("Indexing complete!")

    indexed_files = [row[0] for row in conn.execute("SELECT DISTINCT filename FROM documents").fetchall()]

    st.markdown("### 📚 Indexed Files")
    if indexed_files:
        for f in indexed_files:
            st.markdown(f'<span class="status-pill">📄 {f}</span>', unsafe_allow_html=True)
    else:
        st.caption("No documents indexed yet.")

    st.divider()
    threshold = st.slider("Relevance threshold", 0.0, 1.0, 0.3, 0.05)
    provider_mode = st.selectbox("Generation provider", ["Local", "Groq"])
    active_model = LOCAL_CHAT_MODEL if provider_mode == "Local" else GROQ_CHAT_MODEL
    st.caption(f"Active generation model: {active_model}")

    if provider_mode != "Local" and not groq_api_key:
        st.warning("GROQ_API_KEY not found in .env. Groq mode will fail.")

    if st.button("🗑️ Clear all documents", use_container_width=True):
        conn.execute("DELETE FROM documents")
        conn.commit()
        st.rerun()


rows = conn.execute("SELECT content, embedding FROM documents").fetchall()
documents = [row[0] for row in rows]
doc_embeddings = [json.loads(row[1]) for row in rows]


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_query = st.chat_input("Ask something about your documents...")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""
        response_hint = ""

        if user_query.lower().strip(" .!") in CASUAL_PHRASES:
            response_hint = "_Mode: {} | Source: general_\n\n".format(provider_mode)
            messages = [
                {"role": "system", "content": "You are a friendly assistant. Respond naturally and briefly."},
                {"role": "user", "content": user_query},
            ]
            full_response = render_streamed_reply(
                placeholder, response_hint, chat_client, groq_client, provider_mode, messages
            )

        elif not documents:
            if provider_mode == "Groq":
                response_hint = "_Mode: Groq | Source: general (no documents indexed)_\n\n"
                messages = [
                    {"role": "system", "content": "You are a helpful assistant. Answer clearly and briefly."},
                    {"role": "user", "content": user_query},
                ]
                full_response = render_streamed_reply(
                    placeholder, response_hint, chat_client, groq_client, provider_mode, messages
                )
            else:
                full_response = "No documents indexed yet — upload something in the sidebar first."
                placeholder.markdown(full_response)

        else:
            query_response = embedding_client.generate_embedding(user_query)
            query_embedding = query_response.data[0].embedding

            relevant = find_relevant(query_embedding, doc_embeddings, top_k=3)
            context_pieces = [documents[i] for i, score in relevant if score > threshold]

            if context_pieces:
                response_hint = "_Mode: {} | Source: document context_\n\n".format(provider_mode)
                context = "\n".join(context_pieces)
                messages = [
                    {
                        "role": "system",
                        "content": (
                            "Answer the user's question using only the following context. "
                            "If the context doesn't contain enough information, say so honestly instead of guessing. "
                            "Keep your answer brief and direct.\n\n"
                            f"Context:\n{context}"
                        ),
                    },
                    {"role": "user", "content": user_query},
                ]
                full_response = render_streamed_reply(
                    placeholder, response_hint, chat_client, groq_client, provider_mode, messages
                )
            else:
                if provider_mode == "Groq":
                    response_hint = "_Mode: Groq | Source: general (no relevant document)_\n\n"
                    messages = [
                        {
                            "role": "system",
                            "content": (
                                "You are a helpful assistant. No relevant RAG context was found, "
                                "so answer from your general knowledge and state uncertainty when needed."
                            ),
                        },
                        {"role": "user", "content": user_query},
                    ]
                    full_response = render_streamed_reply(
                        placeholder, response_hint, chat_client, groq_client, provider_mode, messages
                    )
                else:
                    full_response = "No relevant document found for that question."
                    placeholder.markdown(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})