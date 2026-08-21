# Local RAG Assistant

A Streamlit-based Retrieval-Augmented Generation (RAG) chat app that runs entirely on your own machine using [Foundry Local](https://github.com/microsoft/Foundry-Local), with an optional Groq cloud fallback for generation.

Upload documents (`.txt`, `.md`, `.pdf`, `.docx`), the app chunks and embeds them locally, stores them in a SQLite database, and answers your questions using only the relevant retrieved context.

## Features

- 📂 Upload and index `.txt`, `.md`, `.pdf`, and `.docx` files
- 🔎 Local embeddings (`qwen3-embedding-0.6b`) + cosine-similarity retrieval
- 🧠 Local chat generation (`qwen2.5-1.5b`) via Foundry Local — no data leaves your machine
- ☁️ Optional Groq mode (`openai/gpt-oss-120b`) for cloud-based generation
- 💾 Persistent local storage of indexed documents in SQLite (`knowledge.db`)
- 🎛️ Adjustable relevance threshold for retrieval

## Requirements

- Python 3.11+
- [Foundry Local](https://github.com/microsoft/Foundry-Local) installed and available on your machine (used to download and serve the local models)
- A [Groq](https://console.groq.com/) API key (optional, only needed for Groq generation mode)

## Setup

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   ./.venv/Scripts/Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   ./.venv/Scripts/python.exe -m pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and fill in your Groq API key (only required if you plan to use Groq mode):
   ```env
   GROQ_API_KEY=your_real_key
   ```

## Run

```powershell
./.venv/Scripts/python.exe -m streamlit run app.py
```

On first run, Foundry Local will download and load the local chat and embedding models — this can take a while and progress is logged to the terminal.

## Usage

1. Upload one or more documents in the sidebar and click **Index these documents**.
2. Pick a generation provider (**Local** or **Groq**) and adjust the relevance threshold if needed.
3. Ask a question in the chat box — the assistant retrieves the most relevant chunks from your indexed documents and answers using only that context.
4. Use **Clear all documents** to wipe the index and start over.

## Notes

- `knowledge.db` and the `uploads/` folder are created locally and are not committed to the repo.
- Never commit your `.env` file — it holds your real API key(s).
