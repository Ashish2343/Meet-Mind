# MeetMind — AI Meeting Intelligence

> Paste a YouTube link or drop a recording. Get a transcript, summary, action items, decisions, open questions — and then **chat with your meeting** using RAG.

---

## What it does

MeetMind runs a local AI pipeline on any video or audio source and turns it into structured, queryable intelligence.

| Stage | What happens |
|-------|--------------|
| **Acquire** | Downloads audio from YouTube via `yt-dlp`, or accepts a local MP4/MP3/WAV file |
| **Transcribe** | Runs OpenAI Whisper locally — no API key, no data leaves your machine |
| **Translate** | Auto-detects Hindi (and other languages) and translates to English via `deep-translator` |
| **Analyse** | Calls Mistral LLM through LangChain LCEL to produce a title, summary, action items, key decisions, and open questions |
| **Index** | Chunks the transcript and stores embeddings in a local ChromaDB vector store |
| **Chat** | Answers freeform questions about the meeting using a RAG chain (retrieval + Mistral generation) |

---

## Project structure

```
Video-Agent/
├── app.py                  # Streamlit UI (run this)
├── main.py                 # CLI entry point
│
├── core/
│   ├── transcriber.py      # Whisper speech-to-text + translation
│   ├── summarize.py        # Title + summary generation (Mistral)
│   ├── extractor.py        # Action items / decisions / questions extraction
│   ├── rag_engine.py       # RAG chain: retrieval + answer generation
│   └── vector_store.py     # ChromaDB setup and document indexing
│
├── utils/
│   └── audio_processor.py  # yt-dlp download + pydub chunking
│
├── downloads/              # Auto-created; stores downloaded/chunked WAV files
├── vector_db/              # Auto-created; local ChromaDB persistence
│
├── requirements.txt
├── pyproject.toml
└── .env                    # Your API keys (not committed)
```

---

## Quickstart

### 1 — Prerequisites

- Python 3.10+
- [FFmpeg](https://ffmpeg.org/download.html) installed and on your `PATH`

```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt install ffmpeg

# Windows (via Chocolatey)
choco install ffmpeg
```

### 2 — Clone and install

```bash
git clone https://github.com/your-username/Video-Agent.git
cd Video-Agent
```

Using `uv` (recommended — lockfile already present):

```bash
uv sync
```

Or plain pip:

```bash
pip install -r requirements.txt
```

### 3 — Configure environment

Create a `.env` file in the project root:

```env
MISTRAL_API_KEY=your_mistral_api_key_here
```

Get a free Mistral API key at [console.mistral.ai](https://console.mistral.ai).

### 4 — Run

**Streamlit UI (recommended):**

```bash
streamlit run app.py
```

**CLI:**

```bash
python main.py
# → Enter YouTube URL or local file path: https://youtube.com/watch?v=...
```

---

## Usage

### YouTube video

Paste any YouTube URL — MeetMind downloads the audio, transcribes it, and processes it end-to-end.

```
https://www.youtube.com/watch?v=dQw4w9WgXcQ
```

### Local file

Supported formats: `.mp4`, `.mp3`, `.wav`, `.m4a`, `.mov`, `.webm`

```
/home/user/recordings/team-standup-2025-06-17.mp3
```

### Chat with your meeting

After analysis, switch to the **Chat** tab (UI) or the interactive prompt (CLI) and ask anything:

```
You: What were the action items assigned to the frontend team?
You: What decision was made about the API deadline?
You: Did anyone raise concerns about the budget?
```

---

## Stack

| Layer | Technology |
|-------|------------|
| Audio download | [`yt-dlp`](https://github.com/yt-dlp/yt-dlp) |
| Audio processing | [`pydub`](https://github.com/jiaaro/pydub) + FFmpeg |
| Speech-to-text | [OpenAI Whisper](https://github.com/openai/whisper) (runs **locally**) |
| Translation | [`deep-translator`](https://github.com/nidhaloff/deep-translator) |
| LLM | [Mistral AI](https://mistral.ai) via `langchain-mistralai` |
| Orchestration | [LangChain](https://www.langchain.com/) LCEL |
| Embeddings | `sentence-transformers` (HuggingFace, runs **locally**) |
| Vector store | [ChromaDB](https://www.trychroma.com/) (persisted locally in `vector_db/`) |
| UI | [Streamlit](https://streamlit.io/) |

**No audio or transcript data is sent to any external service** except the Mistral API for text generation. Whisper and embeddings run fully on your machine.

---

## Configuration

All tuneable knobs are in the relevant `core/` module. Key ones:

| Setting | File | Default |
|---------|------|---------|
| Whisper model size | `core/transcriber.py` | `base` |
| Chunk size for RAG | `core/vector_store.py` | `500` tokens |
| Chunk overlap | `core/vector_store.py` | `50` tokens |
| Mistral model | `core/summarize.py` | `mistral-large-latest` |
| ChromaDB path | `core/vector_store.py` | `./vector_db` |

To use a larger (more accurate) Whisper model, change `"base"` to `"small"`, `"medium"`, or `"large"` — at the cost of more RAM and processing time.

---

## How the RAG pipeline works

```
Transcript
    │
    ▼
Text Splitter (tiktoken, 500-token chunks with 50-token overlap)
    │
    ▼
HuggingFace Embeddings (sentence-transformers/all-MiniLM-L6-v2)
    │
    ▼
ChromaDB Vector Store  ◄──── persisted to ./vector_db/
    │
    ▼  (on each question)
Top-k Retrieval (cosine similarity)
    │
    ▼
Mistral LLM  ──► Answer
```

The vector store persists across runs, so re-running the same source skips re-indexing.

---

## Known limitations

- **Long videos:** Whisper runs in real-time ratio (~1× speed on CPU). A 1-hour video takes ~1 hour to transcribe on CPU. Use a GPU or the `medium`/`large` model for better accuracy trade-offs.
- **Language support:** Translation currently targets English. Other target languages require adjusting `deep-translator` settings in `core/transcriber.py`.
- **ChromaDB reuse:** The vector store accumulates entries across sessions. To start fresh, delete the `vector_db/` directory.

---

## License

MIT