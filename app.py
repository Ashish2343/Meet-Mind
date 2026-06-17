import streamlit as st
import time
from dotenv import load_dotenv

# ── page config must be first ──────────────────────────────────────────────
st.set_page_config(
    page_title="MeetMind – AI Meeting Intelligence",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()

# ── lazy imports (won't crash if deps are missing in preview) ───────────────
try:
    from utils.audio_processor import process_input
    from core.transcriber import transcribe_all
    from core.summarize import summarize, generate_title
    from core.extractor import extract_action_items, extract_key_decisions, extract_questions
    from core.rag_engine import build_rag_chain, ask_question
    PIPELINE_AVAILABLE = True
except ImportError:
    PIPELINE_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════════════
# STYLES
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root palette ── */
:root {
    --bg:         #0d1117;
    --surface:    #161b22;
    --surface2:   #1e2530;
    --border:     #2a3140;
    --indigo:     #6366f1;
    --indigo-dim: #3730a3;
    --indigo-glow:#818cf8;
    --green:      #34d399;
    --amber:      #fbbf24;
    --rose:       #fb7185;
    --text:       #e6edf3;
    --text-muted: #8b949e;
    --mono:       'JetBrains Mono', monospace;
    --sans:       'Inter', sans-serif;
}

/* ── Base overrides ── */
html, body, [class*="css"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--sans) !important;
}
.stApp { background-color: var(--bg) !important; }

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem 4rem !important; max-width: 1200px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: var(--surface) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: var(--text) !important;
}

/* ── Inputs ── */
.stTextInput > div > div > input,
.stTextArea textarea {
    background-color: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: var(--sans) !important;
    font-size: 0.9rem !important;
}
.stTextInput > div > div > input:focus,
.stTextArea textarea:focus {
    border-color: var(--indigo) !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.18) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--indigo), var(--indigo-dim)) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: var(--sans) !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 0.55rem 1.4rem !important;
    transition: all .2s ease !important;
    letter-spacing: .02em !important;
}
.stButton > button:hover {
    box-shadow: 0 0 18px rgba(99,102,241,0.45) !important;
    transform: translateY(-1px) !important;
}

/* ── Cards ── */
.meet-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.2rem;
}
.meet-card-header {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    margin-bottom: 0.9rem;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: .08em;
    text-transform: uppercase;
    color: var(--text-muted);
}
.meet-card-header span.dot {
    width: 8px; height: 8px; border-radius: 50%; display: inline-block;
}
.dot-indigo { background: var(--indigo); }
.dot-green  { background: var(--green); }
.dot-amber  { background: var(--amber); }
.dot-rose   { background: var(--rose); }

/* ── Transcript block ── */
.transcript-box {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem 1.2rem;
    font-family: var(--mono);
    font-size: 0.8rem;
    line-height: 1.75;
    color: #b0bec5;
    max-height: 320px;
    overflow-y: auto;
    white-space: pre-wrap;
    word-break: break-word;
}
.transcript-box::-webkit-scrollbar { width: 5px; }
.transcript-box::-webkit-scrollbar-track { background: var(--surface); }
.transcript-box::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }

/* ── Bullet lists in cards ── */
.meet-list { list-style: none; padding: 0; margin: 0; }
.meet-list li {
    display: flex; gap: 0.65rem; align-items: flex-start;
    padding: 0.55rem 0;
    border-bottom: 1px solid var(--border);
    font-size: 0.88rem; line-height: 1.5;
}
.meet-list li:last-child { border-bottom: none; }
.meet-list li .li-icon { margin-top: 2px; flex-shrink: 0; font-size: 0.95rem; }

/* ── Title display ── */
.meet-title {
    font-size: 1.6rem;
    font-weight: 700;
    letter-spacing: -.02em;
    color: var(--text);
    line-height: 1.25;
    margin-bottom: 0.35rem;
}
.meet-subtitle {
    font-size: 0.8rem;
    color: var(--text-muted);
    font-family: var(--mono);
}

/* ── Status badges ── */
.badge {
    display: inline-block;
    padding: 0.22rem 0.7rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: .05em;
}
.badge-indigo { background: rgba(99,102,241,.18); color: var(--indigo-glow); }
.badge-green  { background: rgba(52,211,153,.15);  color: var(--green); }
.badge-amber  { background: rgba(251,191,36,.15);  color: var(--amber); }
.badge-rose   { background: rgba(251,113,133,.15); color: var(--rose); }

/* ── Progress steps ── */
.step-row {
    display: flex; align-items: center; gap: 0.6rem;
    padding: 0.45rem 0;
    font-size: 0.84rem;
}
.step-icon { width: 22px; text-align: center; }

/* ── Chat ── */
.chat-bubble {
    padding: 0.8rem 1.1rem;
    border-radius: 12px;
    margin-bottom: 0.7rem;
    font-size: 0.88rem;
    line-height: 1.6;
    max-width: 85%;
}
.chat-user {
    background: linear-gradient(135deg, var(--indigo), var(--indigo-dim));
    color: #fff;
    margin-left: auto;
    border-bottom-right-radius: 3px;
}
.chat-ai {
    background: var(--surface2);
    border: 1px solid var(--border);
    color: var(--text);
    border-bottom-left-radius: 3px;
}
.chat-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: .06em;
    color: var(--text-muted);
    margin-bottom: 0.3rem;
    text-transform: uppercase;
}

/* ── Pulsing record indicator ── */
@keyframes pulse-dot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%       { opacity: .4; transform: scale(.75); }
}
.recording-dot {
    display: inline-block;
    width: 10px; height: 10px;
    background: var(--rose);
    border-radius: 50%;
    animation: pulse-dot 1.4s ease-in-out infinite;
    margin-right: 6px;
    vertical-align: middle;
}

/* ── Divider ── */
.meet-divider {
    border: none;
    border-top: 1px solid var(--border);
    margin: 1.5rem 0;
}

/* ── Selectbox / radio ── */
.stRadio > div { gap: 0.4rem !important; }
.stRadio label { color: var(--text) !important; font-size: 0.87rem !important; }

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: var(--surface2) !important;
    border: 1.5px dashed var(--border) !important;
    border-radius: 10px !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--indigo) !important;
}

/* ── Spinner text ── */
.stSpinner > div { color: var(--text-muted) !important; }

/* ── Tab styling ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--surface) !important;
    border-radius: 10px !important;
    padding: 4px !important;
    gap: 2px !important;
    border-bottom: none !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-muted) !important;
    border-radius: 7px !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    padding: 0.45rem 1.1rem !important;
}
.stTabs [aria-selected="true"] {
    background: var(--surface2) !important;
    color: var(--text) !important;
}
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.2rem !important; }

/* ── Scrollbar global ── */
* { scrollbar-width: thin; scrollbar-color: var(--border) transparent; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE DEFAULTS
# ══════════════════════════════════════════════════════════════════════════════
for key, default in {
    "result": None,
    "processing": False,
    "chat_history": [],
    "active_tab": "Summary",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def card(header_icon: str, header_text: str, dot_cls: str, content_html: str):
    st.markdown(f"""
    <div class="meet-card">
        <div class="meet-card-header">
            <span class="dot {dot_cls}"></span>{header_icon}&nbsp;&nbsp;{header_text}
        </div>
        {content_html}
    </div>""", unsafe_allow_html=True)


def bullet_list(items: list, icon: str = "›") -> str:
    if isinstance(items, str):
        # Try splitting on newlines or numbered list
        import re
        items = [i.strip() for i in re.split(r'\n|\d+[\.\)]\s', items) if i.strip()]
    rows = "".join(
        f'<li><span class="li-icon">{icon}</span><span>{item}</span></li>'
        for item in items
    )
    return f'<ul class="meet-list">{rows}</ul>'


def run_pipeline(source: str) -> dict:
    """Wrapper around the real pipeline with Streamlit progress feedback."""
    steps = [
        ("⚙️", "Processing audio source…"),
        ("🎙️", "Transcribing audio…"),
        ("✍️", "Generating title & summary…"),
        ("🔍", "Extracting action items, decisions & questions…"),
        ("🧠", "Building RAG knowledge base…"),
    ]

    progress_placeholder = st.empty()

    def render_steps(active: int):
        html = ""
        for i, (icon, label) in enumerate(steps):
            if i < active:
                prefix = "✅"
                color  = "#34d399"
            elif i == active:
                prefix = '<span class="recording-dot"></span>'
                color  = "#e6edf3"
            else:
                prefix = "○"
                color  = "#8b949e"
            html += f'<div class="step-row"><span class="step-icon">{prefix}</span><span style="color:{color}">{icon} {label}</span></div>'
        progress_placeholder.markdown(
            f'<div class="meet-card">{html}</div>', unsafe_allow_html=True
        )

    render_steps(0)
    chunks = process_input(source)

    render_steps(1)
    transcript = transcribe_all(chunks)

    render_steps(2)
    title   = generate_title(transcript)
    summary = summarize(transcript)

    render_steps(3)
    action_items = extract_action_items(transcript)
    decisions    = extract_key_decisions(transcript)
    questions    = extract_questions(transcript)

    render_steps(4)
    rag_chain = build_rag_chain(transcript)

    # All done
    for _ in range(3):
        render_steps(len(steps))
        time.sleep(0.15)

    progress_placeholder.empty()

    return {
        "title":        title,
        "transcript":   transcript,
        "summary":      summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain":    rag_chain,
    }


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="padding: 0.5rem 0 1.5rem">
        <div style="font-size:1.45rem; font-weight:700; letter-spacing:-.02em;">
            🎙️ MeetMind
        </div>
        <div style="font-size:0.75rem; color:var(--text-muted); font-family:var(--mono); margin-top:2px;">
            AI Meeting Intelligence
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<hr class="meet-divider">', unsafe_allow_html=True)

    st.markdown('<div style="font-size:.72rem;font-weight:600;letter-spacing:.08em;color:var(--text-muted);text-transform:uppercase;margin-bottom:.6rem;">Source</div>', unsafe_allow_html=True)

    input_mode = st.radio(
        "Input type",
        ["YouTube URL", "Local File"],
        label_visibility="collapsed",
    )

    source_value = None

    if input_mode == "YouTube URL":
        yt_url = st.text_input(
            "YouTube URL",
            placeholder="https://youtube.com/watch?v=…",
            label_visibility="collapsed",
        )
        source_value = yt_url.strip() if yt_url else None
    else:
        uploaded = st.file_uploader(
            "Upload audio/video",
            type=["mp4", "mp3", "wav", "m4a", "mov", "webm"],
            label_visibility="collapsed",
        )
        if uploaded:
            import tempfile, os
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded.name)[1])
            tmp.write(uploaded.read())
            tmp.close()
            source_value = tmp.name

    st.markdown("<br>", unsafe_allow_html=True)

    analyze_btn = st.button("▶  Analyze", use_container_width=True)

    st.markdown('<hr class="meet-divider">', unsafe_allow_html=True)

    if st.session_state.result:
        st.markdown("""
        <div style="font-size:.72rem;font-weight:600;letter-spacing:.08em;color:var(--text-muted);text-transform:uppercase;margin-bottom:.6rem;">Quick stats</div>
        """, unsafe_allow_html=True)

        r = st.session_state.result
        word_count   = len(r["transcript"].split())
        read_minutes = max(1, round(word_count / 200))

        stats = [
            ("📝", "Words", f"{word_count:,}"),
            ("⏱️", "Read time", f"~{read_minutes} min"),
        ]
        for icon, label, val in stats:
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;align-items:center;
                        padding:.4rem 0;border-bottom:1px solid var(--border);font-size:.83rem;">
                <span style="color:var(--text-muted)">{icon} {label}</span>
                <span style="font-weight:600;font-family:var(--mono)">{val}</span>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🗑  Clear results", use_container_width=True):
            st.session_state.result       = None
            st.session_state.chat_history = []
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN AREA — hero / empty state
# ══════════════════════════════════════════════════════════════════════════════
if not st.session_state.result and not st.session_state.processing:
    st.markdown("""
    <div style="text-align:center; padding: 4rem 1rem 3rem;">
        <div style="font-size:3.5rem; margin-bottom:1rem;">🎙️</div>
        <div style="font-size:2rem; font-weight:700; letter-spacing:-.025em; margin-bottom:.6rem;">
            Your meetings, understood.
        </div>
        <div style="font-size:0.95rem; color:var(--text-muted); max-width:480px; margin:0 auto 2rem; line-height:1.6;">
            Paste a YouTube link or upload a recording. MeetMind transcribes, summarises,
            extracts decisions and action items — then lets you ask anything about the meeting.
        </div>
        <div style="display:flex; gap:1rem; justify-content:center; flex-wrap:wrap;">
            <span class="badge badge-indigo">🎬 YouTube URLs</span>
            <span class="badge badge-green">📁 MP4 / MP3 / WAV</span>
            <span class="badge badge-amber">⚡ RAG Q&amp;A</span>
            <span class="badge badge-rose">🤖 AI Summaries</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not PIPELINE_AVAILABLE:
        st.info("ℹ️  Core pipeline modules not detected. Make sure `utils/` and `core/` packages are in your Python path when running `streamlit run app.py`.", icon="ℹ️")


# ══════════════════════════════════════════════════════════════════════════════
# TRIGGER ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
if analyze_btn:
    if not source_value:
        st.sidebar.error("Please provide a YouTube URL or upload a file first.")
    elif not PIPELINE_AVAILABLE:
        st.error("Pipeline modules not available. Check your installation.")
    else:
        st.session_state.processing   = True
        st.session_state.result       = None
        st.session_state.chat_history = []
        with st.spinner(""):
            try:
                st.session_state.result = run_pipeline(source_value)
            except Exception as e:
                st.error(f"Pipeline error: {e}")
        st.session_state.processing = False
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.result:
    r = st.session_state.result

    # Title bar
    st.markdown(f"""
    <div style="margin-bottom:1.6rem">
        <div class="meet-title">{r['title']}</div>
        <div class="meet-subtitle">analysis complete · {len(r['transcript'].split()):,} words transcribed</div>
    </div>
    """, unsafe_allow_html=True)

    # ── TABS ──────────────────────────────────────────────────────────────────
    tab_summary, tab_actions, tab_decisions, tab_questions, tab_transcript, tab_chat = st.tabs([
        "📋 Summary",
        "✅ Actions",
        "🔑 Decisions",
        "❓ Questions",
        "📄 Transcript",
        "💬 Chat",
    ])

    # ── Summary tab ──────────────────────────────────────────────────────────
    with tab_summary:
        card(
            "📋", "Meeting Summary", "dot-indigo",
            f'<div style="font-size:.9rem;line-height:1.75;color:var(--text)">{r["summary"]}</div>',
        )

    # ── Action Items tab ─────────────────────────────────────────────────────
    with tab_actions:
        import re
        raw = r["action_items"]
        items = [i.strip() for i in re.split(r'\n|\d+[\.\)]\s', raw) if i.strip()] if isinstance(raw, str) else raw

        card(
            "✅", "Action Items", "dot-green",
            bullet_list(items, icon="→"),
        )

    # ── Decisions tab ────────────────────────────────────────────────────────
    with tab_decisions:
        raw = r["key_decisions"]
        items = [i.strip() for i in re.split(r'\n|\d+[\.\)]\s', raw) if i.strip()] if isinstance(raw, str) else raw

        card(
            "🔑", "Key Decisions", "dot-amber",
            bullet_list(items, icon="◆"),
        )

    # ── Questions tab ────────────────────────────────────────────────────────
    with tab_questions:
        raw = r["open_questions"]
        items = [i.strip() for i in re.split(r'\n|\d+[\.\)]\s', raw) if i.strip()] if isinstance(raw, str) else raw

        card(
            "❓", "Open Questions", "dot-rose",
            bullet_list(items, icon="?"),
        )

    # ── Transcript tab ───────────────────────────────────────────────────────
    with tab_transcript:
        st.markdown(f"""
        <div class="meet-card">
            <div class="meet-card-header">
                <span class="dot dot-indigo"></span>📄&nbsp;&nbsp;Full Transcript
            </div>
            <div class="transcript-box">{r['transcript']}</div>
        </div>
        """, unsafe_allow_html=True)

        st.download_button(
            "⬇ Download transcript (.txt)",
            data=r["transcript"],
            file_name="transcript.txt",
            mime="text/plain",
        )

    # ── Chat tab ─────────────────────────────────────────────────────────────
    with tab_chat:
        st.markdown("""
        <div class="meet-card" style="margin-bottom:1.2rem">
            <div class="meet-card-header">
                <span class="dot dot-indigo"></span>💬&nbsp;&nbsp;Chat with your meeting
            </div>
            <div style="font-size:.83rem;color:var(--text-muted)">
                Ask anything — who said what, what was decided, what needs follow-up.
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Render history
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"""
                <div>
                    <div class="chat-label" style="text-align:right">You</div>
                    <div style="display:flex;justify-content:flex-end">
                        <div class="chat-bubble chat-user">{msg['content']}</div>
                    </div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div>
                    <div class="chat-label">MeetMind</div>
                    <div class="chat-bubble chat-ai">{msg['content']}</div>
                </div>""", unsafe_allow_html=True)

        # Input
        col_input, col_send = st.columns([5, 1])
        with col_input:
            user_q = st.text_input(
                "Ask a question",
                placeholder="What were the next steps? Who owns the design task?",
                label_visibility="collapsed",
                key="chat_input",
            )
        with col_send:
            send_btn = st.button("Send →", use_container_width=True)

        if send_btn and user_q.strip():
            q = user_q.strip()
            st.session_state.chat_history.append({"role": "user", "content": q})
            with st.spinner("Thinking…"):
                try:
                    answer = ask_question(r["rag_chain"], q)
                except Exception as e:
                    answer = f"Error: {e}"
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            st.rerun()

        if st.session_state.chat_history:
            if st.button("🗑 Clear chat", key="clear_chat"):
                st.session_state.chat_history = []
                st.rerun()