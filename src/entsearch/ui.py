"""Streamlit interface: an Apple-style, calm workspace over the search service.

Design notes:
  - One accent colour (#0071e3), a warm grey canvas (#f5f5f7), white floating cards,
    generous spacing and system typography (SF Pro on macOS, system fallback elsewhere).
  - Every model call goes through OpenRouter; without a key the app falls back to the
    offline demo pipeline so the interface is still fully explorable.
  - Answer text and document text are always HTML-escaped before they reach the page.
"""

from __future__ import annotations

import html
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from .access import ADMIN, Principal, parse_access_tokens
from .config import Settings, get_settings
from .loaders import TEXT_SUFFIXES
from .models import AnswerResult, RetrievedChunk
from .openrouter import OpenRouterError
from .service import SearchService

SUGGESTED_QUESTIONS = [
    "What is the default per-file upload size limit?",
    "How do I roll back the perf-canary deploy?",
    "What caused the misrouted shard traffic?",
    "How many vacation days do new employees get?",
]

CITE_RE = re.compile(r"\[(\d{1,2})\]")
BULLET_RE = re.compile(r"^[-*•]\s+(.*)$")
NUMBER_RE = re.compile(r"^\d+[.)]\s+(.*)$")
BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
CODE_RE = re.compile(r"`([^`]+)`")

MODE_LABELS = {"hybrid": "Hybrid", "semantic": "Semantic", "keyword": "Keyword"}

FLOW_STEPS = [
    (
        "Ask",
        "A question in plain language, optionally narrowed to a source or retrieval mode.",
    ),
    (
        "Retrieve",
        "Dense vectors and BM25 keyword search run together in one Qdrant round trip, then reciprocal-rank fusion blends the two rankings.",
    ),
    (
        "Rerank",
        "Your provider (or the built-in lexical fallback) reranks the top candidates so only the most relevant passages become context blocks.",
    ),
    (
        "Answer",
        "OpenRouter, OpenAI, Google Gemini, Anthropic Claude, or a custom OpenAI-compatible model writes a response that cites blocks as [1], [2], and so on.",
    ),
    (
        "Verify",
        "Citations are checked against the retrieved blocks. Unsupported answers get one strict retry, are flagged unverified, or are refused.",
    ),
]


# ---------------------------------------------------------------------------
# pure helpers (tested in tests/test_ui.py)
# ---------------------------------------------------------------------------
def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def short_model(name: str) -> str:
    return name.split(":", 1)[1] if ":" in name else name


def _inline(text: str) -> str:
    text = BOLD_RE.sub(r"<strong>\1</strong>", text)
    text = CODE_RE.sub(r"<code>\1</code>", text)
    return CITE_RE.sub(
        lambda m: f'<span class="cite-chip" title="Source {m.group(1)}">{m.group(1)}</span>',
        text,
    )


def format_answer_html(answer: str) -> str:
    """Escape the answer, then apply a small, safe subset of Markdown.

    Supports paragraphs, bullet and numbered lists, **bold**, `code` and citation
    markers. Everything else stays literal text.
    """
    raw = esc((answer or "").strip())
    if not raw:
        return ""
    out: list[str] = []
    paragraph: list[str] = []
    list_kind: str | None = None

    def flush_paragraph() -> None:
        nonlocal paragraph
        if paragraph:
            out.append(f"<p>{_inline(' '.join(paragraph))}</p>")
            paragraph = []

    def close_list() -> None:
        nonlocal list_kind
        if list_kind:
            out.append(f"</{list_kind}>")
            list_kind = None

    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            close_list()
            continue
        bullet = BULLET_RE.match(stripped)
        numbered = NUMBER_RE.match(stripped)
        if bullet or numbered:
            flush_paragraph()
            kind = "ul" if bullet else "ol"
            if list_kind != kind:
                close_list()
                out.append(f"<{kind}>")
                list_kind = kind
            item = bullet.group(1) if bullet else numbered.group(1)
            out.append(f"<li>{_inline(item)}</li>")
        else:
            close_list()
            paragraph.append(stripped)
    flush_paragraph()
    close_list()
    return "".join(out)


def format_tokens(usage: dict[str, float]) -> str:
    total = usage.get("total_tokens")
    if not total:
        prompt = usage.get("prompt_tokens") or 0
        completion = usage.get("completion_tokens") or 0
        total = prompt + completion
    return f"{int(total):,} tokens" if total else ""


def format_cost(usage: dict[str, float]) -> str:
    cost = usage.get("cost")
    if cost is None:
        return ""
    try:
        value = float(cost)
    except (TypeError, ValueError):
        return ""
    if value <= 0:
        return ""
    return f"${value:.5f}" if value < 0.01 else f"${value:.4f}"


def status_pill(result: AnswerResult) -> str:
    if result.refused:
        return '<span class="pill pill-muted"><i class="dot"></i>Not in documents</span>'
    if result.unverified:
        return '<span class="pill pill-amber"><i class="dot"></i>Unverified</span>'
    return '<span class="pill pill-green"><i class="dot"></i>Citations verified</span>'


def render_source_card(citation, full_text: str | None) -> str:
    marker = esc(citation.marker)
    title = esc(citation.title or "Untitled document")
    source_type = esc(citation.source_type or "document")
    doc_id = esc(citation.doc_id)
    snippet = esc(citation.snippet)
    details = ""
    if full_text:
        clipped = full_text if len(full_text) <= 12000 else full_text[:12000] + "\n\n… (truncated)"
        details = (
            '<details class="source-full"><summary>Read full document</summary>'
            f"<pre>{esc(clipped)}</pre></details>"
        )
    return (
        f'<article class="source-card" id="source-{marker}">'
        '<div class="source-head">'
        f'<span class="source-num">{marker}</span>'
        '<div class="source-titles">'
        f'<div class="source-title">{title}</div>'
        f'<div class="source-meta"><span class="tag">{source_type}</span>'
        f'<span class="mono">{doc_id}</span></div>'
        "</div></div>"
        f'<blockquote class="source-snippet">{snippet}</blockquote>'
        f"{details}</article>"
    )


def render_answer_html(result: AnswerResult, full_docs: dict[str, str]) -> str:
    body = format_answer_html(result.answer)
    chips: list[str] = []
    if not result.refused:
        chips.append(status_pill(result))
    chips.append(f'<span class="meta-chip">{esc(short_model(result.model))}</span>')
    chips.append(f'<span class="meta-chip">{esc(MODE_LABELS.get(result.mode, result.mode))}</span>')
    chips.append(f'<span class="meta-chip">{round(result.total_latency_ms)} ms</span>')
    tokens = format_tokens(result.usage)
    if tokens:
        chips.append(f'<span class="meta-chip">{esc(tokens)}</span>')
    cost = format_cost(result.usage)
    if cost:
        chips.append(f'<span class="meta-chip">{esc(cost)}</span>')
    if result.refused:
        chips.insert(
            0, '<span class="pill pill-muted"><i class="dot"></i>Not in documents</span>'
        )
    notices = ""
    if result.unverified and not result.refused:
        notices = (
            '<div class="notice notice-amber">The model did not cite a source for this '
            "answer, so treat it as unverified.</div>"
        )
    elif result.refused:
        notices = (
            '<div class="notice notice-muted">No indexed document supports this question, '
            "so the system declined to answer.</div>"
        )
    card = (
        '<section class="answer-card">'
        '<div class="answer-head"><span class="eyebrow">Answer</span></div>'
        f'<div class="answer-body{" refusal" if result.refused else ""}">{body}</div>'
        f"{notices}"
        f'<div class="meta-row">{"".join(chips)}</div>'
        "</section>"
    )
    if not result.citations:
        return card
    sources = "".join(
        render_source_card(citation, full_docs.get(citation.doc_id))
        for citation in result.citations
    )
    count = len(result.citations)
    return (
        card
        + '<div class="sources-head"><span>Sources</span>'
        + f'<span class="sources-count">{count} cited</span></div>'
        + f'<div class="sources">{sources}</div>'
    )


def render_results_html(
    chunks: list[RetrievedChunk], timings: dict[str, float], mode: str
) -> str:
    if not chunks:
        return (
            '<div class="notice notice-muted">No chunks matched this query. Try a '
            "different mode or broader wording.</div>"
        )
    total_ms = round(sum(timings.values()))
    cards: list[str] = []
    for rank, chunk in enumerate(chunks, start=1):
        score = f"{chunk.score:.3f}" if chunk.score else "—"
        preview = chunk.text.strip()
        full = ""
        if len(preview) > 360:
            full = (
                '<details class="source-full"><summary>Full chunk</summary>'
                f"<pre>{esc(chunk.text)}</pre></details>"
            )
            preview = preview[:360].rsplit(" ", 1)[0] + "…"
        cards.append(
            '<article class="result-card">'
            f'<div class="result-rank">{rank}</div>'
            '<div class="result-body">'
            f'<div class="result-title">{esc(chunk.title or "Untitled document")}</div>'
            f'<div class="result-meta"><span class="tag">{esc(chunk.source_type)}</span>'
            f'<span class="mono">{esc(chunk.doc_id)}</span>'
            f'<span class="score-badge">{esc(score)}</span></div>'
            f'<p class="result-text">{esc(preview)}</p>{full}'
            "</div></article>"
        )
    label = "result" if len(chunks) == 1 else "results"
    head = (
        '<div class="results-head">'
        f"<span>{len(chunks)} {label}</span>"
        f'<span class="mono">{esc(MODE_LABELS.get(mode, mode))} · {total_ms} ms</span>'
        "</div>"
    )
    return head + f'<div class="results">{"".join(cards)}</div>'


def answer_as_markdown(result: AnswerResult) -> str:
    lines = [f"# {result.question}", "", result.answer, "", "---", ""]
    if result.citations:
        lines.append("## Sources")
        lines.append("")
        for citation in result.citations:
            lines.append(
                f"{citation.marker}. **{citation.title}** — {citation.source_type}, "
                f"`{citation.doc_id}`"
            )
            lines.append(f"   > {citation.snippet}")
    return "\n".join(lines) + "\n"


def render_flow_html() -> str:
    """The 'How it works' pipeline card, shared by the landing page and workspace."""
    steps = "".join(
        '<div class="flow-step">'
        f'<div class="flow-step-top"><span class="flow-num">{number}</span>'
        f'<span class="flow-step-title">{esc(title)}</span></div>'
        f"<p>{esc(detail)}</p></div>"
        for number, (title, detail) in enumerate(FLOW_STEPS, start=1)
    )
    return (
        '<section class="flow-card" id="how-it-works">'
        '<div class="flow-head">'
        '<div><div class="eyebrow">How it works</div>'
        '<h2 class="flow-title">From question to cited answer.</h2></div>'
        f'<span class="flow-count">{len(FLOW_STEPS)} steps</span>'
        "</div>"
        f'<div class="flow-steps">{steps}</div>'
        '<p class="flow-foot">Every answer is checked against its sources before you see it. '
        "If the indexed documents do not support the question, Trellis refuses instead of "
        "guessing.</p>"
        "</section>"
    )


def render_landing_nav_html() -> str:
    return (
        '<header class="land-nav">'
        '<div class="land-brand"><span class="land-brand-mark">T</span>'
        '<span class="land-brand-name">Trellis</span></div>'
        '<span class="land-nav-chip">Multi-provider · Cited search</span>'
        "</header>"
    )


def render_landing_features_html() -> str:
    features = [
        (
            "Any provider",
            "Bring your own API",
            "Use OpenRouter, OpenAI, Google Gemini, Anthropic Claude, or any OpenAI-compatible "
            + "endpoint. Runs offline with no key configured.",
        ),
        (
            "Grounded by default",
            "Citations or a refusal",
            "Every claim links to the document behind it. Uncited answers are retried once, "
            + "flagged unverified, or declined.",
        ),
        (
            "Access aware",
            "Private by design",
            "Access rules filter results at retrieval time and again before the prompt. Hidden "
            + "documents never reach the model.",
        ),
    ]
    cards = "".join(
        '<article class="land-feature">'
        f'<div class="land-feature-label">{esc(label)}</div>'
        f"<h3>{esc(title)}</h3>"
        f"<p>{esc(body)}</p></article>"
        for label, title, body in features
    )
    return f'<section class="land-features">{cards}</section>'


def render_landing_hero_html(settings: Settings | None = None) -> str:
    banner = ""
    if settings is not None and not settings.has_api_key:
        banner = (
            '<div class="es-banner">Offline demo · add an API key '
            '(<span class="mono">OPENROUTER</span>, <span class="mono">OPENAI</span>, '
            '<span class="mono">GOOGLE</span>, or <span class="mono">ANTHROPIC</span>) '
            "to use live models</div>"
        )
    return (
        '<section class="es-hero landing-hero">'
        '<div class="es-eyebrow">Trellis</div>'
        '<h1 class="es-title">Answers you can trace.</h1>'
        '<p class="es-sub">Search across GitHub, Confluence, Slack, Jira and more. Trellis '
        "finds the right passages, writes an answer, and links every claim to the document "
        "behind it.</p>"
        f"{banner}</section>"
    )


@dataclass(slots=True)
class AuthResult:
    principal: Principal | None
    error: str = ""


def resolve_principal(settings: Settings, token: str) -> AuthResult:
    try:
        tokens = parse_access_tokens(settings.access_tokens)
    except Exception as exc:  # noqa: BLE001 - malformed ACCESS_TOKENS must not fail open
        return AuthResult(None, f"Access tokens are misconfigured: {exc}")
    if tokens:
        supplied = (token or "").strip()
        if not supplied:
            return AuthResult(None, "This workspace is private. Enter an access token to continue.")
        for known, principal in tokens.items():
            if secrets.compare_digest(known, supplied):
                return AuthResult(principal)
        return AuthResult(None, "That access token is not valid for this workspace.")
    if settings.allow_anonymous:
        return AuthResult(ADMIN)
    return AuthResult(
        None,
        "This workspace is locked. Configure ACCESS_TOKENS or set ALLOW_ANONYMOUS=true to open it.",
    )


# ---------------------------------------------------------------------------
# Streamlit caching
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _load_service(settings_json: str) -> SearchService:
    return SearchService(Settings.model_validate_json(settings_json))


# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
CSS = """
:root {
  --ink: #1d1d1f;
  --muted: #6e6e73;
  --faint: #86868b;
  --line: rgba(0, 0, 0, 0.08);
  --card: #ffffff;
  --canvas: #f5f5f7;
  --accent: #0071e3;
  --accent-hover: #0077ed;
  --green: #1f8a3b;
  --amber: #b25000;
  --red: #c4320a;
  --radius: 22px;
}
html, body, .stApp {
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display",
    "Helvetica Neue", Helvetica, Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}
button, input, textarea, select { font-family: inherit; }
.stApp { background: var(--canvas); color: var(--ink); }
[data-testid="stHeader"] { background: transparent !important; pointer-events: none; }
[data-testid="stToolbar"] { background: transparent !important; pointer-events: auto; }
[data-testid="stHeader"] button { pointer-events: auto; }
[data-testid="stDecoration"],
[data-testid="stStatusWidget"], #MainMenu, footer { display: none !important; }

[data-testid="stMainBlockContainer"], .block-container {
  max-width: 1020px;
  padding: 2.2rem 2rem 6rem 2rem;
}
[data-testid="stSidebar"] {
  background: rgba(255, 255, 255, 0.82);
  backdrop-filter: saturate(180%) blur(24px);
  -webkit-backdrop-filter: saturate(180%) blur(24px);
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top: 1.1rem; }
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
  padding: 0.6rem 1.1rem 2rem 1.1rem;
}

/* Hero */
.es-hero { padding: 0.6rem 0 0.4rem 0; }
.es-eyebrow {
  font-size: 0.78rem; font-weight: 600; letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--accent); margin-bottom: 0.7rem;
}
.es-title {
  font-size: clamp(2.35rem, 5vw, 3.5rem); line-height: 1.04; font-weight: 700;
  letter-spacing: -0.035em; margin: 0 0 0.9rem 0; color: var(--ink);
}
.es-sub {
  font-size: 1.16rem; line-height: 1.5; color: var(--muted); margin: 0;
  max-width: 40rem; letter-spacing: -0.01em;
}
.es-banner {
  display: inline-block; margin-top: 1.15rem; line-height: 1.45;
  padding: 0.38rem 0.85rem; border-radius: 16px; font-size: 0.8rem; color: #5b5b60;
  background: rgba(0, 0, 0, 0.045); border: 1px solid var(--line);
}
.es-banner .mono { font-size: 0.76rem; }

/* Sidebar */
.side-brand { display: flex; align-items: center; gap: 0.7rem; margin-bottom: 1.1rem; }
.side-brand-mark {
  width: 36px; height: 36px; border-radius: 11px; display: grid; place-items: center;
  background: linear-gradient(145deg, #2b8cff, #0062cc); color: #fff;
  font-weight: 700; font-size: 1rem; box-shadow: 0 4px 12px rgba(0, 113, 227, 0.28);
}
.side-brand-name { font-size: 0.98rem; font-weight: 600; letter-spacing: -0.01em; line-height: 1.2; }
.side-brand-sub { font-size: 0.76rem; color: var(--faint); margin-top: 1px; }
.side-label {
  font-size: 0.70rem; font-weight: 600; letter-spacing: 0.09em; text-transform: uppercase;
  color: var(--faint); margin: 1.25rem 0 0.35rem 0;
}
.side-stats { display: grid; gap: 0.32rem; margin-top: 0.35rem; }
.side-stat { display: flex; justify-content: space-between; gap: 0.6rem; font-size: 0.82rem; }
.side-stat .k { color: var(--muted); }
.side-stat .v {
  color: var(--ink); font-weight: 500; text-align: right; overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap; max-width: 170px;
}
[data-testid="stSidebar"] label, [data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stMultiSelect label, [data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stTextInput label {
  font-size: 0.80rem !important; font-weight: 500 !important; color: var(--muted) !important;
}
[data-testid="stSidebar"] .stButton > button, [data-testid="stSidebar"] .stDownloadButton > button {
  width: 100%; border-radius: 12px !important; font-size: 0.86rem !important;
}

/* Pills / chips */
.pill {
  display: inline-flex; align-items: center; gap: 0.38rem; font-size: 0.76rem;
  font-weight: 500; padding: 0.28rem 0.7rem; border-radius: 999px; white-space: nowrap;
}
.pill .dot { width: 6px; height: 6px; border-radius: 50%; display: inline-block; background: currentColor; }
.pill-green { background: rgba(31, 138, 59, 0.1); color: var(--green); }
.pill-amber { background: rgba(178, 80, 0, 0.1); color: var(--amber); }
.pill-muted { background: rgba(0, 0, 0, 0.055); color: var(--muted); }

/* Forms: search bars */
.st-key-ask_box, .st-key-search_box {
  background: var(--card); border: 1px solid var(--line); border-radius: 20px;
  padding: 0.5rem 0.55rem 0.5rem 0.8rem;
  box-shadow: 0 12px 34px rgba(0, 0, 0, 0.06), 0 1px 2px rgba(0, 0, 0, 0.04);
}
.st-key-ask_box { margin-top: 1.8rem; }
.st-key-search_box { margin-top: 1.1rem; }
.st-key-ask_box > div, .st-key-search_box > div { gap: 0 !important; }

/* Streamlit form and text-input internals */
[data-testid="stForm"] {
  border: none !important; padding: 0 !important; background: transparent !important;
  box-shadow: none !important; border-radius: 0 !important;
}
[data-testid="stForm"] [data-testid="stHorizontalBlock"] { align-items: center; gap: 0.55rem !important; }
[data-testid="stForm"] [data-testid="stColumn"] { padding: 0 !important; }
[data-testid="stTextInput"] .react-aria-TextField { width: 100%; }
[data-testid="stTextInputRootElement"] {
  background: var(--card); border: 1px solid rgba(0, 0, 0, 0.1); border-radius: 12px;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
  transition: border-color 0.18s ease, box-shadow 0.18s ease;
}
[data-testid="stTextInputRootElement"]:focus-within {
  border-color: var(--accent); box-shadow: 0 0 0 4px rgba(0, 113, 227, 0.14);
}
[data-testid="stTextInputField"] {
  font-size: 0.95rem !important; color: var(--ink) !important; padding: 0.62rem 0.8rem !important;
  background: transparent !important;
}
[data-testid="stTextInputField"]::placeholder { color: #9a9aa0 !important; }
.st-key-ask_box [data-testid="stTextInputRootElement"],
.st-key-search_box [data-testid="stTextInputRootElement"] {
  border: none !important; box-shadow: none !important; background: transparent !important;
}
.st-key-ask_box [data-testid="stTextInputField"] {
  font-size: 1.08rem !important; padding: 0.72rem 0.35rem !important;
}
.st-key-search_box [data-testid="stTextInputField"] { padding: 0.55rem 0.35rem !important; }

/* Sidebar widget labels and controls */
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
  font-size: 0.80rem !important; font-weight: 500 !important; color: var(--muted) !important;
}
[data-testid="stButtonGroup"] [role="radiogroup"] {
  display: flex; gap: 3px; background: rgba(118, 118, 128, 0.12);
  padding: 3px; border-radius: 10px; width: 100%;
}
[data-testid="stButtonGroup"] button[role="radio"] {
  flex: 1 1 auto; min-width: 0; height: 32px; padding: 0 0.25rem !important;
  border-radius: 8px !important; border: none !important; background: transparent !important;
  color: var(--ink) !important; font-weight: 500 !important; box-shadow: none !important;
  justify-content: center !important; margin: 0 !important;
}
[data-testid="stButtonGroup"] button[role="radio"] p {
  font-size: 0.78rem !important; font-weight: 500 !important; white-space: nowrap !important;
  overflow: visible !important; text-overflow: clip !important;
}
[data-testid="stButtonGroup"] button[role="radio"] > div,
[data-testid="stButtonGroup"] button[role="radio"] [data-testid="stMarkdownContainer"] {
  justify-content: center; width: 100%; overflow: visible !important;
}
[data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"] {
  background: #fff !important; box-shadow: 0 1px 4px rgba(0, 0, 0, 0.14) !important;
}
[data-testid="stMultiSelect"] [role="group"] {
  border-radius: 12px !important; border: 1px solid rgba(0, 0, 0, 0.1) !important;
  background: var(--card) !important; min-height: 2.5rem; box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
}
[data-testid="stMultiSelect"] input { font-size: 0.86rem !important; }

/* Buttons */
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
  border-radius: 999px !important; font-weight: 500 !important; letter-spacing: -0.005em;
  padding: 0.56rem 1.25rem !important; min-height: 2.55rem;
  transition: background 0.18s ease, box-shadow 0.18s ease, transform 0.12s ease, border-color 0.18s ease;
  border: 1px solid transparent !important;
}
.stButton > button:active, .stFormSubmitButton > button:active { transform: scale(0.985); }
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
  background: var(--accent) !important; color: #fff !important;
  box-shadow: 0 2px 8px rgba(0, 113, 227, 0.3) !important;
}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background: var(--accent-hover) !important;
}
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondaryFormSubmit"] {
  background: rgba(0, 0, 0, 0.045) !important; color: var(--ink) !important;
  border-color: rgba(0, 0, 0, 0.05) !important;
}
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stBaseButton-secondaryFormSubmit"]:hover {
  background: rgba(0, 0, 0, 0.075) !important; border-color: rgba(0, 0, 0, 0.08) !important;
}
[class*="st-key-sugg_"] button {
  width: 100%; justify-content: flex-start !important; text-align: left;
  background: rgba(255, 255, 255, 0.72) !important; color: var(--ink) !important;
  border: 1px solid var(--line) !important; border-radius: 999px !important;
  font-size: 0.88rem !important; font-weight: 450 !important; padding: 0.5rem 1rem !important;
  min-height: 2.45rem; box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03) !important;
}
[class*="st-key-sugg_"] button:hover {
  background: #fff !important; border-color: rgba(0, 113, 227, 0.45) !important;
  box-shadow: 0 2px 10px rgba(0, 113, 227, 0.1) !important;
}
.suggest-label {
  font-size: 0.76rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
  color: var(--faint); margin: 1.6rem 0 0.55rem 0;
}

/* Tabs -> segmented control */
.stTabs [role="tablist"] {
  display: inline-flex; align-items: center; gap: 4px;
  background: rgba(118, 118, 128, 0.12); padding: 4px; border-radius: 12px;
  width: fit-content; border: none !important;
}
.stTabs [data-orientation="horizontal"]:not([role="tablist"]) {
  border: none !important; gap: 0 !important;
}
.stTabs [data-testid="stTab"] {
  height: 36px; padding: 0 18px; border-radius: 9px; background: transparent;
  color: var(--ink); display: flex; align-items: center; justify-content: center;
  border: none !important; box-shadow: none; margin: 0;
}
.stTabs [data-testid="stTab"] p { font-size: 0.9rem; font-weight: 500; margin: 0; }
.stTabs [data-testid="stTab"][aria-selected="true"] {
  background: #fff !important; color: var(--ink) !important;
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.12) !important;
}
.stTabs .react-aria-SelectionIndicator { display: none !important; }
.stTabs [data-testid="stTabPanel"] { padding-top: 1.3rem; }

/* Answer card */
.answer-card {
  background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
  padding: 1.8rem 2rem 1.5rem 2rem; margin-top: 1.9rem;
  box-shadow: 0 18px 50px rgba(0, 0, 0, 0.07), 0 1px 3px rgba(0, 0, 0, 0.04);
}
.answer-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.75rem; }
.eyebrow {
  font-size: 0.72rem; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase;
  color: var(--faint);
}
.answer-body { font-size: 1.12rem; line-height: 1.62; color: var(--ink); letter-spacing: -0.008em; }
.answer-body p { margin: 0 0 0.8rem 0; }
.answer-body p:last-child { margin-bottom: 0; }
.answer-body ul, .answer-body ol { margin: 0.2rem 0 0.85rem 0; padding-left: 1.3rem; }
.answer-body li { margin-bottom: 0.3rem; }
.answer-body.refusal { color: var(--muted); }
.answer-body code, .source-full pre, .mono {
  font-family: ui-monospace, "SF Mono", SFMono-Regular, Menlo, monospace;
}
.answer-body code {
  font-size: 0.88em; background: rgba(0, 0, 0, 0.05); padding: 0.12em 0.4em; border-radius: 6px;
}
.cite-chip {
  display: inline-flex; align-items: center; justify-content: center; vertical-align: 0.12em;
  min-width: 1.35em; height: 1.35em; padding: 0 0.32em; margin: 0 0.12em; border-radius: 7px;
  background: rgba(0, 113, 227, 0.1); color: var(--accent); font-size: 0.72em;
  font-weight: 600; line-height: 1;
}
.meta-row { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 1.25rem; align-items: center; }
.meta-chip {
  font-size: 0.76rem; color: var(--muted); background: rgba(0, 0, 0, 0.045);
  padding: 0.28rem 0.65rem; border-radius: 999px; white-space: nowrap;
}
.notice {
  margin-top: 1rem; padding: 0.75rem 1rem; border-radius: 14px; font-size: 0.88rem;
  line-height: 1.45;
}
.notice-amber { background: rgba(178, 80, 0, 0.08); color: var(--amber); }
.notice-muted { background: rgba(0, 0, 0, 0.04); color: var(--muted); }
.notice-red { background: rgba(196, 50, 10, 0.08); color: var(--red); }
.notice-green { background: rgba(31, 138, 59, 0.09); color: var(--green); }

/* Sources */
.sources-head {
  display: flex; justify-content: space-between; align-items: baseline;
  margin: 2.3rem 0 0.9rem 0; font-size: 1.05rem; font-weight: 600; letter-spacing: -0.015em;
}
.sources-count { font-size: 0.8rem; font-weight: 450; color: var(--faint); }
.sources, .results { display: grid; gap: 0.8rem; }
.source-card, .result-card {
  background: var(--card); border: 1px solid var(--line); border-radius: 18px;
  padding: 1.15rem 1.3rem; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
}
.source-head { display: flex; gap: 0.8rem; align-items: flex-start; }
.source-num {
  flex: none; width: 26px; height: 26px; border-radius: 8px; display: grid; place-items: center;
  background: rgba(0, 113, 227, 0.1); color: var(--accent); font-size: 0.8rem; font-weight: 600;
}
.source-titles { min-width: 0; }
.source-title, .result-title {
  font-weight: 600; font-size: 0.98rem; letter-spacing: -0.01em; line-height: 1.35;
}
.source-meta, .result-meta {
  display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; margin-top: 0.3rem;
  font-size: 0.76rem; color: var(--faint);
}
.tag {
  display: inline-block; font-size: 0.7rem; font-weight: 550; text-transform: uppercase;
  letter-spacing: 0.05em; padding: 0.16rem 0.5rem; border-radius: 999px;
  background: rgba(0, 0, 0, 0.055); color: #515154;
}
.mono { font-size: 0.74rem; color: var(--faint); word-break: break-all; }
.score-badge {
  font-size: 0.72rem; color: var(--accent); background: rgba(0, 113, 227, 0.09);
  padding: 0.14rem 0.5rem; border-radius: 999px; font-variant-numeric: tabular-nums;
}
.source-snippet {
  margin: 0.85rem 0 0 0; padding-left: 0.85rem; border-left: 2px solid rgba(0, 0, 0, 0.1);
  color: #424245; font-size: 0.92rem; line-height: 1.55;
}
.source-full { margin-top: 0.7rem; }
.source-full summary {
  cursor: pointer; font-size: 0.8rem; font-weight: 500; color: var(--accent);
  list-style: none; display: inline-flex; align-items: center; gap: 0.3rem;
}
.source-full summary::-webkit-details-marker { display: none; }
.source-full summary::before { content: "＋"; font-size: 0.76rem; }
.source-full[open] summary::before { content: "−"; }
.source-full pre {
  white-space: pre-wrap; margin: 0.7rem 0 0 0; padding: 0.9rem 1rem;
  background: #f9f9fb; border: 1px solid var(--line); border-radius: 12px;
  font-size: 0.78rem; line-height: 1.55; color: #3a3a3c; max-height: 340px; overflow: auto;
}

/* Search results */
.results-head {
  display: flex; justify-content: space-between; align-items: baseline;
  margin: 1.8rem 0 0.8rem 0; font-size: 0.92rem; font-weight: 600;
}
.result-card { display: flex; gap: 0.85rem; }
.result-rank {
  flex: none; width: 24px; font-size: 0.8rem; color: var(--faint); padding-top: 0.15rem;
  font-variant-numeric: tabular-nums;
}
.result-body { min-width: 0; flex: 1; }
.result-text { margin: 0.55rem 0 0 0; font-size: 0.9rem; line-height: 1.55; color: #424245; }

/* Empty and library */
.st-key-empty_ask, .st-key-empty_search, .st-key-auth_card, .st-key-lib_stats,
.st-key-lib_upload, .st-key-lib_sample {
  background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
  padding: 1.6rem 1.8rem; box-shadow: 0 12px 34px rgba(0, 0, 0, 0.05);
}
.st-key-empty_ask, .st-key-empty_search, .st-key-auth_card { margin-top: 2rem; }
.st-key-lib_upload, .st-key-lib_sample { margin-top: 1rem; }
.empty-title { font-size: 1.25rem; font-weight: 600; letter-spacing: -0.02em; margin: 0 0 0.4rem 0; }
.empty-text { font-size: 0.95rem; color: var(--muted); line-height: 1.55; margin: 0 0 1rem 0; }
.lib-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1.2rem 1.4rem; }
.lib-num { font-size: 1.45rem; font-weight: 600; letter-spacing: -0.025em; }
.lib-label {
  font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
  color: var(--faint); margin-bottom: 0.25rem;
}
.lib-val { font-size: 0.86rem; color: var(--ink); margin-top: 0.2rem; word-break: break-word; }
.section-title { font-size: 1.1rem; font-weight: 600; letter-spacing: -0.015em; margin: 2rem 0 0.4rem 0; }
.section-sub { font-size: 0.9rem; color: var(--muted); margin: 0 0 0.8rem 0; }

/* Inputs outside the search bars */
[data-testid="stFileUploaderDropzone"] {
  border-radius: 12px !important; border: 1px solid rgba(0, 0, 0, 0.1) !important;
  background: var(--card) !important;
}
[data-testid="stFileUploaderDropzone"] { padding: 1rem !important; }
[data-testid="stFileUploaderDropzone"] button { border-radius: 999px !important; }
[data-testid="stAlert"] { border-radius: 14px; }
.stSpinner > div { border-top-color: var(--accent) !important; }

/* Landing page */
.land-nav {
  display: flex; align-items: center; justify-content: space-between; gap: 1rem;
  margin-bottom: 3.4rem; padding-top: 0.2rem;
}
.land-brand { display: flex; align-items: center; gap: 0.6rem; }
.land-brand-mark {
  width: 36px; height: 36px; border-radius: 11px; display: grid; place-items: center;
  background: linear-gradient(145deg, #2b8cff, #0062cc); color: #fff;
  font-weight: 700; font-size: 1rem; box-shadow: 0 4px 12px rgba(0, 113, 227, 0.28);
}
.land-brand-name { font-size: 1.05rem; font-weight: 600; letter-spacing: -0.015em; }
.land-nav-chip {
  font-size: 0.78rem; color: var(--muted); background: rgba(0, 0, 0, 0.045);
  border: 1px solid var(--line); border-radius: 999px; padding: 0.28rem 0.7rem;
  white-space: nowrap;
}
.landing-hero { padding-bottom: 1.6rem; }
.landing-hero .es-title { font-size: clamp(1.65rem, 5.4vw, 4.2rem); max-width: none; margin-bottom: 1.1rem; white-space: nowrap; }
.es-title a, .es-title [data-testid="stHeaderActionElements"],
[data-testid="stMarkdownContainer"] h1 a { display: none !important; }
.landing-hero .es-sub { font-size: 1.2rem; max-width: 42rem; }
.land-features {
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1rem;
  margin-top: 2.6rem;
}
.land-feature {
  background: var(--card); border: 1px solid var(--line); border-radius: 20px;
  padding: 1.5rem 1.5rem 1.4rem; box-shadow: 0 10px 28px rgba(0, 0, 0, 0.04);
}
.land-feature-label {
  font-size: 0.68rem; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase;
  color: var(--accent); margin-bottom: 0.65rem;
}
.land-feature h3 {
  font-size: 1.08rem; font-weight: 600; letter-spacing: -0.015em; margin: 0 0 0.5rem 0;
  color: var(--ink);
}
.land-feature p { font-size: 0.9rem; line-height: 1.55; color: var(--muted); margin: 0; }
.landing-foot { font-size: 0.8rem; color: var(--faint); margin: 2.2rem 0 0 0; }

/* How it works flow */
[class*="st-key-workspace_how"] { margin-top: 1rem; }
.flow-card {
  background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
  padding: 1.7rem 1.8rem 1.4rem; margin-top: 1.6rem;
  box-shadow: 0 14px 40px rgba(0, 0, 0, 0.055), 0 1px 3px rgba(0, 0, 0, 0.04);
}
.flow-head {
  display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem;
  margin-bottom: 1.2rem;
}
.flow-title {
  font-size: 1.35rem; font-weight: 600; letter-spacing: -0.025em; margin: 0.35rem 0 0 0;
  color: var(--ink);
}
.flow-count {
  flex: none; font-size: 0.74rem; color: var(--muted); background: rgba(0, 0, 0, 0.045);
  border-radius: 999px; padding: 0.25rem 0.65rem;
}
.flow-steps { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 0.85rem; }
.flow-step {
  position: relative; background: #f9f9fb; border: 1px solid var(--line);
  border-radius: 14px; padding: 0.85rem 0.85rem 0.8rem;
}
.flow-step:not(:last-child)::after {
  content: "→"; position: absolute; right: -0.68rem; top: 1.05rem;
  font-size: 0.82rem; color: var(--faint);
}
.flow-step-top { display: flex; align-items: center; gap: 0.45rem; margin-bottom: 0.45rem; }
.flow-num {
  width: 22px; height: 22px; border-radius: 7px; display: grid; place-items: center;
  background: rgba(0, 113, 227, 0.1); color: var(--accent); font-size: 0.74rem;
  font-weight: 600; flex: none;
}
.flow-step-title { font-size: 0.9rem; font-weight: 600; letter-spacing: -0.01em; color: var(--ink); }
.flow-step p { font-size: 0.77rem; line-height: 1.5; color: var(--muted); margin: 0; }
.flow-foot {
  font-size: 0.83rem; line-height: 1.55; color: var(--muted); margin: 1rem 0 0 0;
  padding-top: 0.95rem; border-top: 1px solid var(--line);
}

@media (max-width: 980px) {
  .flow-steps { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .flow-step:not(:last-child)::after { display: none; }
  .land-features { grid-template-columns: 1fr; }
}
@media (max-width: 760px) {
  [data-testid="stMainBlockContainer"], .block-container {
    padding: 3.8rem 1.1rem 4rem 1.1rem;
  }
  .es-title { font-size: 2.15rem; }
  .es-sub { font-size: 1.02rem; }
  .answer-card { padding: 1.3rem 1.2rem 1.1rem 1.2rem; }
  .lib-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .landing-hero .es-title { font-size: clamp(1.55rem, 6.8vw, 2.7rem); }
  .landing-hero .es-sub { font-size: 1.05rem; }
  .land-nav { margin-bottom: 2.2rem; }
  .land-nav-chip { display: none; }
  .flow-card { padding: 1.3rem 1.15rem 1.1rem; }
  .flow-steps { grid-template-columns: 1fr; }
}
"""


# ---------------------------------------------------------------------------
# rendering sections
# ---------------------------------------------------------------------------
def _inject_css() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def _hero(settings: Settings) -> None:
    banner = ""
    if not settings.has_api_key:
        banner = (
            '<div class="es-banner">Offline demo · add an API key '
            '(<span class="mono">OPENROUTER</span>, <span class="mono">OPENAI</span>, '
            '<span class="mono">GOOGLE</span>, or <span class="mono">ANTHROPIC</span>) '
            "to use live models</div>"
        )
    st.markdown(
        '<section class="es-hero">'
        '<div class="es-eyebrow">Trellis</div>'
        '<h1 class="es-title">Answers you can trace.</h1>'
        '<p class="es-sub">Ask across GitHub, Confluence, Slack and more. '
        "Every claim links to the document behind it.</p>"
        f"{banner}</section>",
        unsafe_allow_html=True,
    )


def _sidebar_brand() -> None:
    st.markdown(
        '<div class="side-brand">'
        '<div class="side-brand-mark">T</div>'
        '<div><div class="side-brand-name">Trellis</div>'
        '<div class="side-brand-sub">Enterprise search workspace</div></div></div>',
        unsafe_allow_html=True,
    )


def _sidebar_status(settings: Settings, service: SearchService, count: int) -> None:
    active = settings.active_llm_provider
    provider_labels = {
        "openrouter": "OpenRouter connected",
        "openai": "OpenAI connected",
        "google": "Google connected",
        "anthropic": "Anthropic connected",
        "custom": "Custom API connected",
        "offline": "Offline demo",
    }
    provider = provider_labels.get(active, f"{active} connected")
    css = "pill-green" if active != "offline" else "pill-muted"
    rows = [
        ("Chunks", f"{count:,}"),
        ("Embedder", short_model(service.embedder.name)),
        ("Reranker", short_model(service.reranker.name)),
        ("Answers", short_model(service.generator.name)),
        ("Collection", settings.qdrant_collection),
    ]
    stats = "".join(
        f'<div class="side-stat"><span class="k">{esc(k)}</span>'
        f'<span class="v" title="{esc(v)}">{esc(v)}</span></div>'
        for k, v in rows
    )
    st.markdown(
        f'<div class="side-label">Workspace</div>'
        f'<span class="pill {css}"><i class="dot"></i>{esc(provider)}</span>'
        f'<div class="side-stats">{stats}</div>',
        unsafe_allow_html=True,
    )


def _sidebar_controls(
    settings: Settings, service: SearchService
) -> tuple[dict, str]:
    with st.sidebar:
        _sidebar_brand()
        count = service.store.count()
        _sidebar_status(settings, service, count)
        st.markdown('<div class="side-label">Search</div>', unsafe_allow_html=True)
        default_mode = settings.retrieval_mode.lower()
        if default_mode not in MODE_LABELS:
            default_mode = "hybrid"
        selected_label = st.segmented_control(
            "Retrieval mode",
            options=list(MODE_LABELS.values()),
            default=MODE_LABELS[default_mode],
            key="mode_control",
            label_visibility="collapsed",
        )
        mode = next(
            (key for key, label in MODE_LABELS.items() if label == selected_label),
            default_mode,
        )
        rerank = st.toggle("Rerank candidates", value=True, key="rerank_toggle")
        top_k = st.slider(
            "Results",
            min_value=3,
            max_value=12,
            value=min(max(int(settings.top_k), 3), 12),
            step=1,
            key="topk_slider",
        )
        source_options = service.store.source_types()
        selected_sources = st.multiselect(
            "Sources",
            options=source_options,
            default=[],
            placeholder="All sources",
            key="sources_filter",
            disabled=not source_options,
        )
        token = ""
        if settings.access_tokens or not settings.allow_anonymous:
            st.markdown('<div class="side-label">Access</div>', unsafe_allow_html=True)
            token = st.text_input(
                "Access token",
                type="password",
                key="token_input",
                placeholder="Paste a token",
                autocomplete="off",
            )
    opts = {
        "mode": mode,
        "rerank": rerank,
        "top_k": top_k,
        "sources": list(selected_sources),
    }
    return opts, token


def _auth_gate(error: str) -> None:
    with st.container(key="auth_card"):
        st.markdown(
            '<div class="empty-title">This workspace is private</div>'
            f'<p class="empty-text">{esc(error)}</p>',
            unsafe_allow_html=True,
        )


def _flash() -> None:
    message, kind = st.session_state.pop("flash", (None, "green"))
    if message:
        st.markdown(f'<div class="notice notice-{kind}">{esc(message)}</div>', unsafe_allow_html=True)


def _load_full_docs(
    service: SearchService, result: AnswerResult, principal: Principal
) -> dict[str, str]:
    docs: dict[str, str] = {}
    for citation in result.citations:
        if citation.doc_id in docs:
            continue
        chunks = service.store.get_document(citation.doc_id)
        if chunks and principal.can_read(chunks[0].acl):
            docs[citation.doc_id] = "\n\n".join(chunk.text for chunk in chunks)
    return docs


def _seed_sample(service: SearchService, settings: Settings) -> None:
    path = Path(settings.sample_corpus_path)
    if not path.exists():
        st.session_state.flash = (f"Sample corpus not found at {path}.", "red")
        st.rerun()
    try:
        with st.spinner("Preparing the sample workspace…"):
            summary = service.ingest([path], recreate=True)
    except Exception as exc:  # noqa: BLE001 - surface ingestion errors in the page
        st.session_state.flash = (f"Could not load the sample workspace: {exc}", "red")
        st.rerun()
    st.session_state.flash = (
        f"Sample workspace ready · {summary['documents']} documents, "
        + f"{summary['chunks']} chunks in {summary['seconds']}s.",
        "green",
    )
    st.session_state.pop("answer_state", None)
    st.session_state.pop("search_state", None)
    st.rerun()


def _empty_state(key: str, settings: Settings, service: SearchService) -> None:
    with st.container(key=key):
        st.markdown(
            '<div class="empty-title">Your workspace is empty</div>'
            '<p class="empty-text">Load the sample workspace &mdash; GitHub, Confluence, '
            "Slack, Jira and Gmail documents &mdash; or add your own files in the Library "
            "tab.</p>",
            unsafe_allow_html=True,
        )
        if st.button("Load sample workspace", type="primary", key=f"{key}_seed"):
            _seed_sample(service, settings)


# ---------------------------------------------------------------------------
# tabs
# ---------------------------------------------------------------------------
def _ask_tab(
    service: SearchService,
    settings: Settings,
    principal: Principal,
    opts: dict,
) -> None:
    state = st.session_state.get("answer_state")
    has_index = service.store.count() > 0
    pending: str | None = None

    if not state and has_index:
        st.markdown('<div class="suggest-label">Try asking</div>', unsafe_allow_html=True)
        cols = st.columns(2, gap="small")
        for i, question in enumerate(SUGGESTED_QUESTIONS):
            if cols[i % 2].button(question, key=f"sugg_{i}", use_container_width=True):
                st.session_state.question_input = question
                pending = question

    with (
        st.container(key="ask_box"),
        st.form(key="ask_form", border=False, clear_on_submit=False),
    ):
        input_col, button_col = st.columns([7, 1.15], vertical_alignment="center")
        with input_col:
            st.text_input(
                "Question",
                key="question_input",
                placeholder="Ask anything about your documents…",
                label_visibility="collapsed",
            )
        with button_col:
            submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)
    if submitted:
        question = (st.session_state.get("question_input") or "").strip()
        if question:
            pending = question
        else:
            st.markdown(
                '<p class="empty-text" style="margin-top:.6rem">Type a question first.</p>',
                unsafe_allow_html=True,
            )

    if not has_index:
        _empty_state("empty_ask", settings, service)
        return

    if pending:
        try:
            with st.spinner("Searching your workspace…"):
                result = service.answer(
                    pending,
                    mode=opts["mode"],
                    top_k=opts["top_k"],
                    source_types=opts["sources"] or None,
                    rerank=opts["rerank"],
                    principal=principal,
                )
        except OpenRouterError as exc:
            st.markdown(
                f'<div class="notice notice-red"><strong>Could not get an answer.</strong> '
                f"{esc(exc)}</div>",
                unsafe_allow_html=True,
            )
            return
        state = {"result": result, "docs": _load_full_docs(service, result, principal)}
        st.session_state.answer_state = state

    if not state:
        return
    result: AnswerResult = state["result"]
    st.html(render_answer_html(result, state.get("docs", {})))
    st.download_button(
        "Download answer",
        data=answer_as_markdown(result),
        file_name="answer.md",
        mime="text/markdown",
        key="download_answer",
    )


def _search_tab(
    service: SearchService,
    settings: Settings,
    principal: Principal,
    opts: dict,
) -> None:
    if service.store.count() == 0:
        _empty_state("empty_search", settings, service)
        return
    with (
        st.container(key="search_box"),
        st.form(key="search_form", border=False, clear_on_submit=False),
    ):
        input_col, button_col = st.columns([7, 1.15], vertical_alignment="center")
        with input_col:
            st.text_input(
                "Search query",
                key="search_input",
                placeholder="Search documents…",
                label_visibility="collapsed",
            )
        with button_col:
            submitted = st.form_submit_button("Search", use_container_width=True)
    pending = (st.session_state.get("search_input") or "").strip() if submitted else ""
    if pending:
        try:
            with st.spinner("Searching…"):
                chunks, timings = service.search(
                    pending,
                    mode=opts["mode"],
                    top_k=opts["top_k"],
                    source_types=opts["sources"] or None,
                    rerank=opts["rerank"],
                    principal=principal,
                )
        except OpenRouterError as exc:
            st.markdown(
                f'<div class="notice notice-red"><strong>Search failed.</strong> {esc(exc)}</div>',
                unsafe_allow_html=True,
            )
            return
        st.session_state.search_state = {
            "chunks": chunks,
            "timings": timings,
            "mode": opts["mode"],
        }
    state = st.session_state.get("search_state")
    if state:
        st.html(render_results_html(state["chunks"], state["timings"], state["mode"]))
    else:
        st.markdown(
            '<p class="empty-text" style="margin-top:1.2rem">Search the raw index by '
            "keyword, meaning or both. Results show the exact chunks the answer engine "
            "reads.</p>",
            unsafe_allow_html=True,
        )


def _library_tab(service: SearchService, settings: Settings) -> None:
    health = service.health()
    model = health.get("models", {})
    with st.container(key="lib_stats"):
        st.markdown(
            '<div class="lib-grid">'
            f'<div><div class="lib-label">Indexed chunks</div>'
            f'<div class="lib-num">{health["chunks_indexed"]:,}</div></div>'
            f'<div><div class="lib-label">Embedder</div>'
            f'<div class="lib-val">{esc(service.embedder.name)}</div></div>'
            f'<div><div class="lib-label">Reranker</div>'
            f'<div class="lib-val">{esc(service.reranker.name)}</div></div>'
            f'<div><div class="lib-label">Answer model</div>'
            f'<div class="lib-val">{esc(service.generator.name)}</div></div>'
            f'<div><div class="lib-label">Retrieval</div>'
            f'<div class="lib-val">{esc(health.get("retrieval_mode", "hybrid"))}</div></div>'
            f'<div><div class="lib-label">Chunking</div>'
            f'<div class="lib-val">{esc(settings.chunk_strategy)} · {settings.chunk_size} '
            f"chars · {settings.chunk_overlap} overlap</div></div>"
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="section-title">Add documents</div>'
        '<p class="section-sub">Upload Markdown, plain text or JSONL files. Each upload is '
        "chunked, embedded through OpenRouter and indexed for retrieval.</p>",
        unsafe_allow_html=True,
    )
    with st.container(key="lib_upload"):
        uploads = st.file_uploader(
            "Add documents",
            type=["txt", "md", "markdown", "jsonl"],
            accept_multiple_files=True,
            key="uploader",
            label_visibility="collapsed",
        )
        if st.button(
            f"Index {len(uploads)} file{'s' if len(uploads) != 1 else ''}"
            if uploads
            else "Index uploaded documents",
            type="primary",
            key="index_uploads",
            disabled=not uploads,
        ):
            upload_dir = Path(settings.upload_dir)
            upload_dir.mkdir(parents=True, exist_ok=True)
            paths: list[Path] = []
            try:
                for uploaded in uploads or []:
                    suffix = Path(uploaded.name).suffix.lower()
                    if suffix not in TEXT_SUFFIXES and suffix != ".jsonl":
                        continue
                    destination = upload_dir / Path(uploaded.name).name
                    destination.write_bytes(uploaded.getvalue())
                    paths.append(destination)
                if not paths:
                    raise ValueError("no supported files were uploaded")
                with st.spinner("Chunking and embedding documents…"):
                    summary = service.ingest(paths)
            except Exception as exc:  # noqa: BLE001 - show any ingest error in the card
                st.markdown(
                    f'<div class="notice notice-red">Could not index the upload: '
                    f"{esc(exc)}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.session_state.flash = (
                    f"Indexed {summary['documents']} documents into {summary['chunks']} "
                    + f"chunks in {summary['seconds']}s.",
                    "green",
                )
                st.rerun()

    st.markdown(
        '<div class="section-title">Sample workspace</div>'
        '<p class="section-sub">Reset the index to the bundled sample corpus: 12 documents '
        "across GitHub, Confluence, Slack, Jira, Linear and Gmail.</p>",
        unsafe_allow_html=True,
    )
    with st.container(key="lib_sample"):
        if st.button("Reload sample workspace", key="reload_sample"):
            _seed_sample(service, settings)
    st.markdown(
        '<p class="empty-text" style="margin-top:1.4rem">Connected to '
        f"<span class=\"mono\">{esc(model.get('embedding', ''))}</span> · "
        f"<span class=\"mono\">{esc(model.get('rerank', ''))}</span> · "
        f"<span class=\"mono\">{esc(model.get('answer', ''))}</span></p>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def _resolve_view() -> str:
    """Pick the landing page or workspace once per session, honoring ?view=."""
    current = st.session_state.get("view")
    if current in {"landing", "workspace"}:
        return current
    try:
        requested = str(st.query_params.get("view") or "").strip().lower()
    except Exception:  # noqa: BLE001 - query params are optional in tests/embedders
        requested = ""
    view = requested if requested in {"landing", "workspace"} else "landing"
    st.session_state.view = view
    return view


def _enter_workspace() -> None:
    st.session_state.view = "workspace"
    st.session_state.show_flow = False
    st.rerun()


def _flow_toggle(key: str, *, full_width: bool = False) -> None:
    open_flow = bool(st.session_state.get("show_flow", False))
    label = "Hide how it works" if open_flow else "How it works"
    if st.button(label, key=key, use_container_width=full_width):
        st.session_state.show_flow = not open_flow
        st.rerun()


def _landing() -> None:
    """Public landing page: name, value proposition and the flow button."""
    try:
        settings: Settings | None = get_settings()
    except Exception:  # noqa: BLE001 - landing page should still render if env is malformed
        settings = None
    st.html(render_landing_nav_html())
    st.markdown(render_landing_hero_html(settings), unsafe_allow_html=True)
    open_col, how_col, _spacer = st.columns([1.05, 1.25, 2.7], gap="small")
    with open_col:
        if st.button(
            "Open workspace", type="primary", key="landing_open", use_container_width=True
        ):
            _enter_workspace()
    with how_col:
        _flow_toggle("landing_how", full_width=True)
    if st.session_state.get("show_flow"):
        st.html(render_flow_html())
    st.html(render_landing_features_html())
    st.markdown(
        '<p class="landing-foot">Trellis · Enterprise search with citations — '
        "OpenRouter, OpenAI, Google Gemini, Anthropic Claude, or any OpenAI-compatible API.</p>",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Trellis — Enterprise Search",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="auto",
    )
    _inject_css()
    if _resolve_view() != "workspace":
        _landing()
        return
    settings = get_settings()
    try:
        service = _load_service(settings.model_dump_json())
    except Exception as exc:  # noqa: BLE001 - bad config or unavailable local store
        _hero(settings)
        st.markdown(
            f'<div class="notice notice-red"><strong>Could not start the workspace.</strong> '
            f"{esc(exc)}</div>",
            unsafe_allow_html=True,
        )
        return

    opts, token = _sidebar_controls(settings, service)
    auth = resolve_principal(settings, token)
    _hero(settings)
    _flow_toggle("workspace_how")
    if st.session_state.get("show_flow"):
        st.html(render_flow_html())
    _flash()
    if auth.principal is None:
        _auth_gate(auth.error)
        return
    principal = auth.principal

    ask_tab, search_tab, library_tab = st.tabs(["Ask", "Search", "Library"])
    with ask_tab:
        _ask_tab(service, settings, principal, opts)
    with search_tab:
        _search_tab(service, settings, principal, opts)
    with library_tab:
        _library_tab(service, settings)


if __name__ == "__main__":
    main()
