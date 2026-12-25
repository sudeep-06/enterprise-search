"""Streamlit UI helpers and an end-to-end headless AppTest run."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from entsearch import ui
from entsearch.access import ADMIN, ALL_GROUPS
from entsearch.config import Settings
from entsearch.models import AnswerResult, Citation
from entsearch.openrouter import OpenRouterError

ROOT = Path(__file__).resolve().parents[1]


def make_settings(tmp_path: Path, **overrides) -> Settings:
    defaults = {
        "openrouter_api_key": "",
        "embedding_provider": "hashing",
        "rerank_provider": "lexical",
        "generation_provider": "extractive",
        "qdrant_url": "",
        "qdrant_local_path": str(tmp_path / "qdrant"),
        "qdrant_collection": "ui_test",
        "access_tokens": "",
        "allow_anonymous": True,
        "upload_dir": str(tmp_path / "uploads"),
        "sample_corpus_path": str(ROOT / "data" / "sample_docs.jsonl"),
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def result(**overrides) -> AnswerResult:
    base = {
        "question": "What is the default per-file upload size limit?",
        "answer": "The default per-file size limit is 10 MiB [1]. It is configurable per workspace.",
        "citations": [
            Citation(
                marker=1,
                doc_id="dsid_1",
                title="Add multipart upload support",
                source_type="github",
                snippet="The default per-file size limit is 10 MiB.",
            )
        ],
        "latency_ms": {"retrieve_ms": 12.0, "generate_ms": 200.0},
        "mode": "hybrid",
        "model": "openrouter:openai/gpt-5-mini",
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "cost": 0.0004,
        },
    }
    base.update(overrides)
    return AnswerResult(**base)


# --- pure helpers -----------------------------------------------------------
def test_esc_neutralises_html() -> None:
    assert ui.esc('<script>alert("x")</script>') == "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"


def test_format_answer_html_escapes_and_formats() -> None:
    html = ui.format_answer_html(
        "The limit is **10 MiB** [1].\n\n- one\n- two\n\n1. first\n2. second"
    )
    assert "<strong>10 MiB</strong>" in html
    assert '<span class="cite-chip"' in html
    assert ">1</span>" in html
    assert "<ul><li>one</li><li>two</li></ul>" in html
    assert "<ol><li>first</li><li>second</li></ol>" in html


def test_format_answer_html_does_not_execute_model_html() -> None:
    html = ui.format_answer_html('<img src=x onerror="alert(1)"> [2]')
    assert "<img" not in html
    assert "&lt;img" in html
    assert '<span class="cite-chip" title="Source 2">2</span>' in html


def test_format_tokens_and_cost() -> None:
    assert ui.format_tokens({"total_tokens": 1234}) == "1,234 tokens"
    assert ui.format_tokens({"prompt_tokens": 10, "completion_tokens": 5}) == "15 tokens"
    assert ui.format_tokens({}) == ""
    assert ui.format_cost({"cost": 0.00042}) == "$0.00042"
    assert ui.format_cost({"cost": 0.0123}) == "$0.0123"
    assert ui.format_cost({"cost": 0}) == ""
    assert ui.format_cost({}) == ""


def test_status_pill_states() -> None:
    assert "Citations verified" in ui.status_pill(result())
    assert "Unverified" in ui.status_pill(result(citations=[], unverified=True))
    assert "Not in documents" in ui.status_pill(result(citations=[], refused=True))


def test_render_answer_contains_sources_and_escapes_documents() -> None:
    res = result(
        citations=[
            Citation(
                marker=1,
                doc_id="d1",
                title="<b>Title</b>",
                source_type="github",
                snippet="<script>bad()</script> snippet",
            )
        ]
    )
    html = ui.render_answer_html(res, {"d1": "Full text <script>bad()</script>"})
    assert "answer-card" in html
    assert "Citations verified" in html
    assert "openai/gpt-5-mini" in html
    assert "120 tokens" in html
    assert "$0.00040" in html
    assert "source-card" in html
    assert "&lt;b&gt;Title&lt;/b&gt;" in html
    assert "<script>bad()</script>" not in html
    assert "&lt;script&gt;bad()&lt;/script&gt;" in html


def test_refusal_has_no_citation_chip_and_shows_notice() -> None:
    res = result(answer="I could not find this in the indexed documents.", citations=[], refused=True)
    html = ui.render_answer_html(res, {})
    assert "Not in documents" in html
    assert "No indexed document supports this question" in html
    assert "source-card" not in html


def test_render_results_html_shows_rank_and_escapes() -> None:
    from entsearch.models import RetrievedChunk

    chunks = [
        RetrievedChunk(
            chunk_id="c0",
            doc_id="d0",
            text="<b>hello</b> " + "word " * 120,
            title="Doc <one>",
            source_type="slack",
            score=0.912,
        )
    ]
    html = ui.render_results_html(chunks, {"retrieve_ms": 5.0}, "hybrid")
    assert "1 result" in html
    assert "Hybrid · 5 ms" in html
    assert "Doc &lt;one&gt;" in html
    assert "0.912" in html
    assert "<b>hello</b>" not in html
    assert "Full chunk" in html


def test_answer_as_markdown_includes_sources() -> None:
    text = ui.answer_as_markdown(result())
    assert "# What is the default per-file upload size limit?" in text
    assert "## Sources" in text
    assert "`dsid_1`" in text


def test_resolve_principal_modes() -> None:
    anonymous = make_settings(Path("/tmp"), allow_anonymous=True)
    assert ui.resolve_principal(anonymous, "").principal == ADMIN

    locked = make_settings(Path("/tmp"), allow_anonymous=False)
    assert ui.resolve_principal(locked, "").principal is None
    assert "locked" in ui.resolve_principal(locked, "").error.lower()

    private = make_settings(
        Path("/tmp"),
        allow_anonymous=False,
        access_tokens="eng-token=dev:group:engineering",
    )
    missing = ui.resolve_principal(private, "")
    assert missing.principal is None and "access token" in missing.error.lower()
    assert ui.resolve_principal(private, "wrong").principal is None
    principal = ui.resolve_principal(private, "eng-token").principal
    assert principal is not None and principal.subject == "dev"
    assert "group:engineering" in principal.groups

    broken = make_settings(Path("/tmp"), access_tokens="malformed")
    assert ui.resolve_principal(broken, "x").principal is None


def test_system_prompt_escaped_values_keep_public_group_constant() -> None:
    # Sanity: ALL_GROUPS marker used by access policy stays stable for the UI docs.
    assert ALL_GROUPS == "group:all"


# --- Streamlit AppTest end-to-end -------------------------------------------
def _app(tmp_path: Path, monkeypatch, *, view: str = "workspace", **overrides) -> AppTest:
    settings = make_settings(tmp_path, **overrides)
    monkeypatch.setattr("entsearch.ui.get_settings", lambda: settings)
    ui._load_service.clear()
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120)
    at.session_state["view"] = view
    at.run()
    return at


def _markdown(at: AppTest) -> str:
    """All custom HTML and Markdown rendered on the page."""
    parts = [item.value for item in at.markdown]
    parts += [item.value for item in at.html]
    return "\n".join(parts)


def test_flow_html_lists_every_step() -> None:
    html = ui.render_flow_html()
    assert "From question to cited answer." in html
    assert "5 steps" in html
    for title, _detail in ui.FLOW_STEPS:
        assert title in html
    assert "Every answer is checked against its sources" in html


def test_landing_hero_and_features_are_branded() -> None:
    hero = ui.render_landing_hero_html()
    assert "Trellis" in hero
    assert "Answers you can trace." in hero
    features = ui.render_landing_features_html()
    assert "One key, every stage" in features
    assert "Citations or a refusal" in features
    assert "Private by design" in features


def test_static_landing_page_has_flow_button_and_workspace_cta() -> None:
    page = (ROOT / "landing" / "index.html").read_text(encoding="utf-8")
    assert "Trellis" in page
    assert "Answers you can trace." in page
    assert "data-flow-toggle" in page
    assert ">How it works<" in page
    assert "data-workspace-link" in page
    assert 'id="flow"' in page


def test_landing_how_it_works_flow_button_toggles(tmp_path: Path, monkeypatch) -> None:
    at = _app(tmp_path, monkeypatch, view="landing")
    assert not at.exception
    page = _markdown(at)
    assert "Answers you can trace." in page
    assert "One key, every stage" in page
    assert "From question to cited answer." not in page

    how = next(button for button in at.button if button.label == "How it works")
    how.click().run()
    assert not at.exception
    page = _markdown(at)
    assert "From question to cited answer." in page
    assert "Verify" in page
    assert any(button.label == "Hide how it works" for button in at.button)

    hide = next(button for button in at.button if button.label == "Hide how it works")
    hide.click().run()
    assert not at.exception
    assert "From question to cited answer." not in _markdown(at)


def test_landing_open_workspace_enters_the_app(tmp_path: Path, monkeypatch) -> None:
    at = _app(tmp_path, monkeypatch, view="landing")
    assert not at.exception
    open_btn = next(button for button in at.button if button.label == "Open workspace")
    open_btn.click().run()
    assert not at.exception
    page = _markdown(at)
    assert "Your workspace is empty" in page
    assert "Offline demo" in page
    assert "From question to cited answer." not in page


def test_workspace_how_it_works_flow_button_toggles(tmp_path: Path, monkeypatch) -> None:
    at = _app(tmp_path, monkeypatch, view="workspace")
    assert not at.exception
    assert "From question to cited answer." not in _markdown(at)
    how = next(button for button in at.button if button.label == "How it works")
    how.click().run()
    assert not at.exception
    page = _markdown(at)
    assert "From question to cited answer." in page


def test_app_renders_hero_and_offline_banner(tmp_path: Path, monkeypatch) -> None:
    at = _app(tmp_path, monkeypatch)
    assert not at.exception
    page = _markdown(at)
    assert "Answers you can trace." in page
    assert "Offline demo" in page
    assert "Your workspace is empty" in page


def test_app_sample_workspace_then_answer(tmp_path: Path, monkeypatch) -> None:
    at = _app(tmp_path, monkeypatch)
    assert not at.exception

    seed = next(button for button in at.button if button.label == "Load sample workspace")
    seed.click().run()
    assert not at.exception
    page = _markdown(at)
    assert "Your workspace is empty" not in page
    assert "12 documents" in page

    at.text_input(key="question_input").set_value(
        "What is the default per-file upload size limit?"
    )
    ask = next(button for button in at.button if button.label == "Ask")
    ask.click().run()
    assert not at.exception
    page = _markdown(at)
    assert "answer-card" in page
    assert "10 MiB" in page
    assert "source-card" in page
    assert "Citations verified" in page


def test_app_locked_workspace_shows_auth_gate(tmp_path: Path, monkeypatch) -> None:
    at = _app(tmp_path, monkeypatch, allow_anonymous=False, access_tokens="")
    assert not at.exception
    page = _markdown(at)
    assert "This workspace is private" in page
    assert "locked" in page


def test_app_private_workspace_accepts_token(tmp_path: Path, monkeypatch) -> None:
    at = _app(
        tmp_path,
        monkeypatch,
        allow_anonymous=False,
        access_tokens="eng-token=dev:group:engineering",
    )
    assert not at.exception
    assert "This workspace is private" in _markdown(at)
    at.text_input(key="token_input").set_value("eng-token").run()
    assert not at.exception
    assert "This workspace is private" not in _markdown(at)
    page = _markdown(at)
    assert "Answers you can trace." in page


def test_app_shows_friendly_error_when_openrouter_fails(tmp_path: Path, monkeypatch) -> None:
    settings = make_settings(tmp_path, allow_anonymous=True)
    monkeypatch.setattr("entsearch.ui.get_settings", lambda: settings)
    ui._load_service.clear()
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120)
    at.session_state["view"] = "workspace"
    at.run()
    seed = next(button for button in at.button if button.label == "Load sample workspace")
    seed.click().run()

    def boom(*args, **kwargs):
        raise OpenRouterError("OpenRouter 401: No auth credentials found. Check OPENROUTER_API_KEY.")

    # The script caches the service in st.cache_resource; patch that same instance.
    service = ui._load_service(settings.model_dump_json())
    monkeypatch.setattr(service, "answer", boom)

    at.text_input(key="question_input").set_value("What is the limit?")
    ask = next(button for button in at.button if button.label == "Ask")
    ask.click().run()
    assert not at.exception
    page = _markdown(at)
    assert "Could not get an answer" in page
    assert "OPENROUTER_API_KEY" in page
