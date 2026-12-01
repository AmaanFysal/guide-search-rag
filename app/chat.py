"""GuideSearch chat UI.

    uv run streamlit run app/chat.py

Calls the same pipeline as `guidesearch ask`: section chunks, hybrid search with
contextual headers and re-ranking, then Claude with citations. Needs ANTHROPIC_API_KEY in
the environment or in .env.
"""

from __future__ import annotations

import html
import re
from collections import Counter
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from guidesearch.cli import MANIFEST, ROOT, build_generator
from guidesearch.generate import Answer, Generator
from guidesearch.manifest import load_manifest

load_dotenv(ROOT / ".env")

EXAMPLES = [
    ("Ventilation", "Where should I put a CO2 monitor in a lounge?"),
    (
        "Respiratory infection",
        "A resident with flu is on antivirals. How long should they stay apart?",
    ),
    ("Outbreaks", "Can we use portable fans during a respiratory outbreak?"),
    ("Not covered", "How many air changes per hour does a care home bedroom need?"),
]

# Publisher badge colours: one hue per organisation, readable on the light card
PUBLISHER_GROUP = {"UKHSA / DHSC": "ukhsa", "UKHSA": "ukhsa", "HSE": "hse", "CQC": "cqc"}

CSS = "<style>" + (Path(__file__).parent / "style.css").read_text() + "</style>"


@st.cache_resource(show_spinner="Loading search models (first run only)…")
def generator() -> Generator:
    return build_generator()


@st.cache_data
def publisher_counts() -> list[tuple[str, str, int]]:
    counts = Counter(s.publisher for s in load_manifest(MANIFEST))
    groups: dict[str, list] = {}
    for pub, n in counts.items():
        g = PUBLISHER_GROUP.get(pub, "ukhsa")
        label = "UKHSA / DHSC" if g == "ukhsa" else pub
        groups.setdefault(g, [label, 0])[1] += n
    return [(g, label, n) for g, (label, n) in groups.items()]


def section_name(gen: Generator, chunk_id: str, title: str) -> str:
    """The section's own heading, skipping levels that only repeat the page title."""
    chunk = gen.by_id.get(chunk_id)
    path = [h for h in (chunk.heading_path if chunk else []) if h not in title]
    return path[-1] if path else ""


def answer_markdown(text: str, turn: int) -> str:
    """Markdown answer with [n] markers turned into links to the matching source card."""
    safe = text.replace("<", "&lt;")
    return re.sub(
        r"\[(\d+)\]",
        lambda m: f'<sup class="gs-cite"><a href="#src-{turn}-{m.group(1)}">{m.group(1)}</a></sup>',
        safe,
    )


def flatten(text: str) -> str:
    """One line per passage: list items from the guidance become "a · b · c", so the
    Markdown renderer cannot turn them into widely spaced lists inside the card."""
    lines = [ln.strip().lstrip("-").strip() for ln in text.splitlines()]
    out = ""
    for ln in filter(None, lines):
        if not out:
            out = ln
        elif out.endswith(":"):
            out += " " + ln
        else:
            out += (" · " if not out.endswith((".", "?", "!")) else " ") + ln
    return out


def sources_html(gen: Generator, ans: Answer, turn: int) -> str:
    groups: dict[str, list] = {}
    for n, src in enumerate(ans.sources, start=1):
        groups.setdefault(src.url, []).append((n, src))
    cards = []
    for url, items in groups.items():
        first = items[0][1]
        doc = gen.docs.get(first.doc_id)
        publisher = doc.publisher if doc else ""
        badge = PUBLISHER_GROUP.get(publisher, "ukhsa")
        where = section_name(gen, first.chunk_id, first.title)
        anchors = "".join(f'<a id="src-{turn}-{n}"></a>' for n, _ in items)
        nums = " ".join(f"[{n}]" for n, _ in items)
        title = html.escape(first.title)
        section = f" <span>› {html.escape(where)}</span>" if where else ""
        passages = "".join(
            f'<div class="gs-passage"><div class="n">{n}</div>'
            f"<blockquote>{html.escape(flatten(src.cited_text))}</blockquote></div>"
            for n, src in items
        )
        link = (
            f'<div class="gs-link"><a href="{html.escape(url)}" target="_blank" rel="noopener">'
            "Read this section of the guidance ↗</a></div>"
            if url.startswith("https://")
            else ""
        )
        cards.append(
            f'{anchors}<details class="gs-src" open><summary>'
            f'<span class="gs-badge gs-{badge}">{html.escape(publisher)}</span>'
            f'<span class="gs-nums">{nums}</span>'
            f'<span class="gs-where">{title}{section}</span></summary>'
            f'<div class="gs-body">{passages}{link}</div></details>'
        )
    head = f"Sources · {len(groups)} section{'s' if len(groups) != 1 else ''}"
    return f'<div class="gs-sources-head">{head}</div>' + "".join(cards)


def render_answer(gen: Generator, ans: Answer, turn: int) -> None:
    with st.container(key=f"answer-{turn}"):
        if not ans.found:
            st.markdown(
                '<span class="gs-status none">Not covered by the indexed guidance</span>',
                unsafe_allow_html=True,
            )
            st.markdown(
                "None of the passages found answer this question. The guidance covers "
                "infection prevention and control and ventilation in adult social care in "
                "England, from UKHSA, DHSC, HSE and CQC."
            )
        else:
            n_sections = len({s.url for s in ans.sources})
            label = f"Based on {n_sections} section{'s' if n_sections != 1 else ''} of guidance"
            st.markdown(f'<span class="gs-status ok">{label}</span>', unsafe_allow_html=True)
            st.markdown(answer_markdown(ans.text, turn), unsafe_allow_html=True)
        if ans.sources:
            st.markdown(sources_html(gen, ans, turn), unsafe_allow_html=True)
        st.markdown(
            f'<div class="gs-meta">Search {ans.retrieval_ms / 1000:.1f} s · answer '
            f"{ans.generation_ms / 1000:.1f} s · {ans.input_tokens:,} in / "
            f"{ans.output_tokens:,} out tokens · {html.escape(ans.model)}</div>",
            unsafe_allow_html=True,
        )


def run(question: str) -> dict:
    import anthropic

    try:
        return {"answer": generator().answer(question)}
    except anthropic.AuthenticationError:
        return {"error": "The Anthropic API key was rejected. Check the key in .env."}
    except anthropic.APIConnectionError:
        return {"error": "Could not reach the Anthropic API. Check your connection and try again."}
    except TypeError as exc:
        if "authentication" not in str(exc):
            raise
        return {"error": "No Anthropic API key found. Add ANTHROPIC_API_KEY to .env."}


# ---------------------------------------------------------------- page

st.set_page_config(page_title="GuideSearch", page_icon="🩺", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)

if "turns" not in st.session_state:
    st.session_state.turns = []
turns: list[dict] = st.session_state.turns

pubs = "".join(
    f'<span class="gs-pub gs-{g}"><b>{html.escape(label)}</b> {n} '
    f"page{'s' if n != 1 else ''}</span>"
    for g, label, n in publisher_counts()
)
intro = (
    '<p class="gs-sub">Answers on infection prevention and control and ventilation in adult '
    "social care, taken only from official guidance. Every statement links to the passage it "
    "comes from.</p>"
    if not turns
    else ""
)
st.markdown(
    f'<header class="gs-hero{" compact" if turns else ""}">'
    '<p class="gs-eyebrow">GuideSearch</p>'
    '<div class="gs-title" role="heading" aria-level="1">'
    "Ask the care home infection control guidance</div>"
    f'{intro}<div class="gs-pubs">{pubs}</div>'
    '<p class="gs-note">Not clinical advice. Guidance changes; check the linked source.</p>'
    "</header>",
    unsafe_allow_html=True,
)

# The example grid keeps its own slot on every run, empty once a conversation starts, so
# the answer area never inherits the grid's elements while an answer is being generated.
examples = st.empty()
if not turns:
    with examples.container():
        st.markdown('<div class="gs-section-label">Try a question</div>', unsafe_allow_html=True)
        cols = st.columns(2)
        for i, (topic, q) in enumerate(EXAMPLES):
            with cols[i % 2], st.container(key=f"ex-{i}"):
                st.markdown(f'<p class="gs-topic">{topic}</p>', unsafe_allow_html=True)
                if st.button(q, key=f"exb-{i}"):
                    turns.append({"q": q})
                    st.rerun()

pending = None  # (turn, slot) for a question still waiting for its answer
for i, turn in enumerate(turns):
    st.markdown(f'<div class="gs-q">{html.escape(turn["q"])}</div>', unsafe_allow_html=True)
    if "answer" in turn:
        render_answer(generator(), turn["answer"], i)
    elif "error" in turn:
        st.error(turn["error"])
    else:
        pending = (turn, st.container(key=f"answer-{i}"))

if turns and st.button("Start a new conversation", key="clear", type="tertiary"):
    st.session_state.turns = []
    st.rerun()

with st.expander("About this tool"):
    st.markdown(
        "GuideSearch searches 28 pages of guidance (section chunks, BM25 and embeddings fused "
        "and re-ranked), then asks Claude to answer from the top 5 passages only, citing each "
        "statement. On a 50-question test set it declined all 8 questions the guidance does "
        "not cover, scored 0.952 for correctness and 0.998 for faithfulness to the passages. "
        "Answers may be incomplete where a question needs several documents."
    )

typed = st.chat_input("Ask about infection control or ventilation in a care home…")
if typed:
    turns.append({"q": typed})
    st.rerun()

# Answer last, after the rest of the page has been drawn, so nothing from the previous
# screen lingers below the spinner while the answer is generated.
if pending:
    turn, slot = pending
    with slot, st.spinner("Searching 28 guidance pages and writing an answer…"):
        turn.update(run(turn["q"]))
    st.rerun()
