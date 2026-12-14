import base64
import hashlib
import json
import os
import re
from typing import Callable, Dict, List, Optional, Tuple

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.retrievers import BaseRetriever

from study import (
    CACHE_ROOT,
    GENERATION_THINKING,
    LLM_MODEL,
    MAX_FULL_DOC_CHARS,
    MAX_OUTPUT_TOKENS,
    MAX_UPLOAD_MB,
    VISION_MODEL,
    ParsedPdf,
    StudyAssistant,
    build_llm,
    friendly_error,
    get_assistant,
    lock_for,
    make_throttled,
    message_text,
    trace,
    with_retry,
)
from study import get_api_key as _legacy_api_key

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CHAT_WINDOW_TURNS = 6          # how many past exchanges (user + assistant) the bot remembers
CHAT_MAX_IMAGE_MB = 10
CHAT_IMAGE_TYPES = ["png", "jpg", "jpeg", "webp"]


def get_api_key() -> str:
    """Environment variable or Streamlit secrets first; falls back to study.py's setting."""
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            key = ""
    return (key or _legacy_api_key()).strip()


# ---------------------------------------------------------------------------
# Chat assistant
# ---------------------------------------------------------------------------
CHAT_SYSTEM = (
    "You are a friendly, knowledgeable assistant that answers the user's questions clearly and accurately. "
    "Reply in the language the user writes in. Use markdown, and LaTeX ($...$) for equations. "
    "Be as concise as the question allows.\n"
    "- If <document_excerpts> are provided, base your answer on them and cite pages briefly like (p. 7) "
    "or (pp. 7-9). If they do not contain the answer, say so, then you may add what you know, clearly "
    "labelled 'Not from the document:'.\n"
    "- If no excerpts are provided, answer from your own knowledge. Never pretend to have read a document "
    "you were not given excerpts from.\n"
    "- If an image is attached, look at it and use it to answer."
)

ROUTES = ("doc_specific", "doc_overview")


class ChatAssistant:

    def __init__(self, api_key: str, study: StudyAssistant):
        self.llm = build_llm(api_key, LLM_MODEL, temperature=0.4, thinking=GENERATION_THINKING,
                             max_output_tokens=MAX_OUTPUT_TOKENS)
        self.router_llm = build_llm(api_key, VISION_MODEL, temperature=0.0)
        self.documents = study.documents
        self.rag = study.rag
        self._retrievers: Dict[str, BaseRetriever] = {}
        self._parsed: Dict[str, ParsedPdf] = {}

    # -- decide whether the document is needed, and how ---------------------
 


    def route(self, question: str, history: List[dict], doc_name: str, has_image: bool) -> Tuple[str, str]:
        recent = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-4:]) or "(none)"
        prompt = (
            "A user uploaded a PDF named '" + doc_name + "' and is chatting with an assistant. "
            "Classify their LATEST message into exactly one route:\n"
            "- doc_specific: asks about a particular topic, concept, page, slide, section, table, title, "
            "definition, equation, example or fact. Use it for ANY question about a specific part, even if "
            "the user says 'in the PDF' or 'in the file'. Examples: 'explain self-attention', "
            "'what is in the table on page 5?', 'what does section 3 say?'.\n"
            "- doc_overview: ONLY when the user wants the whole document summarized or described, with no "
            "specific topic. Examples: 'what is this PDF about?', 'summarize the whole file', "
            "'list all topics covered', 'what is the structure of the document?'.\n"
            "If unsure, choose doc_specific.\n"
            "Also write a standalone search query (no pronouns, include context from the recent "
            "conversation) for doc_specific.\n"
            f"Recent conversation:\n{recent}\n\nLatest message: {question}\n\n"
            'Reply with JSON only, like {"route": "doc_specific", "query": "..."}'
        )
        try:
            raw = message_text(with_retry(lambda: self.router_llm.invoke(prompt), "router", attempts=2))
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            data = json.loads(match.group(0)) if match else {}
            route = str(data.get("route", "")).strip()
            if route in ROUTES:
                return route, str(data.get("query") or question)
        except Exception as exc:
            trace("ROUTER", f"failed ({exc}); defaulting to doc_specific")
        return "doc_specific", question
    # -- fetch document context only when needed ----------------------------
    def _document_context(self, route: str, query: str, pdf_path: str, digest: str,
                          on_progress: Callable[[str], None]) -> Tuple[str, List[str]]:
        with lock_for(f"chat:{digest}"):
            if route == "doc_specific":
                retriever = self._retrievers.get(digest)
                warnings: List[str] = []
                if retriever is None:
                    on_progress("Preparing the PDF for search (first time only)...")
                    retriever, status, warnings = self.rag.get_retriever(pdf_path, digest, on_progress)
                    if status == "LOADED_FROM_CACHE":
                        trace("RAG", "YES | index loaded from disk cache -> no parsing, NO vision needed")
                    else:
                        trace("RAG", "YES | index built now (parsing + embedding); "
                                     "see the [VISION] line above for vision use")
                    if not warnings:
                        self._retrievers[digest] = retriever
                else:
                    trace("RAG", "YES | retriever already in memory -> no parsing, NO vision needed")
                try:
                    ctx = self.rag.retrieve_context(retriever, query)
                    trace("RAG", f"retrieved ~{ctx.count('[Page ')} chunk(s), {len(ctx)} chars | query={query!r}")
                    return ctx, warnings
                except ValueError:
                    trace("RAG", "no matching chunks found in the PDF")
                    return "", warnings

            # doc_overview
            trace("RAG", "NO | whole-document mode (full text is sent instead)")
            parsed = self._parsed.get(digest)
            if parsed is None:
                trace("DOC", "reading the PDF now (see [PARSE] and [VISION] lines for vision use)")
                parsed = self.documents.load(pdf_path, digest, on_progress)
                if not parsed.warnings:
                    self._parsed[digest] = parsed
            else:
                trace("DOC", "full text already in memory -> no parsing, NO vision needed")
            context = parsed.markdown()
            warnings = list(parsed.warnings)
            if len(context) > MAX_FULL_DOC_CHARS:
                context = context[:MAX_FULL_DOC_CHARS]
                warnings.append("The PDF is very long, so only the first part was used for this answer. "
                                "Ask about a specific topic to search the rest.")
            return context, warnings

    # -- build messages (window memory) -------------------------------------
    @staticmethod
    def _content(text: str, images: Optional[List[Tuple[str, bytes]]]):
        if not images:
            return text
        parts: list = [{"type": "text", "text": text}]
        for mime, data in images:
            parts.append({"type": "image_url",
                          "image_url": {"url": f"data:{mime};base64," + base64.b64encode(data).decode("ascii")}})
        return parts

    def _build_messages(self, history: List[dict], question: str, images, context: str, doc_name: str) -> list:
        messages: list = [SystemMessage(content=CHAT_SYSTEM)]
        for m in history[-2 * CHAT_WINDOW_TURNS:]:           # sliding window
            if m["role"] == "user":
                messages.append(HumanMessage(content=self._content(m["content"], m.get("images"))))
            else:
                messages.append(AIMessage(content=m["content"]))
        text = question
        if context:
            text = (f"<document_excerpts name=\"{doc_name}\">\n{context}\n</document_excerpts>\n\n"
                    f"Question: {question}")
        messages.append(HumanMessage(content=self._content(text, images)))
        return messages

    # -- main entry ----------------------------------------------------------
    def chat(self, history: List[dict], question: str, images: Optional[List[Tuple[str, bytes]]],
            pdf_path: Optional[str], digest: Optional[str], doc_name: str,
            on_progress: Callable[[str], None], on_token: Callable[[str], None]
            ) -> Tuple[str, str, List[str]]:
        route, query, context, warnings = "general", question, "", []
        trace("CHAT", f"----- new question: {question[:80]!r} -----")
        if pdf_path and digest:
            on_progress("Thinking...")
            route, query = self.route(question, history, doc_name, bool(images))
            trace("CHAT", f"router decided: {route}")
            context, warnings = self._document_context(route, query, pdf_path, digest, on_progress)
        else:
            trace("RAG", "NO | no PDF uploaded (answered from own knowledge)")

        if images:
            trace("IMAGE", f"{len(images)} user image(s) sent directly to {LLM_MODEL} "
                        f"(this is NOT the PDF vision pipeline)")
        trace("CHAT", f"SUMMARY | RAG={'YES' if route == 'doc_specific' else 'NO'} | "
                    f"whole-doc={'YES' if route == 'doc_overview' else 'NO'} | "
                    f"PDF context used={'YES' if context else 'NO'} | user image={'YES' if images else 'NO'}")

        on_progress("Writing the answer...")
        messages = self._build_messages(history, question, images, context, doc_name)

        def attempt() -> str:
            acc = ""
            for chunk in self.llm.stream(messages):
                acc += message_text(chunk)
                on_token(acc)
            return acc

        text = with_retry(attempt, "chat generation", attempts=2).strip()
        if not text:
            raise ValueError("The AI returned an empty answer. Please try again.")
        return text, route, warnings

@st.cache_resource(show_spinner=False)
def get_chat_assistant(api_key: str) -> ChatAssistant:
    return ChatAssistant(api_key, get_assistant(api_key))


# ---------------------------------------------------------------------------
# Chatbot GUI (called from main.py)
# ---------------------------------------------------------------------------
ROUTE_LABELS = {
    "general": "💡 Answered from the model's own knowledge",
    "doc_specific": "🔎 Answered from the relevant parts of your PDF",
    "doc_overview": "📄 Answered from the whole PDF",
}


def chat_page() -> None:
    st.title("💬 Study Chat")
    st.caption("Ask anything. Optionally attach a PDF and/or an image.")
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("img_key", 0)

    with st.sidebar:
        st.header("Attachments (optional)")
        pdf_file = st.file_uploader("PDF", type=["pdf"], key="chat_pdf")
        img_file = st.file_uploader("Image (sent with your next message)", type=CHAT_IMAGE_TYPES,
                                    key=f"chat_img_{st.session_state['img_key']}")
        if st.button("🗑️ Clear conversation"):
            st.session_state["chat_history"] = []
            st.rerun()

    # Save the PDF once to disk (the RAG index is only built if a question needs it)
    pdf_path = digest = None
    doc_name = ""
    if pdf_file:
        data = pdf_file.getvalue()
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            st.sidebar.error(f"PDF is larger than {MAX_UPLOAD_MB} MB.")
        else:
            digest = hashlib.sha256(data).hexdigest()[:16]
            upload_dir = CACHE_ROOT / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            saved = upload_dir / f"{digest}.pdf"
            if not saved.exists():
                saved.write_bytes(data)
            pdf_path, doc_name = str(saved), pdf_file.name
            st.sidebar.success(f"PDF ready: {doc_name}")

    # Show history
    for m in st.session_state["chat_history"]:
        with st.chat_message(m["role"]):
            for _, img_bytes in m.get("images") or []:
                st.image(img_bytes, width=240)
            st.markdown(m["content"])
            if m["role"] == "assistant" and m.get("route"):
                st.caption(ROUTE_LABELS[m["route"]])

    prompt = st.chat_input("Ask a question...")
    if not prompt:
        return

    api_key = get_api_key()
    if not api_key:
        st.error("The service is not configured yet. Please contact the administrator.")
        return

    images: List[Tuple[str, bytes]] = []
    if img_file:
        if img_file.size > CHAT_MAX_IMAGE_MB * 1024 * 1024:
            st.error(f"Image is larger than {CHAT_MAX_IMAGE_MB} MB.")
            return
        images.append((img_file.type or "image/jpeg", img_file.getvalue()))

    with st.chat_message("user"):
        for _, img_bytes in images:
            st.image(img_bytes, width=240)
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status, live = st.empty(), st.empty()
        try:
            text, route, warnings = get_chat_assistant(api_key).chat(
                history=st.session_state["chat_history"],
                question=prompt,
                images=images or None,
                pdf_path=pdf_path,
                digest=digest,
                doc_name=doc_name,
                on_progress=lambda msg: status.info(msg),
                on_token=make_throttled(live),
            )
        except Exception as exc:
            trace("ERROR", repr(exc))
            status.empty()
            live.empty()
            st.error(friendly_error(exc))
            return
        status.empty()
        live.markdown(text)
        st.caption(ROUTE_LABELS[route])
        for w in warnings:
            st.warning(w)

    # Commit to memory only after success
    hist = st.session_state["chat_history"]
    hist.append({"role": "user", "content": prompt, "images": images or None})
    hist.append({"role": "assistant", "content": text, "route": route})
    st.session_state["chat_history"] = hist[-2 * CHAT_WINDOW_TURNS * 3:]  # a little extra kept for display
    if images:
        st.session_state["img_key"] += 1   # resets the image uploader
        st.rerun()