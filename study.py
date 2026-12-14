import base64
import hashlib
import os
import re
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Set, Tuple, TypeVar

import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

# ---------------------------------------------------------------------------
# Config (set by the developer, never shown to users)
# ---------------------------------------------------------------------------
# Preferred: set the GEMINI_API_KEY environment variable (or .streamlit/secrets.toml).
# Fallback: paste your NEW key between the quotes below. Never share or publish a file with a real key in it.


CACHE_ROOT = Path(os.environ.get("CACHE_DIR", "./cache"))
CACHE_VERSION = "v2"           # bump when you change VISION_PROMPT or VISION_DPI (re-reads all image pages)
INDEX_VERSION = "v3"           # bump when you change chunk settings or retrieval (rebuilds only the search index)
EMBED_MODEL = "gemini-embedding-001"
LLM_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.7-flash")                  # writes the answer
VISION_MODEL = os.environ.get("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite")   # reads image pages
VISION_THINKING = "low"
GENERATION_THINKING = os.environ.get("GEMINI_THINKING_LEVEL", "low")        # "" = model default

EMBED_BATCH_SIZE = 20          # paid plan: you can try 50
SLEEP_BETWEEN_BATCHES = 1.5    # paid plan: you can try 0.3
RETRY_ATTEMPTS = 4
RETRY_BASE_DELAY = 4.0

VISION_BATCH_PAGES = 4
VISION_WORKERS = 2            # parallel vision requests; use 2 if you see "busy" errors
VISION_DPI = 110               # raise to 130-150 if small text or equations are misread
VISION_JPEG_QUALITY = 85
MAX_VISION_PAGES = float("inf")        # raise to 50-100 if you have a paid plan and want to read more image pages
MIN_PAGE_TEXT_CHARS = 80
MIN_DRAWINGS = 200             # vector shapes that mark a diagram or chart
MIN_IMAGE_AREA = 0.25          # an image must cover 25% of the page (ignores logos)

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 150
RETRIEVAL_K = 12
MAX_FULL_DOC_CHARS = 300_000   # about 40k tokens; enter a topic to cover the rest of a longer document
MAX_UPLOAD_MB = 50

# Generation speed settings
MAX_OUTPUT_TOKENS = 4096       # hard cap on the length of the generated answer
SUMMARY_WORD_LIMIT = 1500       # asked of the model for the whole summary
PART_CHARS = 40_000            # full-document mode: documents longer than this are split into parts
PARALLEL_WORKERS = 3           # parts written at the same time; lower if you see "busy" errors
UI_REFRESH_SECONDS = 0.15      # minimum time between live redraws while the answer streams

T = TypeVar("T")
_LOCKS: Dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
from dotenv import load_dotenv

load_dotenv()

def lock_for(key: str) -> threading.Lock:
    """One lock per key (for example per PDF), so different PDFs never wait for each other."""
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.Lock())


def trace(tag: str, message: str) -> None:
    print(f"[{tag}] {message}", flush=True)


@contextmanager
def timed(label: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        trace("TIME", f"{label}: {time.perf_counter() - start:.1f}s")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            key = ""
    return (key or API_KEY).strip()


def file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


_TRANSIENT_CODE = re.compile(r"\b(429|500|502|503|504)\b")
_TRANSIENT_WORDS = (
    "exhausted", "quota", "rate limit", "rate-limit", "too many requests",
    "internal server error", "unavailable", "overloaded",
    "timeout", "timed out", "deadline", "connection",
)


def is_transient(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return bool(_TRANSIENT_CODE.search(text)) or any(w in text for w in _TRANSIENT_WORDS)


def with_retry(fn: Callable[[], T], what: str, attempts: int = RETRY_ATTEMPTS) -> T:
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            if attempt == attempts - 1 or not is_transient(exc):
                raise
            delay = RETRY_BASE_DELAY * (2 ** attempt)
            trace("RETRY", f"{what} hit {type(exc).__name__}. Waiting {delay:.0f}s "
                           f"(retry {attempt + 1}/{attempts - 1})...")
            time.sleep(delay)
    raise RuntimeError("unreachable")


_CHATTER_MARKERS = ("let me know", "feel free to", "would you like me", "happy to help",
                    "do you want me", "hope this helps")


def strip_chatter(text: str) -> str:
    text = text.strip()
    parts = text.rsplit("\n\n", 1)
    if len(parts) == 2 and len(parts[1]) < 300 and any(m in parts[1].lower() for m in _CHATTER_MARKERS):
        return parts[0].rstrip()
    return text


def message_text(msg) -> str:
    content = getattr(msg, "content", msg)
    if isinstance(content, str):
        return content
    parts: List[str] = []
    for part in content or []:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            parts.append(part.get("text", ""))
    return "".join(parts)


def _llm_accepts(arg: str) -> bool:
    for name, info in ChatGoogleGenerativeAI.model_fields.items():
        if arg in (name, getattr(info, "alias", None), getattr(info, "validation_alias", None)):
            return True
    return False


def build_llm(api_key: str, model: str, temperature: float, thinking: str = "",
              max_output_tokens: int = 0) -> ChatGoogleGenerativeAI:
    kwargs = dict(model=model, temperature=temperature, google_api_key=api_key)
    if thinking and _llm_accepts("thinking_level"):
        kwargs["thinking_level"] = thinking
    if max_output_tokens and _llm_accepts("max_output_tokens"):
        kwargs["max_output_tokens"] = max_output_tokens
    return ChatGoogleGenerativeAI(**kwargs)


def make_throttled(live, interval: float = UI_REFRESH_SECONDS) -> Callable[[str], None]:
    """Redraw the streamed text at most once per `interval` seconds instead of on every token."""
    last = [0.0]

    def callback(text: str) -> None:
        now = time.perf_counter()
        if now - last[0] >= interval:
            live.markdown(text)
            last[0] = now

    return callback


def friendly_error(exc: Exception) -> str:
    if isinstance(exc, ValueError):
        return str(exc)
    text = str(exc).lower()
    if "api key" in text or "api_key" in text or "permission" in text or "401" in text or "403" in text:
        return "The service is not configured correctly. Please contact the administrator."
    if is_transient(exc):
        return "The AI service is busy right now. Please wait a minute and try again."
    if "not found" in text and "model" in text:
        return "The AI model is unavailable. Please contact the administrator."
    return "Something went wrong while processing your PDF. Please try again."


def get_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)


# ---------------------------------------------------------------------------
# Local PDF reading and page analysis
# ---------------------------------------------------------------------------
def count_pages(pdf_path: str) -> int:
    doc = fitz.open(pdf_path)
    try:
        return doc.page_count
    finally:
        doc.close()


def plain_page_texts(pdf_path: str) -> List[str]:
    doc = fitz.open(pdf_path)
    try:
        return [page.get_text("text") or "" for page in doc]
    finally:
        doc.close()


def pages_with_visuals(pdf_path: str) -> Set[int]:
    doc = fitz.open(pdf_path)
    try:
        found: Set[int] = set()
        for number, page in enumerate(doc, start=1):
            try:
                area = page.rect.width * page.rect.height
                big_image = any(fitz.Rect(info["bbox"]).get_area() > MIN_IMAGE_AREA * area
                                for info in page.get_image_info())
                if big_image or len(page.get_drawings()) >= MIN_DRAWINGS:
                    found.add(number)
            except Exception:
                found.add(number)
        return found
    finally:
        doc.close()


def looks_garbled(text: str) -> bool:
    t = text.strip()
    bad = t.count("\ufffd") + 6 * t.count("(cid:")
    return bool(t) and bad / len(t) > 0.02


_PICTURE_PLACEHOLDER = re.compile(r"^\*\*==>.*?<==\*\*[ \t]*$", re.MULTILINE)


def markdown_for_pages(pdf_path: str, page_numbers: List[int], plain: List[str]) -> Dict[int, str]:
    if not page_numbers:
        return {}
    fallback = {n: plain[n - 1].strip() for n in page_numbers}
    candidates = [n for n in page_numbers if fallback[n]]
    if not candidates:
        return fallback
    try:
        import pymupdf4llm
    except ImportError:
        return fallback
    try:
        zero_based = [n - 1 for n in candidates]
        chunks = None
        with timed("pymupdf4llm"):
            for extra in ({"show_progress": False, "use_ocr": False}, {"show_progress": False}, {}):
                try:
                    chunks = pymupdf4llm.to_markdown(pdf_path, pages=zero_based, page_chunks=True, **extra)
                    break
                except TypeError:
                    continue
        if isinstance(chunks, list) and len(chunks) == len(candidates):
            out = dict(fallback)
            for n, chunk in zip(candidates, chunks):
                text = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
                out[n] = _PICTURE_PLACEHOLDER.sub("", text).strip() or fallback[n]
            return out
    except Exception as exc:
        trace("PARSE", f"pymupdf4llm failed ({exc}); using plain text.")
    return fallback


def render_pages_jpeg(pdf_path: str, page_numbers: List[int]) -> List[bytes]:
    doc = fitz.open(pdf_path)
    try:
        images = []
        for n in page_numbers:
            pix = doc[n - 1].get_pixmap(dpi=VISION_DPI, alpha=False)
            try:
                images.append(pix.tobytes("jpeg", jpg_quality=VISION_JPEG_QUALITY))
            except TypeError:
                images.append(pix.tobytes("jpeg"))
        return images
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# Gemini vision (parallel)
# ---------------------------------------------------------------------------
VISION_PROMPT = (
    "You convert lecture-slide page images into clean text for a study tool. "
    "For EACH page image, output one section that starts with a line exactly like `=== PAGE 7 ===` "
    "(using the page number given before that image), followed by:\n"
    "1. All visible text in reading order, as markdown (keep headings and bullet structure).\n"
    "2. Every equation written in LaTeX using $...$.\n"
    "3. Any table as a markdown table.\n"
    "4. For every diagram, chart, figure, or hand-drawn sketch: a line starting with `DIAGRAM:` that describes "
    "its parts, labels, arrows or data flow, and what it shows, using only what is visible.\n"
    "5. Handwriting transcribed as faithfully as possible; write [illegible] for unreadable parts.\n"
    "Rules: do not explain, summarize, or add knowledge that is not on the page. Ignore the mouse cursor, "
    "video player bars, and slide-number tags such as [12]. "
    "Output only the page sections, in order, with nothing before the first marker or after the last page."
)

_PAGE_MARKER = re.compile(r"^[^\w\n]*=+\s*PAGE\s+(\d+)\s*=+[^\w\n]*$", re.MULTILINE | re.IGNORECASE)


def _strip_wrapping_fence(body: str) -> str:
    body = body.strip()
    if body.count("```") % 2 == 1:
        body = re.sub(r"^```[a-zA-Z]*[ \t]*\n", "", body)
        body = re.sub(r"\n?```[ \t]*$", "", body)
    return body.strip()


def parse_page_sections(text: str, expected: Set[int]) -> Dict[int, str]:
    markers = list(_PAGE_MARKER.finditer(text))
    sections: Dict[int, str] = {}
    for i, m in enumerate(markers):
        number = int(m.group(1))
        end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        body = _strip_wrapping_fence(text[m.end():end])
        if number in expected and body and number not in sections:
            sections[number] = body
    return sections


class VisionTranscriber:
    def __init__(self, llm: ChatGoogleGenerativeAI):
        self.llm = llm

    @staticmethod
    def _cache_file(cache_dir: Path, number: int) -> Path:
        return cache_dir / f"page_{number:04d}.md"

    def _request(self, pdf_path: str, batch: List[int]) -> Dict[int, str]:
        images = render_pages_jpeg(pdf_path, batch)
        listing = ", ".join(str(n) for n in batch)
        content: list = [{"type": "text", "text": f"{VISION_PROMPT}\n\nThe images below are pages {listing}, in that order."}]
        for n, img in zip(batch, images):
            content.append({"type": "text", "text": f"Page {n}:"})
            content.append({
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(img).decode("ascii")},
            })
        label = f"vision pages {batch[0]}-{batch[-1]}"
        with timed(label):
            reply = with_retry(lambda: self.llm.invoke([HumanMessage(content=content)]), label)
        text = message_text(reply)
        sections = parse_page_sections(text, set(batch))
        # Single page and the model left out the "=== PAGE N ===" marker: use the whole reply.
       # if not sections and len(batch) == 1 and text.strip():
        #    sections = {batch[0]: _strip_wrapping_fence(text)}
        missing = sorted(set(batch) - set(sections))
        if missing:
            trace("VISION", f"Missing pages {missing} in reply. Raw reply started with: {text[:200]!r}")
        return sections

    def _read_batch(self, pdf_path: str, batch: List[int]) -> Tuple[List[int], Dict[int, str]]:
        try:
            got = self._request(pdf_path, batch)
        except Exception as exc:
            trace("VISION", f"Batch {batch[0]}-{batch[-1]} failed ({exc}); retrying page by page.")
            got = {}
        for n in [n for n in batch if n not in got]:
            try:
                got.update(self._request(pdf_path, [n]))
            except Exception as exc:
                trace("VISION", f"Page {n} failed ({exc}).")
        return batch, got

    def transcribe(self, pdf_path: str, pages: List[int], cache_dir: Path,
                   on_progress: Callable[[str], None]) -> Tuple[Dict[int, str], List[int]]:
        results: Dict[int, str] = {}
        todo: List[int] = []
        for n in pages:
            cached = self._cache_file(cache_dir, n)
            text = cached.read_text(encoding="utf-8") if cached.exists() else ""
            if text.strip():
                results[n] = text
            else:
                todo.append(n)
        if results:
            trace("CACHE", f"{len(results)} page transcriptions found on disk; {len(todo)} left to read.")
        if not todo:
            trace("VISION", "All image pages already cached on disk -> NO Gemini vision calls")

        failed: List[int] = []
        batches = [todo[i: i + VISION_BATCH_PAGES] for i in range(0, len(todo), VISION_BATCH_PAGES)]
        if not batches:
            return results, failed
        done = 0
        on_progress(f"Reading images and diagrams (0 of {len(batches)})...")
        with ThreadPoolExecutor(max_workers=VISION_WORKERS) as pool:
            futures = [pool.submit(self._read_batch, pdf_path, b) for b in batches]
            for future in as_completed(futures):
                batch, got = future.result()
                done += 1
                on_progress(f"Reading images and diagrams ({done} of {len(batches)})...")
                for n in batch:
                    if n in got:
                        atomic_write_text(self._cache_file(cache_dir, n), got[n])
                        results[n] = got[n]
                    else:
                        failed.append(n)
        return results, sorted(failed)


# ---------------------------------------------------------------------------
# Document assembly
# ---------------------------------------------------------------------------
@dataclass
class PageContent:
    number: int
    text: str
    source: str  # "text" | "vision"


@dataclass
class ParsedPdf:
    pages: List[PageContent]
    warnings: List[str] = field(default_factory=list)

    def markdown(self) -> str:
        return "\n\n".join(f"## Page {p.number}\n\n{p.text}" for p in self.pages if p.text.strip())


class DocumentStore:
    def __init__(self, transcriber: VisionTranscriber):
        self.transcriber = transcriber

    @staticmethod
    def cache_dir(digest: str) -> Path:
        return CACHE_ROOT / digest

    def load(self, pdf_path: str, digest: str, on_progress: Callable[[str], None]) -> ParsedPdf:
        cdir = self.cache_dir(digest)
        on_progress("Reading your PDF...")
        total = count_pages(pdf_path)
        plain = plain_page_texts(pdf_path)
        visual = pages_with_visuals(pdf_path)
        all_pages = list(range(1, total + 1))

        vision_pages = [
            n for n in all_pages
            if len(plain[n - 1].strip()) < MIN_PAGE_TEXT_CHARS or n in visual or looks_garbled(plain[n - 1])
        ]
        vision_set = set(vision_pages)
        text_pages = [n for n in all_pages if n not in vision_set]
        trace("PARSE", f"{total} pages: {len(text_pages)} local text, {len(vision_pages)} Gemini vision.")
        if vision_pages:
            trace("VISION", f"NEEDED for {len(vision_pages)} page(s): {vision_pages[:20]}"
                            f"{'...' if len(vision_pages) > 20 else ''}")
        else:
            trace("VISION", "NOT needed: all pages are readable text (no Gemini vision calls)")

        if len(vision_pages) > MAX_VISION_PAGES:
            raise ValueError(
                f"This PDF has {len(vision_pages)} pages with images or diagrams, above the limit of "
                f"{MAX_VISION_PAGES}. Please split it into smaller files."
            )

        vision_text: Dict[int, str] = {}
        failed: List[int] = []
        if vision_pages:
            with lock_for(f"vision:{digest}"):
                vision_text, failed = self.transcriber.transcribe(
                    pdf_path, vision_pages, cdir / f"vision_{VISION_MODEL}_{CACHE_VERSION}", on_progress
                )

        markdown = markdown_for_pages(pdf_path, text_pages, plain)
        pages: List[PageContent] = []
        for n in all_pages:
            if n in vision_text:
                pages.append(PageContent(n, vision_text[n], "vision"))
            elif n in markdown and markdown[n].strip():
                pages.append(PageContent(n, markdown[n], "text"))
            elif n in failed and plain[n - 1].strip():
                pages.append(PageContent(n, plain[n - 1].strip(), "text"))

        warnings: List[str] = []
        if failed:
            shown = ", ".join(str(n) for n in failed[:15]) + ("..." if len(failed) > 15 else "")
            warnings.append(f"Some pages could not be read and were left out (pages {shown}). Try again to retry them.")
        if not any(p.text.strip() for p in pages):
            raise ValueError("No readable content could be extracted from this PDF.")
        return ParsedPdf(pages=pages, warnings=warnings)


# ---------------------------------------------------------------------------
# RAG pipeline
# ---------------------------------------------------------------------------
class RAGPipeline:
    def __init__(self, embeddings: GoogleGenerativeAIEmbeddings, documents: DocumentStore):
        self.embeddings = embeddings
        self.documents = documents

    @staticmethod
    def _as_retriever(store: FAISS) -> BaseRetriever:
        return store.as_retriever(search_type="mmr",
                                  search_kwargs={"k": RETRIEVAL_K, "fetch_k": RETRIEVAL_K * 3})

    def _try_load(self, index_dir: Path) -> Optional[FAISS]:
        if not index_dir.exists():
            return None
        try:
            with timed("load FAISS index"):
                # Safe: this directory is only ever written by this app.
                return FAISS.load_local(str(index_dir), self.embeddings, allow_dangerous_deserialization=True)
        except Exception as exc:
            trace("CACHE", f"Cached index unreadable ({exc}). Rebuilding.")
            shutil.rmtree(index_dir, ignore_errors=True)
            return None

    @staticmethod
    def _chunk(parsed: ParsedPdf) -> List[Document]:
        splitter = get_splitter()
        docs: List[Document] = []
        for page in parsed.pages:
            if not page.text.strip():
                continue
            for piece in splitter.split_text(page.text):
                if piece.strip():
                    docs.append(Document(page_content=f"[Page {page.number}]\n{piece}",
                                         metadata={"page": page.number}))
        if not docs:
            raise ValueError("No text could be extracted from this PDF.")
        return docs

    def _embed_throttled(self, docs: List[Document]) -> FAISS:
        batches = [docs[i: i + EMBED_BATCH_SIZE] for i in range(0, len(docs), EMBED_BATCH_SIZE)]
        first = batches[0]
        store = with_retry(lambda: FAISS.from_documents(first, self.embeddings), "embedding")
        for batch in batches[1:]:
            time.sleep(SLEEP_BETWEEN_BATCHES)
            with_retry(lambda b=batch: store.add_documents(b), "embedding")
        return store

    @staticmethod
    def _save_index(store: FAISS, cdir: Path, index_dir: Path) -> None:
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            tmp_dir = Path(tempfile.mkdtemp(prefix="faiss_tmp_", dir=cdir))
            try:
                store.save_local(str(tmp_dir))
                try:
                    os.rename(tmp_dir, index_dir)
                except OSError:
                    if not index_dir.exists():
                        raise
                    shutil.rmtree(tmp_dir, ignore_errors=True)
            except Exception:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise
        except Exception as exc:
            trace("CACHE", f"Could not cache the index ({exc}).")

    def get_retriever(self, pdf_path: str, digest: str, on_progress: Callable[[str], None]
                      ) -> Tuple[BaseRetriever, str, List[str]]:
        """Returns (retriever, status, warnings). status: LOADED_FROM_CACHE or BUILT_NOW."""
        cdir = self.documents.cache_dir(digest)
        index_dir = cdir / f"faiss_{EMBED_MODEL}_{VISION_MODEL}_{INDEX_VERSION}"
        with lock_for(f"index:{digest}"):
            store = self._try_load(index_dir)
            if store is not None:
                trace("CACHE", "PDF loaded previously: saved index found. "
                               "SKIPPING parsing, chunking, and embedding of the document.")
                return self._as_retriever(store), "LOADED_FROM_CACHE", []

            trace("CACHE", "New PDF (no saved index): parsing, chunking, and embedding now.")
            parsed = self.documents.load(pdf_path, digest, on_progress)
            docs = self._chunk(parsed)
            batches = -(-len(docs) // EMBED_BATCH_SIZE)  # ceiling division
            trace("EMBED", f"Embedding {len(docs)} chunks in {batches} request(s).")
            on_progress("Preparing the document for search...")
            store = self._embed_throttled(docs)
            if parsed.warnings:
                trace("CACHE", "Some pages failed, so the index was NOT saved. "
                               "The next run will retry the failed pages.")
            else:
                self._save_index(store, cdir, index_dir)
                trace("CACHE", "Index saved. The next run with this PDF will skip chunking and embedding.")
            return self._as_retriever(store), "BUILT_NOW", parsed.warnings

    @staticmethod
    def retrieve_context(retriever: BaseRetriever, topics: str) -> str:
        docs = with_retry(lambda: retriever.invoke(topics), "retrieval query")
        if not docs:
            raise ValueError("Nothing in the document matched that topic. Try different wording.")
        docs = sorted(docs, key=lambda d: d.metadata.get("page", 0))
        return "\n\n---\n\n".join(d.page_content for d in docs)


# ---------------------------------------------------------------------------
# Study assistant
# ---------------------------------------------------------------------------
SYSTEM_INSTRUCTIONS = (
    "You are an expert study assistant. Answer strictly and exclusively from the lecture "
    "material provided by the user. Do not use outside knowledge or add facts that are not in "
    "the material. Tables appear as markdown tables and equations as LaTeX. Lines starting with "
    "'DIAGRAM:' describe figures and are part of the material. If a figure's content is not described "
    "in the material, say so rather than guessing. If the material does not cover something requested, "
    "say that clearly instead of inventing content. "
    "Cite source pages briefly: once at the end of each summary paragraph or section, and once at the end "
    "of each answer, like (p. 7) or (pp. 7-9), using the page markers in the material. "
    "Do not cite after every sentence.\n\n"
    "IMPORTANT: This is a ONE-SHOT document generator, not a chatbot. There is no follow-up turn. "
    "Output only the requested deliverable (summary and/or Q&A) as the final result. "
    "Do not greet the user, do not introduce yourself, do not ask questions or ask for clarification, "
    "do not offer further help (for example 'let me know if...' or 'would you like...'), and do not "
    "comment on these instructions. If something is missing or unclear, make the most reasonable "
    "assumption from the material and state it in one short line inside the document."
)

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_INSTRUCTIONS + "\n\nMode: {mode}\n\nTask:\n{task}"),
    ("human", "Focus: {focus}\n\n<lecture_material>\n{context}\n</lecture_material>"),
])


@dataclass
class StudyResult:
    text: str
    topic: Optional[str]
    warnings: List[str] = field(default_factory=list)


class StudyAssistant:
 

    def __init__(self, api_key: str):
        self.llm = build_llm(api_key, LLM_MODEL, temperature=0.2, thinking=GENERATION_THINKING,
                             max_output_tokens=MAX_OUTPUT_TOKENS)
        vision_llm = build_llm(api_key, VISION_MODEL, temperature=0.0, thinking=VISION_THINKING)
        self.documents = DocumentStore(VisionTranscriber(vision_llm))
        embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=api_key)
        self.rag = RAGPipeline(embeddings, self.documents)
        self.chain = PROMPT | self.llm | StrOutputParser()

    @staticmethod
    def _build_task(task_type: str, num_questions: Optional[int], question_type: Optional[str],
                    summary_words: int = SUMMARY_WORD_LIMIT, first_question: int = 1) -> str:
        parts = []
        if task_type in ("summary", "both"):
            parts.append("- Write a clear, well-structured summary covering the core concepts, equations, "
                         "tables, diagrams, and insights for the requested focus. "
                         f"Keep the summary under about {summary_words} words.")
        if task_type in ("qa", "both"):
            count = f"exactly {num_questions}" if num_questions else "a suitable number (about 5 to 10) of"
            style = f" Use this question type: {question_type}." if question_type else ""
            numbering = f" Number the questions starting at {first_question}." if first_question > 1 else ""
            parts.append(f"- Write {count} question-and-answer pairs.{style}{numbering} "
                         "Every question and answer must be traceable to the material.")
        return "\n".join(parts)

    def _generate(self, variables: dict, on_token: Optional[Callable[[str], None]]) -> str:
        def attempt() -> str:
            acc = ""
            start = time.perf_counter()
            first_token = None
            for piece in self.chain.stream(variables):
                if first_token is None:
                    first_token = time.perf_counter() - start
                    trace("GEN", f"first token after {first_token:.1f}s")
                acc += piece
                if on_token:
                    on_token(acc)
            trace("GEN", f"{len(acc)} chars in {time.perf_counter() - start:.1f}s total")
            return acc

        with timed("LLM generation"):
            return with_retry(attempt, "generation", attempts=2)

    @staticmethod
    def _split_parts(parsed: ParsedPdf, max_total_chars: int) -> List[Tuple[int, int, str]]:
        parts: List[Tuple[int, int, str]] = []
        cur: List[str] = []
        first = last = 0
        size = total = 0
        for p in parsed.pages:
            if not p.text.strip():
                continue
            block = f"## Page {p.number}\n\n{p.text}"
            if total + len(block) > max_total_chars:
                break
            if cur and size + len(block) > PART_CHARS:
                parts.append((first, last, "\n\n".join(cur)))
                cur, size = [], 0
            if not cur:
                first = p.number
            cur.append(block)
            last = p.number
            size += len(block)
            total += len(block)
        if cur:
            parts.append((first, last, "\n\n".join(cur)))
        return parts

    @staticmethod
    def _split_counts(total: int, n: int) -> List[int]:
        base, rem = divmod(total, n)
        return [base + (1 if i < rem else 0) for i in range(n)]

    def _generate_parallel(self, parts: List[Tuple[int, int, str]], task_type: str,
                           num_questions: Optional[int], question_type: Optional[str]) -> str:
        n = len(parts)
        wants_qa = task_type in ("qa", "both")
        counts = self._split_counts(num_questions or 8, n) if wants_qa else [0] * n
        summary_words = max(150, SUMMARY_WORD_LIMIT // n)

        jobs = []
        next_question = 1
        for (first, last, ctx), c in zip(parts, counts):
            if task_type == "qa" and c == 0:
                continue
            part_task = "summary" if (task_type == "both" and c == 0) else task_type
            task = self._build_task(part_task, c or None, question_type, summary_words, next_question)
            variables = {
                "mode": f"One section (pages {first}-{last}) of a longer lecture",
                "task": task,
                "focus": f"pages {first}-{last} of the lecture",
                "context": ctx,
            }
            jobs.append((first, last, variables))
            next_question += c

        def one(job) -> str:
            first, last, variables = job
            label = f"generation pages {first}-{last}"
            with timed(label):
                text = with_retry(lambda: self.chain.invoke(variables), label, attempts=2)
            return f"### Pages {first}-{last}\n\n{strip_chatter(text)}"

        with timed("LLM generation (parallel)"):
            with ThreadPoolExecutor(max_workers=min(PARALLEL_WORKERS, len(jobs))) as pool:
                results = list(pool.map(one, jobs))
        return "\n\n".join(results)

    def run(self, pdf_path: str, topics: Optional[str], task_type: str, num_questions: Optional[int],
            question_type: Optional[str], on_token: Optional[Callable[[str], None]] = None,
            on_progress: Optional[Callable[[str], None]] = None) -> StudyResult:
        if not pdf_path or not os.path.exists(pdf_path):
            raise ValueError("A PDF file is required.")

        progress = on_progress or (lambda message: None)
        topics = (topics or "").strip() or None
        digest = file_hash(pdf_path)
        warnings: List[str] = []
        parts: List[Tuple[int, int, str]] = []
        trace("RUN", f"task={task_type} | topic={topics!r} | pdf={digest}")

        if topics:
            retriever, _, parse_warnings = self.rag.get_retriever(pdf_path, digest, progress)
            warnings.extend(parse_warnings)
            context = self.rag.retrieve_context(retriever, topics)
        else:
            parsed = self.documents.load(pdf_path, digest, progress)
            warnings.extend(parsed.warnings)
            context = parsed.markdown()
            if len(context) > MAX_FULL_DOC_CHARS:
                context = context[:MAX_FULL_DOC_CHARS]
                warnings.append("The document is very long, so only the first part was used. "
                                "Enter a topic to cover the rest.")
            if len(context) > PART_CHARS:
                parts = self._split_parts(parsed, MAX_FULL_DOC_CHARS)

        progress("Writing your study guide...")
        if len(parts) > 1:
            trace("RUN", f"Long document: writing {len(parts)} parts in parallel.")
            text = self._generate_parallel(parts, task_type, num_questions, question_type)
        else:
            text = self._generate(
                {
                    "mode": "Focused (retrieved passages)" if topics else "Full document",
                    "task": self._build_task(task_type, num_questions, question_type),
                    "focus": topics or "the entire lecture",
                    "context": context,
                },
                on_token,
            )
        text = strip_chatter(text)
        if not text:
            raise ValueError("The AI returned an empty answer. Please try again or change the topic.")
        return StudyResult(text=text, topic=topics, warnings=warnings)


@st.cache_resource(show_spinner=False)
def get_assistant(api_key: str) -> StudyAssistant:
    return StudyAssistant(api_key)


# ---------------------------------------------------------------------------
# Study guide GUI (called from main.py)
# ---------------------------------------------------------------------------
QUESTION_TYPES = ["Multiple choice", "True/False", "Short answer", "Conceptual / essay", "Mixed"]


def study_page() -> None:
    st.title("📚 AI Study Assistant")
    st.markdown("Upload a lecture PDF and get a summary, questions and answers, or both. "
                "Text, tables, images, and diagrams are all read automatically.")

    with st.sidebar:
        st.header("Options")
        task_map = {"Summary & Q&A": "both", "Summary only": "summary", "Q&A only": "qa"}
        task_type = task_map[st.selectbox("What do you want?", list(task_map.keys()))]
        num_questions: Optional[int] = None
        question_type: Optional[str] = None
        if task_type in ("qa", "both"):
            num_questions = int(st.number_input("Number of questions", min_value=1, max_value=30, value=5))
            chosen = st.multiselect("Question types", QUESTION_TYPES, default=[QUESTION_TYPES[0]])
            question_type = ", ".join(chosen) if chosen else None

    uploaded_file = st.file_uploader("Upload your lecture PDF", type=["pdf"])
    topics_input = st.text_input(
        "Topic or chapter (optional)",
        placeholder="e.g., Neural Networks. Leave empty to cover the whole PDF.",
    )

    if st.button("🚀 Generate", type="primary"):
        api_key = get_api_key()
        if not uploaded_file:
            st.error("Please upload a PDF.")
        elif uploaded_file.size > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"This file is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller PDF.")
        elif not api_key or api_key.startswith("AIzaSy..."):
            st.error("The service is not configured yet. Please contact the administrator.")
        else:
            CACHE_ROOT.mkdir(parents=True, exist_ok=True)
            temp_pdf_path: Optional[str] = None
            status = st.empty()
            live = st.empty()
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    temp_pdf_path = tmp.name

                with st.spinner("Working on it. A new PDF with many images can take a few minutes."):
                    result = get_assistant(api_key).run(
                        pdf_path=temp_pdf_path,
                        topics=topics_input,
                        task_type=task_type,
                        num_questions=num_questions,
                        question_type=question_type,
                        on_token=make_throttled(live),
                        on_progress=lambda message: status.info(message),
                    )
                st.session_state["result"] = result
            except Exception as exc:
                st.session_state.pop("result", None)
                trace("ERROR", repr(exc))
                st.error(friendly_error(exc))
            finally:
                status.empty()
                live.empty()
                if temp_pdf_path:
                    try:
                        os.remove(temp_pdf_path)
                    except OSError:
                        pass

    result: Optional[StudyResult] = st.session_state.get("result")
    if result:
        if result.topic:
            st.caption(f"Focused on: {result.topic}")
        for w in result.warnings:
            st.warning(w)
        st.markdown("---")
        st.markdown(result.text)
        st.download_button("⬇️ Download as Markdown", result.text, file_name="study_guide.md")