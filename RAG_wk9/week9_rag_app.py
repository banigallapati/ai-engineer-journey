"""Week 9 — RAG pipeline end-to-end (retrieve -> rerank -> generate).

Starter for the Week 9 practice spec (`week9-practice-rag-pipeline.md`).
Run it, read the stages it prints, then make it yours.

Pipeline, in order:
  1. Corpus: the same documents as Weeks 7-8 (heading sections + starter
     docstrings), collected by the same collector. Copy them into this
     folder (RAG_wk9/) and replace `ai-engineer-learning-schedule.md`
     with the refreshed copy. Do not put spec .md files in this folder.
     Test-questions sections are excluded from the corpus (Week 10
     Step 2 fix 4, Dec 6): they restate the practice questions and
     confuse the reranker. The .py test_* docstrings are real sources
     and stay.
  2. Chunking: sentence-window, reused from Week 8 — 2 sentences embedded
     per chunk, each carrying its +/-2-sentence window for the generator.
     Framework splitters (Week 10 Step 2 fix 6, Dec 10): --framework
     cuts the same corpus with LangChain's MarkdownHeaderTextSplitter
     + LlamaIndex's SentenceWindowNodeParser instead — 1 sentence per
     node, +/-3-sentence window, ~2x as many units — into a
     separate collection (notes_window_mpnet_fw), for a head-to-head
     comparison. The .py docstring harvest has no framework equivalent
     and stays custom in both paths.
     Semantic boundaries (Week 11 carryover 1, Dec 12): --semantic
     groups the same sentences by embedding similarity — split where
     neighboring sentences fall below 0.119 (p10 of the corpus
     distribution, measured Dec 12) — into topic-sized chunks in
     their own collection (notes_semantic_mpnet), window_text = the
     chunk itself, capped merging skipped (it would re-add the text
     the boundary excluded).
  3. Dense retrieval: Chroma + mpnet, cosine, embeddings passed explicitly.
  4. Hybrid retrieval: dense (k=10) + BM25 (k=10), fused by
     EnsembleRetriever with reciprocal rank fusion, weights 0.6 / 0.4.
  5. Rerank: cross-encoder (ms-marco-MiniLM-L-6-v2), fetch ~20, keep top 3.
     Dedupe (Week 10 Step 2 fix 1, Dec 6): exact-duplicate window chunks
     are dropped before reranking — the ensemble fuses dense + BM25
     without deduping, so one chunk can take two fused slots. Dedupe
     lives ONLY before the reranker (Dec 6, his call): deduping the
     top-3 could only shrink the generator's evidence, while deduping
     the candidates lets the reranker fill all three slots with
     distinct chunks. Different windows of the same section are NOT
     collapsed; that is auto-merging's job (Step 2 fix 2).
     Rerank on the window text (Week 10 Step 2 fix, Dec 6): the reranker
     scores the 6-sentence window the generator sees, not the 2-sentence
     chunk — the Q6 diagnostic showed the reranker passing over a window
     whose thin text didn't look like an answer while its window held
     the verdict.
     Capped auto-merging (Week 10 Step 2 fix 2, Dec 6): each candidate
     is expanded toward its parent section (max ~400 tokens) before
     reranking, so the reranker scores — and the generator sees — a
     passage that can contain the answer the 2-sentence chunk missed
     (Q4's tool list, Q10's Week 7 verdict). Literal parent sections
     are too long for the cross-encoder (Phase 1 ~1,108 tokens,
     Phase 2 ~2,090 vs a ~495-token budget).
  6. Generate: Claude, with the top-3 windows as context. Every factual
     claim cites the chunk it came from; if the chunks don't contain the
     answer, the model must say so instead of answering from memory.
     Abstention calibration (Week 10 Step 2 fix 3, Dec 6): answer ONLY
     from passages that actually state the asked-for fact — a passage
     that merely mentions a keyword does not count — and a one-line
     description counts as an answer (Q4's module docstring lists each
     tool in one line; that IS the answer, not too-thin evidence).

Usage:
  python week9_rag_app.py --question 3
  python week9_rag_app.py --question 11 --show-retrieval
  python week9_rag_app.py --list
  python week9_rag_app.py --question 1 --rebuild   # rebuild the Chroma collection
  python week9_rag_app.py --question 1 --framework --rebuild  # framework splitters (Step 2 fix 6)
  python week9_rag_app.py --question 1 --semantic --rebuild   # semantic boundaries (Week 11 carryover 1)
  python week9_rag_app.py --question 1 --semantic --merge     # semantic boundaries + capped merging
  python week9_rag_app.py --question 1 --merge                # merging before reranking (pre-Dec 13 default)

Install (fresh environment only):
  pip install langchain langchain-anthropic langchain-community \\
      langchain-chroma langchain-huggingface sentence-transformers \\
      rank-bm25 chromadb python-dotenv
  # Framework splitters only (Step 2 fix 6):
  pip install llama-index-core langchain-text-splitters
  python -c "import nltk; nltk.download('punkt_tab'); nltk.download('stopwords')"
  ANTHROPIC_API_KEY goes in .env (or the environment) — never in code.

Notes on imports: LangChain 1.x moved the classic retrievers under
`langchain_classic`; the try/except below tries the `langchain.*` paths
first and falls back to `langchain_classic.*`. If an import fails, check
the installed version against the API reference pages in the spec.
"""

import argparse
import ast
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- LangChain pieces (see module docstring for the 1.x import note) ---
try:
    from langchain.retrievers import ContextualCompressionRetriever, EnsembleRetriever
    from langchain.retrievers.document_compressors import CrossEncoderReranker
except ImportError:  # LangChain 1.x: classic retrievers live under langchain_classic
    from langchain_classic.retrievers import (
        ContextualCompressionRetriever,
        EnsembleRetriever,
    )
    from langchain_classic.retrievers.document_compressors import CrossEncoderReranker

from langchain_anthropic import ChatAnthropic
from langchain_chroma import Chroma
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever

import chromadb
from sentence_transformers import SentenceTransformer

# --- Settings (the measured Week 8 choices; change deliberately, not by accident) ---
DOCS_DIR = Path("docs")  # corpus lives in RAG_wk9/docs/ (keeps the
# script itself and chroma_db out of the scanned folder)
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "notes_window_mpnet_wk9"
COLLECTION_NAME_FW = "notes_window_mpnet_fw"  # framework splitters (Week 10 Step 2 fix 6): a separate collection so the two chunkings never mix
COLLECTION_NAME_SEM = "notes_semantic_mpnet"  # semantic boundaries (Week 11 carryover 1): separate collection, same reason
MODEL_NAME = "all-mpnet-base-v2"  # embeddings for the dense side
EXPECTED_DIM = 768
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GEN_MODEL = "claude-sonnet-5-5"
GEN_INPUT_PRICE_PER_MTOK = 2.0   # $/MTok, verified Oct 23, 2026
GEN_OUTPUT_PRICE_PER_MTOK = 10.0  # $/MTok, verified Oct 23, 2026

DENSE_K = 10
BM25_K = 10
HYBRID_WEIGHTS = [0.6, 0.4]  # dense, BM25 — a starting point, see the spec's stretch
RERANK_TOP_N = 3

NOT_IN_DOCS = "Not in the docs."

# The same 10 questions as Week 8, worded identically, plus the new Q11.
QUESTIONS = [
    "How does the ReAct loop handle a failed tool call?",
    "What is the code-gate and where is it used?",
    "Why did the model refuse with a reasoning_extraction error?",
    "What tools does the Week 4 starter have, and what does each do?",
    "How is cost logged per call, and what are the model prices?",
    "What did the Week 3 routing experiment conclude, and why?",
    "How do you handle a model returning an empty response in the ReAct loop?",
    "What is the static/dynamic split, and which tools cover the dynamic side?",
    "Why was the Week 3 evaluator-optimizer's success check not met?",
    "What are the three embedding models compared in Week 7, and which won overall?",
    "What RAGAS scores did the pipeline get, and which metric was lowest?",
]

# --- Corpus collection (unchanged from Week 7 / Week 8) ---
EXCLUDE_DIRS = {".git", "__pycache__", "chroma_db", ".venv", "venv", "node_modules"}
# Week 10 Step 2 fix 4 (Dec 6): sections that list the practice test
# questions restate the questions and confuse the reranker — the Week 7
# "Test queries" chunk hit rerank #1 on Q1-Q4 in every run. Keep them
# out of the corpus. Title-prefix match, .md sections only: the .py
# test_* docstrings (test_routes, test_tools) are real sources and stay.
EXCLUDE_SECTION_TITLES = ("test questions", "test queries")


def _py_docs(docs_dir: Path):
    """Starter docstrings (module + function/class) — no framework
    equivalent exists, so both the hand-rolled and framework
    collectors use this. Returns [{id, title, text, source}]."""
    docs = []
    py_files = sorted(
        p for p in docs_dir.rglob("*.py")
        if not any(part in EXCLUDE_DIRS for part in p.parts)
    )
    for path in py_files:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        found = []
        module_doc = ast.get_docstring(tree)
        if module_doc:
            found.append((f"{path.stem} (module)", module_doc))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                doc = ast.get_docstring(node)
                if doc:
                    found.append((f"{path.stem}::{node.name}", doc))
        for i, (title, body) in enumerate(found):
            if len(body) < 50:
                continue
            docs.append({
                "id": f"{path}::py{i}::{title[:40]}",
                "title": title,
                "text": f"{title}\n{body}",
                "source": str(path),
            })
    return docs


def collect_docs(docs_dir: Path):
    """Heading sections + starter docstrings. Returns [{id, title, text, source}]."""
    docs = []
    excluded = []
    md_files = sorted(
        p for p in docs_dir.rglob("*.md")
        if not any(part in EXCLUDE_DIRS for part in p.parts)
    )
    for path in md_files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        current_title, current_lines = None, []
        sections = []
        for line in text.splitlines():
            if line.startswith("## ") or line.startswith("### "):
                if current_title is not None:
                    sections.append((current_title, "\n".join(current_lines).strip()))
                current_title = line.lstrip("# ").strip()
                current_lines = []
            elif current_title is not None:
                current_lines.append(line)
        if current_title is not None:
            sections.append((current_title, "\n".join(current_lines).strip()))
        for i, (title, body) in enumerate(sections):
            if len(body) < 50:  # tiny section: skip, don't pad the corpus with stubs
                continue
            if title.lower().startswith(EXCLUDE_SECTION_TITLES):
                excluded.append(f"{path.name}: {title}")
                continue
            docs.append({
                "id": f"{path}::{i}::{title[:40]}",
                "title": title,
                "text": f"{title}\n{body}",
                "source": str(path),
            })
    if excluded:
        print(f"Excluded {len(excluded)} test-questions section(s) from the corpus: "
              f"{'; '.join(excluded)}")
    docs.extend(_py_docs(docs_dir))
    return docs


# --- Framework splitters (Week 10 Step 2 fix 6, Dec 10) ---
# The same corpus cut with the standard tools instead of the
# hand-rolled collector/chunker, for a head-to-head comparison:
# heading split -> LangChain MarkdownHeaderTextSplitter; sentence
# windows -> LlamaIndex SentenceWindowNodeParser. Verified Dec 10
# against the real libraries: the framework cuts 1 sentence per
# node (vs our 2) with a +/-3-sentence window (vs our +/-2), so a
# prose section yields ~2x as many retrieval units with a
# comparable window size (mean ~771 chars vs ~715). The .py
# docstring harvest has no framework equivalent and stays custom
# (shared _py_docs above). The framework path produces the SAME
# chunk-dict shape as the hand-rolled one, so build_collection /
# build_pipeline / run_question work unchanged; only the collection
# name differs (COLLECTION_NAME_FW). Install: pip install
# llama-index-core langchain-text-splitters, then download the NLTK
# data the sentence parser needs (it auto-downloads on first use,
# but say it explicitly): python -c "import nltk;
# nltk.download('punkt_tab'); nltk.download('stopwords')".
FW_WINDOW_SIZE = 3  # sentences on each side of the node (framework default)
FW_MAX_CHUNK_CHARS = 450  # same hard-split as the hand-rolled chunker


def collect_docs_fw(docs_dir: Path):
    """Framework heading split for .md + the shared .py harvest.
    Returns [{id, title, text, source}] in the same shape as
    collect_docs, so the rest of the pipeline is unchanged.
    Differences from the hand-rolled collector (verified Dec 10):
    the splitter keeps the header hierarchy in metadata and strips
    headers from the content (the title is prepended back); content
    before the first ## heading becomes an H1-only doc and is
    skipped, matching the hand-rolled rule that only ## / ### open
    a section."""
    from langchain_text_splitters import MarkdownHeaderTextSplitter
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[
        ("#", "Header 1"), ("##", "Header 2"), ("###", "Header 3")])
    docs = []
    excluded = []
    md_files = sorted(
        p for p in docs_dir.rglob("*.md")
        if not any(part in EXCLUDE_DIRS for part in p.parts)
    )
    for path in md_files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        for i, split in enumerate(splitter.split_text(text)):
            title = split.metadata.get("Header 3") or split.metadata.get("Header 2")
            if title is None:
                continue  # H1-only intro: the hand-rolled collector skips it too
            body = split.page_content.strip()
            if len(body) < 50:
                continue
            if title.lower().startswith(EXCLUDE_SECTION_TITLES):
                excluded.append(f"{path.name}: {title}")
                continue
            docs.append({
                "id": f"{path}::{i}::{title[:40]}",
                "title": title,
                "text": f"{title}\n{body}",
                "source": str(path),
            })
    if excluded:
        print(f"Excluded {len(excluded)} test-questions section(s) from the corpus: "
              f"{'; '.join(excluded)}")
    docs.extend(_py_docs(docs_dir))
    return docs


def framework_window_chunks(doc, window_size=FW_WINDOW_SIZE):
    """Sentence-window chunks via LlamaIndex's SentenceWindowNodeParser.
    1 sentence per node (vs 2 in the hand-rolled chunker), window of
    +/-window_size sentences in metadata. Returns chunk dicts in the
    same shape as sentence_window_chunks, so the pipeline is
    unchanged. Node texts over FW_MAX_CHUNK_CHARS are hard-split the
    same way the hand-rolled chunker splits long sentences, so no
    chunk can trip the token gate. Imports are lazy: the app works
    without llama-index installed unless this is called."""
    from llama_index.core import Document as LIDocument
    from llama_index.core.node_parser import SentenceWindowNodeParser
    parser = SentenceWindowNodeParser.from_defaults(
        window_size=window_size,
        window_metadata_key="window",
        original_text_metadata_key="original_sentence",
    )
    li_doc = LIDocument(text=doc["text"],
                        metadata={"source": doc["source"], "title": doc["title"]})
    chunks = []
    for j, node in enumerate(parser.get_nodes_from_documents([li_doc])):
        window_text = node.metadata.get("window", node.text)
        text = node.text
        parts = [text[i:i + FW_MAX_CHUNK_CHARS]
                 for i in range(0, len(text), FW_MAX_CHUNK_CHARS)] or [text]
        for k, part in enumerate(parts):
            chunks.append({
                "id": f"{doc['id']}::fw{j}" + (f".{k}" if len(parts) > 1 else ""),
                "title": doc["title"],
                "text": part,
                "source": doc["source"],
                "strategy": "window-fw",
                "parent": doc["id"],
                "window_text": window_text,
            })
    return chunks


# --- Sentence-window chunking (unchanged from Week 8) ---
WINDOW_SENTENCES = 2   # sentences embedded per chunk
WINDOW_CONTEXT = 2     # sentences of context on each side when a chunk hits


def split_sentences(text):
    """Plain sentence split on . ! ? followed by a space or end of text."""
    parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    return [p.strip() for p in parts if len(p.strip()) > 20]


def sentence_window_chunks(doc, window=WINDOW_SENTENCES, context=WINDOW_CONTEXT):
    """2-sentence retrieval chunks, each carrying its +/-2-sentence window."""
    sentences = split_sentences(doc["text"])
    # A single sentence longer than ~450 chars is hard-split first, so no
    # 2-sentence chunk can trip the token gate.
    expanded = []
    for sentence in sentences:
        while len(sentence) > 450:
            expanded.append(sentence[:450])
            sentence = sentence[450:]
        if len(sentence.strip()) >= 20:
            expanded.append(sentence)
        elif expanded:  # a short tail joins the previous sentence, never stands alone
            expanded[-1] += " " + sentence.strip()
    sentences = expanded
    chunks = []
    for i in range(0, len(sentences), window):
        group = sentences[i:i + window]
        lo, hi = max(0, i - context), min(len(sentences), i + window + context)
        chunks.append({
            "id": f"{doc['id']}::win{i // window}",
            "title": doc["title"],
            "text": " ".join(group),
            "source": doc["source"],
            "strategy": "window",
            "parent": doc["id"],
            "window_text": " ".join(sentences[lo:hi]),
        })
    return chunks


# --- Semantic chunking: embedding-based boundaries (Week 11 carryover 1) ---
SEMANTIC_THRESHOLD = 0.119  # p10 of the adjacent-sentence similarity
# distribution over the corpus (99 docs, 524 sentences, 425 pairs; mean
# sim 0.306, median 0.283 — measured Dec 12, 2026 with
# diag_sentence_similarities.py). A boundary wherever neighboring
# sentences fall below it. Chosen from the distribution, not guessed;
# his call Dec 12 (p10 over p15, merging skipped for the semantic run).
SEMANTIC_MIN_CHARS = 100    # chunks smaller than this merge into a neighbor


def semantic_chunks(doc, model, threshold=SEMANTIC_THRESHOLD):
    """Topic-sized chunks: split where adjacent-sentence similarity drops.

    Same sentences as the hand-rolled chunker (split_sentences); only the
    grouping differs. Raw split at the threshold, tiny chunks merge into
    a neighbor, then any chunk over the token gate splits at its weakest
    internal boundary, recursively — one schedule section runs 34
    sentences with no weak boundary, so the max-split is not optional.
    window_text is the chunk itself: the chunk is the topic unit, and the
    semantic run skips capped merging, which would re-add the text the
    boundary excluded. Needs the embedding model (the other chunkers
    don't), so callers load it before chunking.
    """
    sentences = split_sentences(doc["text"])
    if not sentences:
        return []
    if len(sentences) > 1:
        emb = model.encode(sentences, normalize_embeddings=True)
        sims = (emb[:-1] * emb[1:]).sum(axis=1).tolist()
    else:
        sims = []

    # Raw split: a boundary wherever similarity falls below the threshold.
    groups, start = [], 0
    for i, sim in enumerate(sims):
        if sim < threshold:
            groups.append((start, i + 1))
            start = i + 1
    groups.append((start, len(sentences)))

    def group_chars(group):
        return len(" ".join(sentences[group[0]:group[1]]))

    # Tiny chunks merge into the next chunk (a fragment usually
    # introduces what follows); a tiny last chunk merges into the previous.
    merged = []
    for group in groups:
        if merged and group_chars(merged[-1]) < SEMANTIC_MIN_CHARS:
            merged[-1] = (merged[-1][0], group[1])
        else:
            merged.append(group)
    if len(merged) > 1 and group_chars(merged[-1]) < SEMANTIC_MIN_CHARS:
        merged[-2] = (merged[-2][0], merged[-1][1])
        merged.pop()
    groups = merged

    def split_to_gate(group):
        """Chunk texts for one group, split at weakest internal boundaries
        until every piece fits the token gate."""
        start, end = group
        text = " ".join(sentences[start:end])
        if token_count(model, text) <= model.max_seq_length:
            return [text]
        if end - start == 1:
            # One sentence over the gate (none in this corpus, measured
            # Dec 12): hard-split by characters, like the hand-rolled
            # chunker's long-sentence handling.
            pieces, rest = [], text
            while rest:
                piece = rest[:1400]
                while (len(piece) > 100
                       and token_count(model, piece) > model.max_seq_length):
                    piece = piece[:len(piece) // 2]
                pieces.append(piece)
                rest = rest[len(piece):]
            return pieces
        weakest = min(range(start, end - 1), key=lambda i: sims[i])
        return (split_to_gate((start, weakest + 1))
                + split_to_gate((weakest + 1, end)))

    chunks = []
    for group in groups:
        for text in split_to_gate(group):
            chunks.append({
                "id": f"{doc['id']}::sem{len(chunks)}",
                "title": doc["title"],
                "text": text,
                "source": doc["source"],
                "strategy": "semantic",
                "parent": doc["id"],
                "window_text": text,
            })
    return chunks


# --- Embeddings: one model load, used for the gate, the index, and queries ---
class SentenceTransformerEmbeddings(Embeddings):
    """LangChain embedding wrapper around an already-loaded SentenceTransformer.

    One load serves everything: the token gate below, the Chroma index, and
    query embedding. Embeddings stay explicit (model chosen here, normalized
    like Weeks 7-8) — nothing is left to a framework default.
    """

    def __init__(self, model):
        self.model = model

    def embed_documents(self, texts):
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text):
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()


def token_count(model, text):
    """Tokens for one text, using the model's own tokenizer."""
    return len(model.tokenizer(text, add_special_tokens=True)["input_ids"])


def build_collection(model, chunks, rebuild=False, collection_name=COLLECTION_NAME):
    """Embed the window chunks into their own collection, with the code-gate.
    `collection_name` is COLLECTION_NAME_FW for the framework-splitter
    run, so the two chunkings never mix in one collection."""
    max_len = model.max_seq_length  # 384 for mpnet — read from the model, not assumed
    for c in chunks:
        n_tokens = token_count(model, c["text"])
        assert n_tokens <= max_len, (
            f"[{collection_name}] chunk over the limit: {n_tokens} tokens "
            f"(max {max_len}) in '{c['title']}' ({c['source']}). "
            f"Shorten it — do not raise the limit."
        )
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    if rebuild:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass  # nothing to delete on the first build
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},  # explicit: do not rely on the default
    )
    if collection.count() > 0 and not rebuild:
        print(f"{collection_name}: reusing {collection.count()} chunks "
              f"({EXPECTED_DIM}-dim, cosine, persistent)")
        return collection, client
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True).tolist()
    assert all(len(e) == EXPECTED_DIM for e in embeddings), (
        f"[{collection_name}] dimension mismatch: expected {EXPECTED_DIM}"
    )
    assert len(embeddings) == len(chunks)
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"title": c["title"], "source": c["source"],
                    "strategy": c["strategy"],
                    "window_text": c.get("window_text", "")} for c in chunks],
    )
    print(f"{collection_name}: {collection.count()} chunks "
          f"({EXPECTED_DIM}-dim, cosine, persistent)")
    return collection, client


# --- Dedupe (Week 10 Step 2 fix 1, Dec 6) ---
# The EnsembleRetriever fuses the dense top-10 and the BM25 top-10 by
# reciprocal rank fusion and does NOT dedupe across its sub-retrievers:
# the same window chunk can occupy two fused slots (Week 9: the
# week5_react_starter module docstring twice in Q1's hybrid top-10,
# the routing module four times in Q6's). The reranker then spends
# candidates on copies, and the top-3 can hold the same chunk twice
# (Q11's Phase 2 took two of three slots).
def chunk_key(doc):
    """Stable identity of one window chunk: (source file, section, text).

    The chunk id itself cannot be the key: the dense side does not carry
    it in its metadata (Chroma stores only title/source/strategy/
    window_text), while the BM25 side does — so an id-based key would
    never match a dense copy against a BM25 copy. The (source, title,
    text) triple is the chunk's identity in practice: two windows of
    one section have different text, and the same window from both
    sides has identical text. (Two windows with identical text would
    also collapse — but they carry the same words, so nothing is lost.)
    """
    md = doc.metadata or {}
    return (md.get("source", ""), md.get("title", ""), doc.page_content)


def dedupe_docs(docs):
    """Drop exact-duplicate chunks, keeping the first (best-ranked) copy."""
    seen = set()
    out = []
    for d in docs:
        key = chunk_key(d)
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    return out


class DedupRetriever(BaseRetriever):
    """Wrap a retriever and drop duplicate chunks from its results, so
    the next stage (here, the cross-encoder reranker) sees distinct
    chunks and no fused slot is wasted on a copy. The wrapped retriever
    is a field, the same pattern ContextualCompressionRetriever uses
    for its base_retriever."""

    retriever: BaseRetriever

    def _get_relevant_documents(self, query, *, run_manager=None):
        return dedupe_docs(self.retriever.invoke(query))

    async def _aget_relevant_documents(self, query, *, run_manager=None):
        return self._get_relevant_documents(query, run_manager=run_manager)


# --- Rerank on the window text (Week 10 Step 2 fix, Dec 6) ---
# The Q6 diagnostic showed the reranker scoring the 2-sentence chunk
# while the generator sees the 6-sentence window: the rank-12 Phase 1
# window's thin text didn't look like an answer, so code stayed in the
# top-3, even though its window contains the verdict. This wrapper
# scores the window the generator actually sees — ~100-150 tokens,
# well inside the cross-encoder's 512-token limit (unlike parent
# sections: Phase 1 is ~1,108 tokens, so literal auto-merging would
# overflow it; see the Week 10 spec's token-limit check).
class WindowReranker(BaseDocumentCompressor):
    """Wrap a reranker so it scores each candidate's window text.

    Returns the ORIGINAL chunk documents (not the window copies), so
    the pipeline's contract is unchanged: expansion to windows still
    happens in expand_to_windows at generation time. A doc with no
    window_text falls back to its own text."""

    reranker: BaseDocumentCompressor

    def _window_docs(self, documents):
        """(original, window-copy) pairs, in input order. Metadata is
        copied, so the inner reranker cannot mutate the originals
        through a shared dict."""
        pairs = []
        for d in documents:
            md = dict(d.metadata or {})
            window = md.get("window_text") or d.page_content
            pairs.append((d, Document(page_content=window, metadata=md)))
        return pairs

    def _map_back(self, pairs, ranked):
        """Map reranked window-docs back to their originals. Match by
        object identity first; fall back to (text, source, title) in
        case the inner reranker returns copies; keep an unmatched doc
        as-is rather than dropping it."""
        by_id = {id(w): orig for orig, w in pairs}
        by_key = {
            (w.page_content, (w.metadata or {}).get("source", ""),
             (w.metadata or {}).get("title", "")): orig
            for orig, w in pairs
        }
        out = []
        for w in ranked:
            orig = by_id.get(id(w))
            if orig is None:
                orig = by_key.get((w.page_content,
                                   (w.metadata or {}).get("source", ""),
                                   (w.metadata or {}).get("title", "")))
            out.append(orig if orig is not None else w)
        return out

    def compress_documents(self, documents, query, callbacks=None):
        pairs = self._window_docs(documents)
        ranked = self.reranker.compress_documents(
            [w for _, w in pairs], query, callbacks=callbacks)
        return self._map_back(pairs, ranked)

    async def acompress_documents(self, documents, query, callbacks=None):
        pairs = self._window_docs(documents)
        ranked = await self.reranker.acompress_documents(
            [w for _, w in pairs], query, callbacks=callbacks)
        return self._map_back(pairs, ranked)


# --- Capped auto-merging (Week 10 Step 2 fix 2, Dec 6) ---
# Q4 and Q10 are window failures: the right section is retrieved, but
# the wrong window reaches the generator (Q4's tool list sits later in
# the week4 module docstring than the retrieved opening window; Q10's
# Week 7 verdict sits in a different Phase 2 window than the one
# retrieved). Literal parent-section merging is too coarse — Phase 1
# is ~1,108 tokens, Phase 2 ~2,090, both over the cross-encoder's
# ~495-token passage budget (Dec 6 token-limit check). So each
# candidate is expanded toward its parent section but capped at
# ~400 tokens, and the expansion happens at candidate stage (before
# reranking): top-3-only merging could not fix Q6, whose verdict
# window sits at fused rank 12, outside the top-3.
# Late merging (Dec 13, merging-tradeoff carryover): merging before
# reranking confounds two effects — the generator sees more context
# (fixes Q4/Q10) but the reranker scores diluted text (breaks Q5/Q15,
# whose focused evidence drops out of the top-3). The before-placement
# was for Q6, which never moved in ten runs and was reclassified
# Dec 13 as a question/corpus artifact. merge="after" separates the
# effects: the reranker scores the sharp window text, then only the
# top-3 are expanded to capped spans for the generator.
MAX_MERGE_CHARS = 1600  # ~400 tokens at ~4 chars/token; leaves headroom under the ~495-token passage budget


def capped_section_window(section_text, title, chunk_text, max_chars=MAX_MERGE_CHARS):
    """A <=~400-token span of the parent section containing the chunk.

    Finds the chunk's position in the section (whitespace-normalized,
    so the sentence split can't hide it) and takes a window centered
    on it, clamped to the section bounds. The section title is
    prepended when the window doesn't start at the section start.
    Returns None when the chunk can't be located — the caller then
    leaves the document unchanged."""
    if not section_text or not chunk_text:
        return None
    norm = " ".join(section_text.split())
    anchor = " ".join(chunk_text.split())[:150]
    pos = norm.find(anchor) if anchor else -1
    if pos < 0:
        return None
    start = max(0, pos - max_chars // 2)
    end = min(len(norm), start + max_chars)
    start = max(0, end - max_chars)
    window = norm[start:end]
    if title and not window.startswith(title):
        window = title + " " + window
    return window


class MergeRetriever(BaseRetriever):
    """Expand each returned document toward its parent section (capped).

    Placement decides the semantics (see build_pipeline): wrapping the
    deduped ensemble merges before reranking, so the reranker scores
    the expanded passages; wrapping the compression retriever merges
    after reranking, so only the top-3 are expanded and the reranker
    scores the sharp window text. Either way both the page_content
    and the metadata window_text are replaced with the merged passage
    (expand_to_windows then yields the same text), and citations still
    name the chunk's source/title. A document whose section is
    unknown, or whose chunk can't be located in it, passes through
    unchanged."""

    retriever: BaseRetriever
    sections: dict = {}
    max_chars: int = MAX_MERGE_CHARS

    def _section_key(self, metadata):
        return f"{metadata.get('source', '')}||{metadata.get('title', '')}"

    def _merge(self, doc):
        md = dict(doc.metadata or {})
        section = self.sections.get(self._section_key(md))
        expanded = (capped_section_window(section, md.get("title", ""),
                                          doc.page_content, self.max_chars)
                    if section else None)
        if expanded is None:
            return doc
        new_md = dict(md)
        new_md["window_text"] = expanded
        return Document(page_content=expanded, metadata=new_md)

    def _get_relevant_documents(self, query, *, run_manager=None):
        docs = self.retriever.invoke(query)
        return [self._merge(d) for d in docs]

    async def _aget_relevant_documents(self, query, *, run_manager=None):
        return self._get_relevant_documents(query, run_manager=run_manager)


# --- Retrieval: hybrid (dense + BM25) -> cross-encoder rerank ---
def _section_map(docs):
    """source||title -> section text, for the merger. One entry per
    section; without docs the merger is a pass-through."""
    sections = {}
    for d in (docs or []):
        sections.setdefault(f"{d['source']}||{d['title']}", d["text"])
    return sections


def build_pipeline(model, chunks, client, weights, docs=None,
                   collection_name=COLLECTION_NAME, merge="after"):
    """Dense + BM25 fused by RRF, reranked by a cross-encoder. Returns the
    compression retriever (invoke it with the question) and the ensemble
    retriever (invoke it separately to see the pre-rerank ranking).
    The compression retriever sits on a DedupRetriever wrapper, so the
    reranker sees the ensemble's candidates with exact duplicates
    removed, and a MergeRetriever wrapper, so each candidate is expanded
    toward its parent section (capped at ~400 tokens) before reranking.
    The raw ensemble is still returned for Stage 1 logging.
    The reranker is wrapped in a WindowReranker, so it scores each
    candidate's window text — what the generator sees — instead of
    the 2-sentence chunk.
    `docs` is the collected corpus (for the section map the merger
    needs); without it the merger is a pass-through. `merge` selects
    the merging placement: "after" (the default since Dec 13) merges
    after reranking — the reranker scores window text, then the
    top-3 are expanded for the generator; True merges before
    reranking (the Dec 6 placement); False skips the merger
    entirely (the semantic run: merging would re-add the text the
    boundary excluded).
    `collection_name` MUST be the collection build_collection built.
    It was hardcoded to COLLECTION_NAME until Dec 12, 2026, which made
    the framework-splitters run read hand-rolled chunks on the dense
    side while BM25 read framework chunks — a mixed pipeline, so that
    run's 9/15 is not a clean measurement of the framework chunking."""
    embeddings = SentenceTransformerEmbeddings(model)
    vectorstore = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embeddings,
    )
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": DENSE_K})

    chunk_docs = [
        Document(
            page_content=c["text"],
            metadata={"id": c["id"], "title": c["title"], "source": c["source"],
                      "window_text": c.get("window_text", "")},
        )
        for c in chunks
    ]
    bm25_retriever = BM25Retriever.from_documents(chunk_docs, k=BM25_K)

    ensemble = EnsembleRetriever(retrievers=[dense_retriever, bm25_retriever],
                                 weights=weights)

    # Dedupe (Step 2 fix 1): the ensemble fuses dense + BM25 without
    # deduping, so the reranker must not see the same chunk twice.
    deduped_ensemble = DedupRetriever(retriever=ensemble)

    cross_encoder = HuggingFaceCrossEncoder(model_name=RERANKER_MODEL)
    reranker = CrossEncoderReranker(model=cross_encoder, top_n=RERANK_TOP_N)
    # Rerank on the window text (Step 2 fix, Dec 6): the reranker scores
    # what the generator sees, not the 2-sentence chunk.
    window_reranker = WindowReranker(reranker=reranker)
    # Capped auto-merging (Step 2 fix 2, Dec 6): expand each candidate
    # toward its parent section before reranking. merge="after"
    # (Dec 13) instead expands only the reranked top-3, so the
    # reranker scores undiluted window text. merge=False skips it
    # entirely (semantic run, Dec 12 — his call).
    if merge is True:
        base_retriever = MergeRetriever(retriever=deduped_ensemble,
                                        sections=_section_map(docs))
    else:
        base_retriever = deduped_ensemble
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=window_reranker,
        base_retriever=base_retriever,
    )
    if merge == "after":
        compression_retriever = MergeRetriever(
            retriever=compression_retriever, sections=_section_map(docs))
    return compression_retriever, ensemble


# --- Generation: answer from the retrieved windows, cited, or abstain ---
GENERATION_PROMPT = """Answer the question using ONLY the retrieved passages below. \
Each passage is labeled with its source file and section.

Rules:
- Answer ONLY from passages that actually state the fact the question
  asks for. A passage that merely mentions a keyword from the question
  without stating the answer does not count — ignore it, and do not
  build an answer out of tangential mentions.
- A short statement counts as an answer: a one-line description of
  each item is enough when the question asks what something is or
  what it does. Do not hold out for a long explanation.
- Every factual claim must cite the passage it came from, in the form \
[source: <file>, <section>]. A claim without a citation is a failure.
- If no passage states the answer, reply with exactly: \
"Not in the docs." Do not answer from memory, and do not guess.
- Keep the answer short: the cited facts, nothing extra.

Passages:
{passages}

Question: {question}

Answer:"""


def expand_to_windows(docs):
    """The generator sees the +/-2-sentence window, not just the 2-sentence
    chunk — the same context the Week 8 search printed. Citations still name
    the chunk's source file and section."""
    expanded = []
    for d in docs:
        window = d.metadata.get("window_text") or d.page_content
        expanded.append(Document(page_content=window, metadata=d.metadata))
    return expanded


def _citation_key(source, title):
    """Normalize a (source, title) pair for citation matching.

    Source reduces to its basename: the passage header shows the full
    path, but the generator often cites the bare filename — exact-path
    matching false-alarmed on those (baseline Q2/Q3/Q7/Q8, Dec 6).
    The title drops a leading "section:" — the passage header format
    "(source: ..., section: ...)" that the generator sometimes copies
    into the citation. A one-character filename slip still fails:
    the basenames differ (Week 9 Q8, the gate's first true positive).
    """
    title = title.strip()
    if title.lower().startswith("section:"):
        title = title[len("section:"):].strip()
    return (Path(source.strip()).name, title)


def check_citations(answer, retrieved_docs):
    """Code-gate for generation: every [source: ...] citation must name a
    chunk that was actually retrieved, matched on basename + title
    (see _citation_key). An answer with neither a citation nor
    the abstention fails the gate. Returns (passed, problems)."""
    if answer.strip() == NOT_IN_DOCS:
        return True, []
    # Split on the FIRST comma only: the file path never contains one,
    # but a section title can ("The build (~4 hrs, one loop — ...)").
    # The old pattern was greedy and split on the last comma, so a
    # title with commas failed the gate as a false alarm (Q3).
    cited = re.findall(r"\[source:\s*([^,\]]+),\s*([^\]]+)\]", answer)
    if not cited:
        return False, ["answer has no citation and is not an abstention"]
    retrieved = {_citation_key(d.metadata.get("source", ""),
                               d.metadata.get("title", ""))
                 for d in retrieved_docs}
    problems = []
    for source, title in cited:
        if _citation_key(source, title) not in retrieved:
            problems.append(f"citation to a chunk that was not retrieved: "
                            f"[{source.strip()}, {title.strip()}]")
    return (not problems), problems


def generation_cost(response):
    """Cost of one generation call, from the response's usage metadata."""
    usage = getattr(response, "usage_metadata", None) or {}
    if not usage and isinstance(getattr(response, "response_metadata", None), dict):
        usage = response.response_metadata.get("usage", {}) or {}
    in_tokens = usage.get("input_tokens", 0)
    out_tokens = usage.get("output_tokens", 0)
    cost = (in_tokens / 1_000_000 * GEN_INPUT_PRICE_PER_MTOK
            + out_tokens / 1_000_000 * GEN_OUTPUT_PRICE_PER_MTOK)
    return in_tokens, out_tokens, cost


def response_text(response):
    """Plain answer text from a ChatAnthropic response.

    Usually response.content is a string. But claude-sonnet-5-5 thinks
    adaptively by default, so a response can start with a thinking block
    — then content is a list of blocks and only the text blocks are the
    answer. Join those; ignore thinking blocks (and any other block)."""
    content = response.content
    if isinstance(content, str):
        return content.strip()
    parts = []
    for block in content:
        if isinstance(block, dict):
            if block.get("type") == "text":
                parts.append(block.get("text", ""))
        else:
            text = getattr(block, "text", None)
            if text:
                parts.append(text)
    return "\n".join(p for p in parts if p).strip()


def run_question(question, retriever, ensemble, llm, show_retrieval, log_path):
    """Run one question through the full pipeline; print and log each stage."""
    lines = [f"Question: {question}", ""]

    # Stage 1: hybrid retrieval on its own, so a right chunk's journey can
    # be traced — did hybrid surface it, or did the reranker promote it?
    hybrid_docs = ensemble.invoke(question)[:10]
    lines.append("Stage 1 — hybrid top-10 (dense + BM25 fused by RRF):")
    for rank, d in enumerate(hybrid_docs, start=1):
        lines.append(f"  {rank}. [{d.metadata.get('source')}] "
                     f"{d.metadata.get('title')}")
    lines.append("")

    # Stage 2: the same candidates, reranked (scored on window text —
    # what the generator sees — not the 2-sentence chunk).
    docs = retriever.invoke(question)
    lines.append(f"Stage 2 — reranked to top {len(docs)} (scored on window text):")
    for rank, d in enumerate(docs, start=1):
        lines.append(f"  {rank}. [{d.metadata.get('source')}] "
                     f"{d.metadata.get('title')}")
    lines.append("")

    # Stage 3: generate from the windows.
    expanded = expand_to_windows(docs)
    passages = "\n\n".join(
        f"[{i + 1}] (source: {d.metadata.get('source')}, "
        f"section: {d.metadata.get('title')})\n{d.page_content}"
        for i, d in enumerate(expanded)
    )
    prompt = GENERATION_PROMPT.format(passages=passages, question=question)
    response = llm.invoke(prompt)
    answer = response_text(response)
    in_tokens, out_tokens, cost = generation_cost(response)

    passed, problems = check_citations(answer, docs)
    lines.append(f"Stage 3 — answer (code-gate: {'PASS' if passed else 'FAIL'}):")
    if not passed:
        for p in problems:
            lines.append(f"  ! {p}")
    lines.append(answer)
    lines.append("")
    lines.append(f"Cost: {in_tokens} in / {out_tokens} out tokens, ${cost:.4f} "
                 f"({GEN_MODEL} @ ${GEN_INPUT_PRICE_PER_MTOK}/"
                 f"${GEN_OUTPUT_PRICE_PER_MTOK} per MTok)")

    text = "\n".join(lines)
    if show_retrieval:
        print(text)
    else:
        print(f"Answer (code-gate: {'PASS' if passed else 'FAIL'}):\n{answer}\n"
              f"Cost: ${cost:.4f}")
    log_path.write_text(text + "\n", encoding="utf-8")
    print(f"Log: {log_path}")
    return passed


def main():
    parser = argparse.ArgumentParser(description="Week 9 RAG app: retrieve, "
                                                 "rerank, generate with citations.")
    parser.add_argument("--question", type=int, choices=range(1, len(QUESTIONS) + 1),
                        help="question number to run (1-11)")
    parser.add_argument("--list", action="store_true", help="list the questions")
    parser.add_argument("--show-retrieval", action=argparse.BooleanOptionalAction,
                        default=True, help="print the retrieval stages (default: on)")
    parser.add_argument("--rebuild", action="store_true",
                        help="rebuild the Chroma collection from scratch")
    parser.add_argument("--weights", type=float, nargs=2, default=HYBRID_WEIGHTS,
                        metavar=("DENSE", "BM25"),
                        help="hybrid weights, dense then BM25 (default: 0.6 0.4)")
    chunking = parser.add_mutually_exclusive_group()
    chunking.add_argument("--framework", action="store_true",
                        help="cut the corpus with the framework splitters "
                             "(MarkdownHeaderTextSplitter + SentenceWindowNodeParser) "
                             "instead of the hand-rolled collector/chunker "
                             "(Week 10 Step 2 fix 6)")
    chunking.add_argument("--semantic", action="store_true",
                        help="cut the corpus at embedding-based boundaries "
                             "(adjacent-sentence similarity below 0.119, "
                             "p10 of the corpus distribution) instead of "
                             "fixed sentence windows; capped merging is "
                             "skipped unless --merge or --late-merge is given "
                             "(Week 11 carryover 1)")
    parser.add_argument("--merge", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="capped auto-merging placement. Default since "
                             "Dec 13: after reranking (late merging), "
                             "except with --semantic where it is off. "
                             "--merge selects the old before-reranking "
                             "placement; --no-merge forces it off.")
    parser.add_argument("--late-merge", action="store_true",
                        help="merge after reranking: the reranker scores "
                             "window text, then the top-3 are expanded "
                             "to capped spans for the generator. This is "
                             "the default since Dec 13 (merging-tradeoff "
                             "carryover); the flag stays for explicitness "
                             "and for --semantic, where merging is off "
                             "by default.")
    args = parser.parse_args()
    if args.late_merge and args.merge is False:
        parser.error("--late-merge and --no-merge contradict each other")

    # Merging default since Dec 13: after reranking, except semantic
    # (off, Dec 12). --merge selects before-reranking, --no-merge off,
    # --late-merge the after placement explicitly.
    if args.merge is not None and not args.late_merge:
        merge = args.merge
    elif args.semantic and not args.late_merge:
        merge = False
    else:
        merge = "after"

    if args.list:
        for i, q in enumerate(QUESTIONS, start=1):
            print(f"Q{i}. {q}")
        return

    if not args.question:
        parser.error("--question N is required (or --list to see the questions)")

    question = QUESTIONS[args.question - 1]

    # Step 0: corpus + chunks, then the collection (rebuilt on --rebuild).
    # The model loads first: the semantic chunker needs it to embed
    # sentences before it can find the boundaries.
    model = SentenceTransformer(MODEL_NAME)
    print(f"Loaded {MODEL_NAME} — max_seq_length={model.max_seq_length}")
    if args.framework:
        docs = collect_docs_fw(DOCS_DIR)
        print(f"Collected {len(docs)} documents from {DOCS_DIR} (framework splitters)")
        chunks = [c for d in docs for c in framework_window_chunks(d)]
        print(f"Framework sentence-window: {len(chunks)} chunks from {len(docs)} documents")
        collection_name = COLLECTION_NAME_FW
    elif args.semantic:
        docs = collect_docs(DOCS_DIR)
        print(f"Collected {len(docs)} documents from {DOCS_DIR} (semantic boundaries)")
        chunks = [c for d in docs for c in semantic_chunks(d, model)]
        print(f"Semantic: {len(chunks)} chunks from {len(docs)} documents "
              f"(threshold {SEMANTIC_THRESHOLD}, "
              f"merging {merge if merge == 'after' else 'on' if merge else 'skipped'})")
        collection_name = COLLECTION_NAME_SEM
    else:
        docs = collect_docs(DOCS_DIR)
        print(f"Collected {len(docs)} documents from {DOCS_DIR} "
              f"(target: 97, the Week 8 count — if this differs, check the folder)")
        chunks = [c for d in docs for c in sentence_window_chunks(d)]
        print(f"Sentence-window: {len(chunks)} chunks from {len(docs)} documents")
        collection_name = COLLECTION_NAME

    _, client = build_collection(model, chunks, rebuild=args.rebuild,
                                 collection_name=collection_name)

    # Steps 1-2: hybrid retrieval + rerank.
    retriever, ensemble = build_pipeline(model, chunks, client, weights=args.weights,
                                         docs=docs,
                                         collection_name=collection_name,
                                         merge=merge)

    # Step 3: generation (needs ANTHROPIC_API_KEY in .env or the environment).
    # No temperature/top_p/top_k: models released after Claude Opus 4.6
    # (including claude-sonnet-5-5) reject non-default sampling values —
    # Anthropic deprecated them, so the arguments are left out entirely
    # and determinism comes from the prompt, not the sampler.
    try:
        llm = ChatAnthropic(model=GEN_MODEL)
    except Exception as exc:
        print(f"Could not start {GEN_MODEL}: {exc}\n"
              f"Check ANTHROPIC_API_KEY in .env (never in code).")
        sys.exit(1)

    log_path = Path(f"rag_q{args.question}_log.txt")
    run_question(question, retriever, ensemble, llm, args.show_retrieval, log_path)


if __name__ == "__main__":
    main()
