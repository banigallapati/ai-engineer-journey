"""One-off diagnostic: is the Q6 verdict chunk in the reranker's pool?

Run from RAG_wk9/:  python diag_q6_candidates.py

The question: Q6 asks what the Week 3 routing experiment concluded.
The answer lives in one bullet of the schedule doc's Phase 1 section
("routing lost to the single-prompt baseline on every meal"), in the
window chunk `...Phase 1...::win2`. The baseline log's Stage 1 prints
only the hybrid top-10 — and the verdict chunk is not in it (7 of 10
are routing-starter code). But the reranker sees ~20 candidates
(dense k=10 + BM25 k=10, fused), and ranks 11-20 are invisible in the
log. This prints the FULL candidate list, marking any chunk whose
text or window contains the verdict sentence.

What the answer means:
- Verdict chunk in the pool but not the top-3: the reranker saw it
  and passed over it (a reranking problem). Auto-merging at the
  candidate stage could help; top-3-only merging could not.
- Verdict chunk nowhere in the pool: a hybrid recall failure — neither
  dense nor BM25 surfaced it. Auto-merging cannot help Q6 as specified
  (it expands chunks that were retrieved); the fix would be recall-side.

No generation happens here, so no ANTHROPIC_API_KEY is needed.
"""

import sys
from pathlib import Path

sys.path.insert(0, ".")
import week9_rag_app as wk9  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

VERDICT = "routing lost"

docs = wk9.collect_docs(wk9.DOCS_DIR)
chunks = [c for d in docs for c in wk9.sentence_window_chunks(d)]
print(f"Collected {len(docs)} documents, {len(chunks)} chunks")

model = SentenceTransformer(wk9.MODEL_NAME)
_, client = wk9.build_collection(model, chunks, rebuild=False)
retriever, ensemble = wk9.build_pipeline(model, chunks, client,
                                         weights=wk9.HYBRID_WEIGHTS)

question = wk9.QUESTIONS[5]
print(f"\nQuestion: {question}\n")

cands = ensemble.invoke(question)
deduped = wk9.dedupe_docs(cands)
print(f"Ensemble returned {len(cands)} candidates "
      f"({len(deduped)} after exact-chunk dedupe — the list the "
      f"reranker actually sees):")
for rank, d in enumerate(cands, start=1):
    text = d.page_content
    window = d.metadata.get("window_text", "")
    mark = ""
    if VERDICT in text:
        mark = " <-- VERDICT IN CHUNK TEXT"
    elif VERDICT in window:
        mark = " <-- verdict in window only"
    print(f"  {rank}. [{d.metadata.get('source')}] "
          f"{d.metadata.get('title')}{mark}")

docs = retriever.invoke(question)
print(f"\nReranked top-{len(docs)}:")
for rank, d in enumerate(docs, start=1):
    print(f"  {rank}. [{d.metadata.get('source')}] "
          f"{d.metadata.get('title')}")
