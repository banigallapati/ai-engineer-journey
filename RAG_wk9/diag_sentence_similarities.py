"""Week 11 carryover 1, step 1: the adjacent-sentence similarity distribution.

Embedding-based chunk boundaries need a threshold: split where the cosine
similarity between neighboring sentences drops below X. X is not guessed —
this script measures the distribution over the real corpus first, and shows
what chunking each candidate threshold would produce. The threshold gets
picked from these numbers, together, before any chunker is built.

Run from RAG_wk9/ (the corpus is in docs/, same as the pipeline):
    python diag_sentence_similarities.py

Same sentences as the hand-rolled chunker (split_sentences), same embedding
model (all-mpnet-base-v2) — the only thing being measured is where the
boundaries would fall. Upload the full output.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

import week9_rag_app as wk9

CANDIDATE_PERCENTILES = [5, 10, 15, 20, 25]
PERCENTILES = [1, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 95, 99]
TOKEN_GATE = 384  # mpnet max_seq_length — chunks must fit (build_collection)


def simulate(sentences_per_doc, sims_per_doc, threshold):
    """Raw boundary split at `threshold`: a boundary wherever sim < threshold.

    No max/min-size adjustment — this previews the raw shape each candidate
    threshold produces. Returns (chunk_texts, sentences_per_chunk).
    """
    chunk_texts, sentences_per_chunk = [], []
    for sentences, sims in zip(sentences_per_doc, sims_per_doc):
        start = 0
        for i, sim in enumerate(sims):
            if sim < threshold:
                chunk_texts.append(" ".join(sentences[start:i + 1]))
                sentences_per_chunk.append(i + 1 - start)
                start = i + 1
        chunk_texts.append(" ".join(sentences[start:]))
        sentences_per_chunk.append(len(sentences) - start)
    return chunk_texts, sentences_per_chunk


def main():
    docs = wk9.collect_docs(wk9.DOCS_DIR)
    sentences_per_doc = [wk9.split_sentences(doc["text"]) for doc in docs]
    n_sentences = sum(len(s) for s in sentences_per_doc)
    window_chunks = sum(len(wk9.sentence_window_chunks(doc)) for doc in docs)
    print(f"Corpus: {len(docs)} docs, {n_sentences} sentences "
          f"(split_sentences, same as the hand-rolled chunker)")
    print(f"Current window chunking: {window_chunks} chunks (2 sentences each)")

    model = SentenceTransformer(wk9.MODEL_NAME)
    sims_per_doc = []
    for sentences in sentences_per_doc:
        if len(sentences) < 2:
            sims_per_doc.append(np.array([]))
            continue
        emb = model.encode(sentences, normalize_embeddings=True)
        sims_per_doc.append(np.sum(emb[:-1] * emb[1:], axis=1))

    all_sims = np.concatenate([s for s in sims_per_doc if len(s)])
    print(f"\nAdjacent-sentence similarities: {len(all_sims)} pairs")
    print(f"  mean {all_sims.mean():.3f}  std {all_sims.std():.3f}  "
          f"min {all_sims.min():.3f}  max {all_sims.max():.3f}")
    print("  percentiles:")
    for p in PERCENTILES:
        print(f"    p{p:<3} {np.percentile(all_sims, p):.3f}")

    print("\n  histogram (0.1 buckets):")
    edges = np.arange(-0.2, 1.05, 0.1)
    counts, _ = np.histogram(all_sims, bins=edges)
    for lo, count in zip(edges, counts):
        bar = "#" * int(60 * count / max(counts.max(), 1))
        print(f"    {lo:+.1f} to {lo + 0.1:+.1f}: {count:5d} {bar}")

    # The first sentence of each doc carries the section title — check
    # whether those pairs skew the distribution.
    first = np.array([s[0] for s in sims_per_doc if len(s)])
    rest = np.concatenate([s[1:] for s in sims_per_doc if len(s) > 1])
    print(f"\n  first-sentence pairs (title prefix): {len(first)} pairs, "
          f"mean {first.mean():.3f}, median {np.median(first):.3f}")
    print(f"  all other pairs:                     {len(rest)} pairs, "
          f"mean {rest.mean():.3f}, median {np.median(rest):.3f}")

    # What a boundary looks like: the weakest pairs in the corpus.
    pairs = []
    for doc, sentences, sims in zip(docs, sentences_per_doc, sims_per_doc):
        for i, sim in enumerate(sims):
            pairs.append((sim, doc["title"], sentences[i], sentences[i + 1]))
    pairs.sort(key=lambda p: p[0])
    print("\n  10 weakest pairs (what a boundary would cut between):")
    for sim, title, left, right in pairs[:10]:
        print(f"    sim {sim:+.3f}  [{title}]")
        print(f"      ...{left[-100:]}")
        print(f"      {right[:100]}...")

    # The chunking consequence of each candidate threshold.
    print("\n  chunking preview (raw split, no max/min adjustment):")
    print(f"    {'threshold':>10} {'chunks':>7} {'sent/chunk med':>15} "
          f"{'max':>5} {'chars med':>10} {'max':>7} "
          f">{TOKEN_GATE}tok {'<100ch tiny':>12}")
    for p in CANDIDATE_PERCENTILES:
        threshold = float(np.percentile(all_sims, p))
        chunk_texts, per_chunk = simulate(sentences_per_doc, sims_per_doc,
                                          threshold)
        chars = np.array([len(t) for t in chunk_texts])
        over = sum(1 for t in chunk_texts
                   if wk9.token_count(model, t) > TOKEN_GATE)
        tiny = int(np.sum(chars < 100))
        print(f"    p{p:<3} {threshold:>6.3f} {len(chunk_texts):>7} "
              f"{np.median(per_chunk):>15.1f} {max(per_chunk):>5} "
              f"{np.median(chars):>10.0f} {chars.max():>7} "
              f"{over:>7} {tiny:>12}")


if __name__ == "__main__":
    main()
