"""Week 10 — RAGAS eval over the Week 9 pipeline (baseline).

Starter for the Week 10 practice spec (`week10-practice-ragas-evals.md`).
Step 1: run the Week 9 app unchanged over all 15 questions, collect
(question, retrieved top-3 windows, generated answer, ground truth)
per question, and score the set with the four RAGAS metrics
(faithfulness, answer relevancy, context precision, context recall).

The pipeline under test does not change here — this script imports the
Week 9 app and reuses its collector, chunker, collection, hybrid +
rerank retrieval, and generation (including the citation code-gate).
Only the corpus changed: Step 0 replaced `ai-engineer-learning-schedule.md`
in RAG_wk9/docs/ with the refreshed copy, so the collection is rebuilt
by default (see --rebuild). Step 2 fix 1 (dedupe, Dec 6) lives in the
Week 9 app and is picked up automatically: the ensemble is wrapped so
the reranker sees distinct chunks. The top-3 is NOT deduped again
(Dec 6, his call — deduping after the reranker could only shrink the
generator's evidence). The rerank-on-window fix (Dec 6, his call)
also lives in the Week 9 app (WindowReranker in build_pipeline) and
is picked up the same way: the reranker scores each candidate's
window text instead of the 2-sentence chunk. The abstention
calibration fix (Dec 6, his call) is a prompt change in the same
file (GENERATION_PROMPT): answer only from passages that actually
state the asked-for fact, and a one-line description counts as an
answer — picked up here automatically too. The question-restating
filter (Dec 6, his call) is also in the Week 9 app (collect_docs
excludes test-questions sections from the corpus); it changes the
corpus, so the re-run must rebuild the collection (--rebuild). The
capped auto-merging fix (Dec 6, his call) is also in the Week 9 app
(MergeRetriever in build_pipeline, fed the collected docs) and is
picked up the same way: each candidate is expanded toward its parent
section (max ~400 tokens) before reranking. It does not change the
corpus or the collection, so its re-run uses --no-rebuild.

Judge setup (per the deep dive — the one reference written with an
Anthropic judge):
  - Judge LLM: ChatAnthropic(claude-sonnet-5-5) via LangchainLLMWrapper
    with bypass_temperature=True. Current Claude models reject the
    temperature parameter — the Week 9 temperature lesson, recurring.
    max_tokens=4096 is set explicitly (the wrapper's 1024 default is
    too small for the judge's JSON outputs, and the model thinks
    adaptively by default, so thinking tokens eat the output budget).
    The wrapper also gets a custom is_finished_parser: RAGAS's default
    parser does not list Anthropic's "end_turn" among the finish
    reasons it accepts, so every Claude generation raised
    LLMDidNotFinishException at any max_tokens (Dec 6 — the real cause
    of the empty baseline; see _anthropic_is_finished).
  - Judge embeddings: LangchainEmbeddingsWrapper around a plain
    langchain-huggingface HuggingFaceEmbeddings (mpnet), falling back
    to the Week 9 SentenceTransformerEmbeddings wrapper around the
    already-loaded model if langchain-huggingface is not installed.
    (Dec 6: the modern RAGAS provider was tried and dropped — the
    factory returns a modern-interface object with no embed_query,
    which the legacy metrics need, and importing embedding_factory is
    itself deprecated in this RAGAS version. Same lesson as the
    metrics imports: the legacy evaluate() path needs legacy-shaped
    objects.)
  - Same-model caveat: the judge is the same model as the generator,
    so the Week 3 lesson applies — the judge shares the generator's
    blind spots. The report must note it; the optional second judge
    (--second-judge, Ollama qwen2:7b) is the mitigation (spec Step 1).
  - The legacy path is intentional: evaluate() only accepts the legacy
    `ragas.metrics` singletons (the modern collections classes inherit
    a different base class), and LangchainLLMWrapper's replacement
    (llm_factory) needs temperature/top_p stripped from the judge's
    model_args by hand. Their DeprecationWarnings are silenced at the
    top of this file, with the reasons recorded — migrating to the
    modern API is a separate step, not this fix.

Scoring path: the legacy evaluate() + EvaluationDataset + named-metric
API — the only path that produces the four-metrics-together diagnostic
table. The modern ragas.metrics.collections + .ascore() API is what the
current docs lead with; use it for extra metrics (AnswerCorrectness,
FactualCorrectness) later, not for this table.

Optional second judge (--second-judge): re-scores the same samples with
a local Ollama qwen2:7b judge — a different model family, weaker but
independent — and writes eval_baseline_qwen.csv, so the two judges'
aggregate scores can be compared side by side. Needs `ollama serve`
running and `ollama pull qwen2:7b` (Ollama was installed in Week 4 as
the fallback for hosted-model credit limits). qwen2:7b is the weaker
judge — expect noisier scores, possibly nan on samples it cannot judge;
disagreement with the Sonnet judge is the signal, not the qwen score
itself. The qwen run is local, so it costs nothing.

Usage (run from RAG_wk10/):
  python week10_ragas_eval.py                 # baseline: rebuild + 15 Qs + score
  python week10_ragas_eval.py --no-rebuild    # reuse the collection (corpus unchanged)
  python week10_ragas_eval.py --rescore eval_samples.json
                                              # score saved samples without re-running the pipeline
  python week10_ragas_eval.py --second-judge  # also re-score with the local Ollama qwen2:7b judge
  python week10_ragas_eval.py --rescore eval_samples.json --second-judge
  python week10_ragas_eval.py --rescore eval_samples.json --limit 1
                                              # smoke test: 1 question, 4 jobs, writes eval_smoke.csv
                                              # score saved samples with both judges
  python week10_ragas_eval.py --framework --rebuild
                                              # Step 2 fix 6 (framework splitters): cut the corpus
                                              # with MarkdownHeaderTextSplitter + LlamaIndex
                                              # SentenceWindowNodeParser, build a separate
                                              # collection, run all 15; outputs go to
                                              # eval_fw_samples.json / eval_fw.csv /
                                              # eval_fw_log.txt. --rebuild because the
                                              # chunking (and therefore the collection) is new.
                                              # Needs: pip install llama-index-core
                                              # langchain-text-splitters, plus NLTK data
  python week10_ragas_eval.py --semantic --rebuild
                                              # Week 11 carryover 1 (semantic boundaries): group
                                              # the same sentences by embedding similarity
                                              # (split below 0.119, p10 of the corpus
                                              # distribution), capped merging skipped,
                                              # separate collection, run all 15; outputs
                                              # go to eval_sem_samples.json / eval_sem.csv /
                                              # eval_sem_log.txt. --rebuild, same reason.
                                              # (punkt_tab, stopwords) — see week9_rag_app.py.
  python week10_ragas_eval.py --semantic --merge --no-rebuild
                                              # Semantic boundaries WITH capped merging
                                              # (Dec 12 follow-up: the no-merge run scored
                                              # hand 8/15; this isolates whether the loss
                                              # was the boundaries or the missing span).
                                              # Same collection, so --no-rebuild. Outputs
                                              # go to eval_semmerge_*.
  python week10_ragas_eval.py --late-merge --no-rebuild
                                              # Merging AFTER reranking (Dec 13,
                                              # merging-tradeoff carryover): reranker
                                              # scores window text, top-3 expanded for
                                              # the generator. Hand-rolled chunking,
                                              # same collection, --no-rebuild. Outputs
                                              # go to eval_latemerge_*.
  python week10_ragas_eval.py --no-rebuild --samples-out eval_dedupe_samples.json --scores-out eval_dedupe.csv --log-out eval_dedupe_log.txt
                                              # Step 2 fix 1 (dedupe): re-run the pipeline + scoring
                                              # with explicit outputs, so the baseline files are
                                              # left alone; --no-rebuild because the corpus is
                                              # unchanged since the baseline
  python week10_ragas_eval.py --no-rebuild --samples-out eval_window_samples.json --scores-out eval_window.csv --log-out eval_window_log.txt
                                              # Step 2 fix (rerank on window text): re-run the pipeline
                                              # + scoring with explicit outputs, so the baseline and
                                              # dedupe files are left alone
  python week10_ragas_eval.py --no-rebuild --samples-out eval_calib_samples.json --scores-out eval_calib.csv --log-out eval_calib_log.txt
                                              # Step 2 fix 3 (abstention calibration): re-run the
                                              # pipeline + scoring with explicit outputs, so the
                                              # baseline, dedupe and window files are left alone
  python week10_ragas_eval.py --rebuild --samples-out eval_filter_samples.json --scores-out eval_filter.csv --log-out eval_filter_log.txt
                                              # Step 2 fix 4 (question-restating filter): the corpus
                                              # changes (test-questions sections excluded), so the
                                              # collection must be rebuilt — use --rebuild, not
                                              # --no-rebuild, with explicit outputs
  python week10_ragas_eval.py --no-rebuild --samples-out eval_merge_samples.json --scores-out eval_merge.csv --log-out eval_merge_log.txt
                                              # Step 2 fix 2 (capped auto-merging): the corpus and
                                              # collection are unchanged (merging happens at
                                              # retrieval time), so --no-rebuild, with explicit
                                              # outputs

Outputs (in RAG_wk10/):
  eval_samples.json     — the 15 samples (question, contexts, answer, ground truth, gate, cost)
  eval_baseline.csv     — per-question scores + aggregates from evaluate()
  eval_baseline_log.txt — full stage detail per question
  eval_baseline_qwen.csv — per-question scores from the qwen2:7b judge (--second-judge only)

Install:
  pip install ragas langchain-huggingface
  (verify the deep dive's langchain-community==0.3.31 pin against your
  environment first — ragas imports a vertexai module later
  langchain-community releases removed. If `import ragas` fails, pin it.)
  ANTHROPIC_API_KEY goes in .env (or the environment) — never in code.
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# The legacy RAGAS path is intentional here, so its DeprecationWarnings are
# silenced rather than "fixed" by swapping imports (a swap would break it):
# - The `ragas.metrics` singletons (faithfulness, ...) are the only metrics
#   evaluate() accepts — the modern collections classes inherit a different
#   base class and evaluate() rejects them. Migrating means per-sample
#   .ascore() + a hand-built table, a separate step.
# - LangchainLLMWrapper is deprecated in favor of llm_factory, but the
#   modern path needs temperature/top_p stripped from the judge's model_args
#   by hand (no bypass_temperature equivalent) and instructor>=1.17 for
#   ThinkingBlock parsing — the deep dive's make_modern_judge_llm pattern.
#   Same migration as the metrics, not this fix.
warnings.filterwarnings(
    "ignore",
    message=r"LangchainLLMWrapper is deprecated.*",
    category=DeprecationWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"Importing .* from 'ragas\.metrics' is deprecated.*",
    category=DeprecationWarning,
)

# --- Locate the Week 9 app (one folder up, next to RAG_wk10/) ---
HERE = Path(__file__).resolve().parent
WK9_DIR = HERE.parent / "RAG_wk9"
sys.path.insert(0, str(WK9_DIR))
import week9_rag_app as wk9  # noqa: E402  (needs the sys.path line above)

# Point the Week 9 module at its own folders: this script runs from
# RAG_wk10/, so the module's relative paths ("docs", "./chroma_db")
# would resolve here instead of in RAG_wk9/.
wk9.DOCS_DIR = WK9_DIR / "docs"
wk9.CHROMA_DIR = str(WK9_DIR / "chroma_db")

# --- The 15 questions: the 11 Week 9 questions verbatim (imported, so the
# wording cannot drift) + the 4 new ones from the spec, Step 0. ---
QUESTIONS = list(wk9.QUESTIONS) + [
    "What did the Week 9 RAG pipeline score, and which questions did it miss?",
    "What did the citation code-gate catch in Week 9?",
    "Why does the Week 10 plan include auto-merging retrieval?",
    "What did the full Week 9 run cost?",
]

# --- Ground truth, one short answer per question, taken from the docs.
# Confirmed Dec 5, 2026. Q6/Q9 carry the high-level verdict only: the
# specific numbers are not in any corpus doc (see the Week 9 run log).
# Q11's ground truth is the abstention itself — its scores need a human
# read, since the metrics were not designed for abstentions. ---
GROUND_TRUTH = [
    "Bad tool args return as an ERROR: observation; the model says what went wrong and tries one corrected call.",
    "In prompt chaining, the outline is checked in code: totals parse, calories >= 0, protein present. If the outline fails, the chain stops and names the failure; the summary is written only if the gate passed.",
    "The word 'Thought' in the system prompt triggered model refusals from Q3 onward; removing 'Thought' and re-wording the prompt fixed all five questions.",
    "calculator (safe arithmetic, no eval), web_search (DuckDuckGo, top 3 results), current_datetime (now in America/New_York + UTC).",
    "Cost is logged per call as input/output tokens and cost, plus a run total; the model is claude-sonnet-5-5 at $2/$10 per MTok, prices verified Oct 23, 2026.",
    "Routing lost to the single-prompt baseline on every meal.",
    "Empty responses are retried once per step, then the loop stops with a named [ERROR], never a Finish; stop_reason is recorded on every step.",
    "Static knowledge the model answers directly; anything dynamic must go through tools: calculator for arithmetic, current_datetime for the date, web_search (and fetch_page) for live facts.",
    "The same-model critic passed a flawed draft after 0 revisions.",
    "all-MiniLM-L6-v2, all-mpnet-base-v2, multi-qa-MiniLM-L6-cos-v1; multi-qa won overall (4/5), mpnet 3/5, MiniLM 3/5.",
    "Not in the docs.",
    "7/11 correct; missed Q4, Q6, Q9, Q10.",
    "The Q8 one-character filename slip (learning_schedule vs learning-schedule), the gate's first true positive; the Q3 false alarm was the gate's own bug.",
    "Q10: the right section was retrieved, but the wrong window reached the generator.",
    "About $0.047 logged.",
]
assert len(QUESTIONS) == len(GROUND_TRUTH) == 15, "questions and ground truth must align"

JUDGE_MODEL = "claude-sonnet-5-5"
JUDGE_MAX_TOKENS = 4096  # set explicitly: the wrapper's 1024 default is too
# small for the judge's structured-JSON outputs, and claude-sonnet-5-5 thinks
# adaptively by default, so its thinking tokens eat the output budget too.
# (Dec 6: 4096 alone did NOT fix the empty baseline — the real cause was
# RAGAS's is_finished parser not recognizing "end_turn"; see
# _anthropic_is_finished. The cap stays as headroom.) A cap, not a target:
# cost is per token actually generated, so a higher cap costs nothing unless
# the model rambles.
JUDGE_INPUT_PRICE_PER_MTOK = 2.0   # $/MTok, same model as the generator
JUDGE_OUTPUT_PRICE_PER_MTOK = 10.0


# --- Judge cost tracking: sums the judge LLM's token usage from the
# callback. Guarded so a usage-shape change degrades to 0, never a crash. ---
def _make_judge_usage_tracker():
    from langchain_core.callbacks import BaseCallbackHandler

    class JudgeUsage(BaseCallbackHandler):
        def __init__(self):
            self.in_tokens = 0
            self.out_tokens = 0

        def on_llm_end(self, response, **kwargs):
            try:
                for gen_list in response.generations:
                    for gen in gen_list:
                        usage = getattr(gen.message, "usage_metadata", None) or {}
                        self.in_tokens += usage.get("input_tokens", 0)
                        self.out_tokens += usage.get("output_tokens", 0)
            except Exception:
                pass

    return JudgeUsage()


def _anthropic_is_finished(response):
    """Finish check for a Claude judge — RAGAS's default parser does not
    know Anthropic's stop reason, so without this every judge call raises
    LLMDidNotFinishException no matter the max_tokens (Dec 6: all 60 jobs
    failed at the 1024 default and again at 4096, in ~11s — the generations
    were completing fine; RAGAS just could not tell).

    The default parser only accepts "stop" / "STOP" / "MAX_TOKENS" /
    "eos_token" in its finish_reason branches, and its docstring says it
    "supports OpenAI and Vertex AI models". Current langchain-anthropic
    reports the stop reason as response_metadata["finish_reason"] =
    "end_turn", which is not in that list, so a finished Claude response
    is judged unfinished. This parser accepts "end_turn" (and "tool_use",
    the other Anthropic completion reason), plus the values RAGAS itself
    accepts, reading finish_reason then stop_reason from generation_info
    or the message metadata, and defaults to True when no reason is
    reported at all — as RAGAS does."""
    finished = []
    for g in response.flatten():
        resp = g.generations[0][0]
        reason = None
        if resp.generation_info is not None:
            reason = resp.generation_info.get("finish_reason")
        if reason is None:
            message = getattr(resp, "message", None)
            if message is not None:
                meta = getattr(message, "response_metadata", None) or {}
                reason = meta.get("finish_reason") or meta.get("stop_reason")
        finished.append(
            True
            if reason is None
            else reason
            in ("end_turn", "stop", "STOP", "MAX_TOKENS", "eos_token", "tool_use")
        )
    return all(finished)


def build_judge(model):
    """Judge LLM + embeddings, per the deep dive. Returns
    (judge_llm, judge_embeddings, usage_tracker)."""
    from langchain_anthropic import ChatAnthropic

    try:
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
    except ImportError as exc:
        print(f"Could not import the RAGAS wrappers: {exc}\n"
              f"Check the install (`pip install ragas`) and the deep dive's\n"
              f"langchain-community==0.3.31 pin — ragas imports a vertexai\n"
              f"module later langchain-community releases removed.")
        sys.exit(1)

    usage = _make_judge_usage_tracker()
    # No temperature/top_p/top_k: current Claude models reject them
    # (Week 9 lesson). bypass_temperature=True stops the wrapper from
    # setting a temperature on the model before every call.
    # max_tokens is set explicitly (JUDGE_MAX_TOKENS): the wrapper's 1024
    # default is too small for the judge's JSON outputs.
    # is_finished_parser is set explicitly too: RAGAS's default parser does
    # not recognize Anthropic's "end_turn", so without it every Claude
    # generation raises LLMDidNotFinishException (see _anthropic_is_finished).
    judge_llm = LangchainLLMWrapper(
        ChatAnthropic(model=JUDGE_MODEL, max_tokens=JUDGE_MAX_TOKENS,
                      callbacks=[usage]),
        bypass_temperature=True,
        is_finished_parser=_anthropic_is_finished,
    )

    # Embeddings: the LangChain wrapper (the deep dive's pattern), NOT the
    # modern RAGAS provider. Dec 6: embedding_factory returns a
    # modern-interface object with no embed_query, which the legacy metrics
    # need — the factory call failed at the first answer_relevancy job.
    # Fall back to the Week 9 wrapper around the already-loaded mpnet model
    # if langchain-huggingface is not installed.
    judge_embeddings = None
    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        hf_embeddings = HuggingFaceEmbeddings(
            model_name=f"sentence-transformers/{wk9.MODEL_NAME}",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        judge_embeddings = LangchainEmbeddingsWrapper(hf_embeddings)
        print("Judge embeddings: langchain-huggingface HuggingFaceEmbeddings (mpnet)")
    except Exception as exc:
        print(f"langchain-huggingface embeddings failed ({exc})")
    if judge_embeddings is None:
        if model is None:
            print("No usable embeddings: langchain-huggingface is not "
                  "installed and no mpnet model is loaded (this is a "
                  "--rescore run, so none was loaded) — install it first:\n"
                  "  pip install langchain-huggingface")
            sys.exit(1)
        print("Judge embeddings fall back to the Week 9 "
              "SentenceTransformerEmbeddings wrapper")
        judge_embeddings = LangchainEmbeddingsWrapper(
            wk9.SentenceTransformerEmbeddings(model)
        )
    return judge_llm, judge_embeddings, usage


def run_pipeline_question(question, retriever, ensemble, gen_llm):
    """One question through the Week 9 pipeline (same stages as
    week9_rag_app.run_question), but returning the data the eval needs
    instead of only the gate verdict. The retrieved contexts are the
    EXPANDED window texts — what the generator actually saw — because
    that is what faithfulness and context precision must be scored
    against, not the 2-sentence chunks."""
    log = [f"Question: {question}", ""]

    hybrid_docs = ensemble.invoke(question)[:10]
    log.append("Stage 1 — hybrid top-10 (dense + BM25 fused by RRF):")
    for rank, d in enumerate(hybrid_docs, start=1):
        log.append(f"  {rank}. [{d.metadata.get('source')}] "
                   f"{d.metadata.get('title')}")
    log.append("")

    # Dedupe happens BEFORE the reranker (the DedupRetriever wrapper),
    # not on the top-3: deduping here could only shrink the generator's
    # evidence. See week9_rag_app.run_question. The reranker scores the
    # window text (WindowReranker in build_pipeline), not the chunk.
    docs = retriever.invoke(question)
    log.append(f"Stage 2 — reranked to top {len(docs)} (scored on window text):")
    for rank, d in enumerate(docs, start=1):
        log.append(f"  {rank}. [{d.metadata.get('source')}] "
                   f"{d.metadata.get('title')}")
    log.append("")

    expanded = wk9.expand_to_windows(docs)
    passages = "\n\n".join(
        f"[{i + 1}] (source: {d.metadata.get('source')}, "
        f"section: {d.metadata.get('title')})\n{d.page_content}"
        for i, d in enumerate(expanded)
    )
    prompt = wk9.GENERATION_PROMPT.format(passages=passages, question=question)
    response = gen_llm.invoke(prompt)
    answer = wk9.response_text(response)
    in_tokens, out_tokens, cost = wk9.generation_cost(response)

    passed, problems = wk9.check_citations(answer, docs)
    log.append(f"Stage 3 — answer (code-gate: {'PASS' if passed else 'FAIL'}):")
    if not passed:
        for p in problems:
            log.append(f"  ! {p}")
    log.append(answer)
    log.append("")
    log.append(f"Cost: {in_tokens} in / {out_tokens} out tokens, ${cost:.4f} "
              f"({wk9.GEN_MODEL} @ ${wk9.GEN_INPUT_PRICE_PER_MTOK}/"
              f"${wk9.GEN_OUTPUT_PRICE_PER_MTOK} per MTok)")

    return {
        "question": question,
        "retrieved_contexts": [d.page_content for d in expanded],
        "response": answer,
        "gate_passed": passed,
        "gate_problems": problems,
        "gen_in_tokens": in_tokens,
        "gen_out_tokens": out_tokens,
        "gen_cost": cost,
        "log": "\n".join(log),
    }


def score_samples(samples, judge_llm, judge_embeddings):
    """Score saved/collected samples with the four RAGAS metrics via the
    legacy evaluate() API. Returns the result DataFrame."""
    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.dataset_schema import SingleTurnSample
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as exc:
        print(f"Could not import RAGAS: {exc}\n"
              f"Check the install (`pip install ragas`) and the deep dive's\n"
              f"langchain-community==0.3.31 pin. The samples are saved in\n"
              f"eval_samples.json — re-score with --rescore once it imports.")
        sys.exit(1)

    dataset = EvaluationDataset(samples=[
        SingleTurnSample(
            user_input=s["question"],
            retrieved_contexts=s["retrieved_contexts"],
            response=s["response"],
            reference=s["reference"],
        )
        for s in samples
    ])
    print(f"Scoring {len(samples)} samples with 4 metrics — this is the long "
          f"step: the judge makes several calls per question per metric.")
    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )
    return result.to_pandas()


def build_second_judge():
    """Local Ollama qwen2:7b judge, for the optional second-judge check.
    Different model family from the Sonnet judge, weaker but independent.
    Returns a LangchainLLMWrapper around ChatOllama. Exits with a clear
    message if the Ollama package is missing or Ollama is not reachable."""
    try:
        from langchain_ollama import ChatOllama
    except ImportError:
        try:
            from langchain_community.chat_models import ChatOllama
        except ImportError:
            print("Second judge needs the Ollama LangChain package:\n"
                  "  pip install langchain-ollama\n"
                  "and Ollama running with the model pulled:\n"
                  "  ollama serve\n"
                  "  ollama pull qwen2:7b")
            sys.exit(1)
    from ragas.llms import LangchainLLMWrapper

    ollama_llm = ChatOllama(model="qwen2:7b", temperature=0)
    # Smoke test before the long scoring run: fail fast with a clear
    # message if Ollama is not serving or the model is not pulled.
    try:
        ollama_llm.invoke("Reply with the single word: ok")
    except Exception as exc:
        print(f"Could not reach the Ollama qwen2:7b judge: {exc}\n"
              f"Is `ollama serve` running, and is the model pulled?\n"
              f"  ollama pull qwen2:7b")
        sys.exit(1)
    print("Second judge: Ollama qwen2:7b (local, different family from the Sonnet judge)")
    # No bypass_temperature here: Ollama accepts the temperature parameter,
    # so the wrapper setting one is harmless.
    # Same finish parser as the Sonnet judge (Ollama reports "stop", which
    # it accepts; no reason reported defaults to finished, as RAGAS does).
    return LangchainLLMWrapper(
        ollama_llm, is_finished_parser=_anthropic_is_finished
    )


def main():
    parser = argparse.ArgumentParser(
        description="Week 10 RAGAS eval: baseline the Week 9 pipeline "
                    "over 15 questions, score with the four RAGAS metrics.")
    parser.add_argument("--rebuild", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="rebuild the Chroma collection from the refreshed "
                             "corpus (default: on — Step 0 replaced the schedule "
                             "doc, so the old collection is stale for Q12-Q15; "
                             "use --no-rebuild only when the corpus is unchanged)")
    parser.add_argument("--weights", type=float, nargs=2, default=wk9.HYBRID_WEIGHTS,
                        metavar=("DENSE", "BM25"),
                        help="hybrid weights, dense then BM25 (default: 0.6 0.4)")
    parser.add_argument("--rescore", metavar="SAMPLES_JSON",
                        help="score a saved eval_samples.json without "
                             "re-running the pipeline")
    parser.add_argument("--limit", type=int, default=None, metavar="N",
                        help="score only the first N questions — a smoke test "
                             "before the full run (default: all 15). With "
                             "--limit the outputs go to eval_smoke_samples.json / "
                             "eval_smoke.csv / eval_smoke_log.txt (and "
                             "eval_smoke_qwen.csv with --second-judge) unless "
                             "--samples-out / --scores-out / --log-out say "
                             "otherwise, so the baseline files are left alone.")
    chunking = parser.add_mutually_exclusive_group()
    chunking.add_argument("--framework", action="store_true",
                        help="cut the corpus with the framework splitters "
                             "(LangChain MarkdownHeaderTextSplitter + LlamaIndex "
                             "SentenceWindowNodeParser) instead of the hand-rolled "
                             "collector/chunker, into a separate collection "
                             "(Week 10 Step 2 fix 6). With --framework the "
                             "outputs go to eval_fw_samples.json / eval_fw.csv / "
                             "eval_fw_log.txt (and eval_fw_qwen.csv with "
                             "--second-judge) unless --samples-out / "
                             "--scores-out / --log-out say otherwise.")
    chunking.add_argument("--semantic", action="store_true",
                        help="group the same sentences by embedding similarity "
                             "(split where adjacent-sentence similarity falls "
                             "below 0.119, p10 of the corpus distribution) "
                             "into topic-sized chunks in a separate collection, "
                             "capped merging skipped unless --merge or --late-merge is given "
                             "(Week 11 carryover 1). "
                             "With --semantic the outputs go to "
                             "eval_sem_samples.json / eval_sem.csv / "
                             "eval_sem_log.txt (eval_semmerge_* with --merge; "
                             "and eval_sem_qwen.csv with "
                             "--second-judge) unless --samples-out / "
                             "--scores-out / --log-out say otherwise.")
    parser.add_argument("--merge", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="capped auto-merging placement. Default since "
                             "Dec 13: after reranking (late merging), "
                             "except with --semantic where it is off "
                             "(Dec 12: merging would re-add the text the "
                             "semantic boundary excluded). --merge selects "
                             "the old before-reranking placement; "
                             "--no-merge forces it off. The output stem "
                             "names the configuration that ran, so earlier "
                             "runs are not overwritten by a different one.")
    parser.add_argument("--late-merge", action="store_true",
                        help="merge after reranking: the reranker scores "
                             "window text, then the top-3 are expanded "
                             "to capped spans for the generator. This is "
                             "the default since Dec 13 (merging-tradeoff "
                             "carryover); the flag stays for explicitness "
                             "and for --semantic, where merging is off "
                             "by default. Outputs go to eval_latemerge_* "
                             "(eval_fw_latemerge_* / eval_semlatemerge_* "
                             "with --framework / --semantic).")
    parser.add_argument("--samples-out", default=None,
                        help="where to save the samples (default: eval_samples.json, "
                             "or eval_smoke_samples.json with --limit)")
    parser.add_argument("--scores-out", default=None,
                        help="where to save the per-question scores (default: "
                             "eval_baseline.csv, or eval_smoke.csv with --limit)")
    parser.add_argument("--log-out", default=None,
                        help="where to save the full stage log (default: "
                             "eval_baseline_log.txt, or eval_smoke_log.txt with --limit)")
    parser.add_argument("--second-judge", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="also re-score the samples with a local Ollama qwen2:7b "
                             "judge and write a second CSV for comparison (default: off)")
    parser.add_argument("--second-judge-out", default=None,
                        help="where to save the second-judge scores "
                             "(default: eval_baseline_qwen.csv, or "
                             "eval_smoke_qwen.csv with --limit)")
    args = parser.parse_args()
    if args.late_merge and args.merge is False:
        parser.error("--late-merge and --no-merge contradict each other")

    # Merging default since Dec 13: after reranking, except semantic
    # (off, Dec 12). --merge selects before-reranking, --no-merge off,
    # --late-merge the after placement explicitly. The output stem
    # names the configuration that ran.
    if args.merge is not None and not args.late_merge:
        merge = args.merge
    elif args.semantic and not args.late_merge:
        merge = False
    else:
        merge = "after"
    print(f"Merging: {'after reranking' if merge == 'after' else 'before reranking' if merge else 'off'}")

    # --limit is a smoke test: its outputs go to eval_smoke.* unless the
    # caller names explicit files, so a smoke run never clobbers the
    # baseline files. --framework / --semantic are the same idea: their
    # outputs go to eval_fw.* / eval_sem.* unless the caller names files.
    if args.framework:
        out_stem = {"after": "eval_fw_latemerge", True: "eval_fw",
                    False: "eval_fw_nomerge"}[merge]
    elif args.semantic:
        out_stem = {"after": "eval_semlatemerge", True: "eval_semmerge",
                    False: "eval_sem"}[merge]
    elif merge == "after":
        out_stem = "eval_latemerge"
    elif not merge:
        out_stem = "eval_nomerge"
    elif args.limit:
        out_stem = "eval_smoke"
    else:
        out_stem = None
    if args.limit and out_stem not in (None, "eval_smoke"):
        out_stem += "_smoke"  # a smoke run never clobbers a full run
    samples_path = HERE / (args.samples_out or
                           (f"{out_stem}_samples.json" if out_stem
                            else "eval_samples.json"))
    scores_path = HERE / (args.scores_out or
                          (f"{out_stem}.csv" if out_stem
                           else "eval_baseline.csv"))
    log_path = HERE / (args.log_out or
                       (f"{out_stem}_log.txt" if out_stem
                        else "eval_baseline_log.txt"))

    model = None  # the loaded mpnet model (pipeline runs only; --rescore has none)
    if args.rescore:
        print(f"Re-scoring saved samples from {args.rescore} "
              f"(pipeline not re-run)")
        with open(args.rescore, encoding="utf-8") as f:
            samples = json.load(f)
        if args.limit:
            samples = samples[:args.limit]
            print(f"Smoke test: scoring the first {len(samples)} sample(s) only "
                  f"— scores go to {scores_path}")
    else:
        # Step 0 check: the refreshed schedule doc must be in the corpus.
        # The model loads before chunking: the semantic chunker needs it
        # to embed sentences before it can find the boundaries.
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(wk9.MODEL_NAME)
        print(f"Loaded {wk9.MODEL_NAME} — max_seq_length={model.max_seq_length}")
        if args.framework:
            docs = wk9.collect_docs_fw(wk9.DOCS_DIR)
            print(f"Collected {len(docs)} documents from {wk9.DOCS_DIR} "
                  f"(framework splitters: MarkdownHeaderTextSplitter + "
                  f"SentenceWindowNodeParser)")
            chunks = [c for d in docs for c in wk9.framework_window_chunks(d)]
            print(f"Framework sentence-window: {len(chunks)} chunks "
                  f"from {len(docs)} documents")
            collection_name = wk9.COLLECTION_NAME_FW
        elif args.semantic:
            docs = wk9.collect_docs(wk9.DOCS_DIR)
            print(f"Collected {len(docs)} documents from {wk9.DOCS_DIR} "
                  f"(semantic boundaries: split below "
                  f"{wk9.SEMANTIC_THRESHOLD}, merging skipped)")
            chunks = [c for d in docs for c in wk9.semantic_chunks(d, model)]
            print(f"Semantic: {len(chunks)} chunks from {len(docs)} documents")
            collection_name = wk9.COLLECTION_NAME_SEM
        else:
            docs = wk9.collect_docs(wk9.DOCS_DIR)
            print(f"Collected {len(docs)} documents from {wk9.DOCS_DIR} "
                  f"(Week 9 run: 102 — the refreshed schedule doc adds the "
                  f"Week 9 write-up; a small change here is expected)")
            chunks = [c for d in docs for c in wk9.sentence_window_chunks(d)]
            print(f"Sentence-window: {len(chunks)} chunks from {len(docs)} documents")
            collection_name = wk9.COLLECTION_NAME

        _, client = wk9.build_collection(model, chunks, rebuild=args.rebuild,
                                         collection_name=collection_name)

        retriever, ensemble = wk9.build_pipeline(
            model, chunks, client, weights=args.weights, docs=docs,
            collection_name=collection_name, merge=merge)

        try:
            from langchain_anthropic import ChatAnthropic

            gen_llm = ChatAnthropic(model=wk9.GEN_MODEL)
        except Exception as exc:
            print(f"Could not start {wk9.GEN_MODEL}: {exc}\n"
                  f"Check ANTHROPIC_API_KEY in .env (never in code).")
            sys.exit(1)

        samples = []
        log_lines = []
        total_gen_cost = 0.0
        qa = list(zip(QUESTIONS, GROUND_TRUTH))
        if args.limit:
            qa = qa[:args.limit]
            print(f"Smoke test: running the first {len(qa)} question(s) only "
                  f"— samples go to {samples_path}, scores to {scores_path}")
        for i, (question, reference) in enumerate(qa, start=1):
            print(f"Q{i}/{len(qa)}: {question}")
            sample = run_pipeline_question(question, retriever, ensemble, gen_llm)
            sample["reference"] = reference
            log_lines.append(sample.pop("log"))
            total_gen_cost += sample["gen_cost"]
            print(f"  gate: {'PASS' if sample['gate_passed'] else 'FAIL'} | "
                  f"gen cost: ${sample['gen_cost']:.4f} | "
                  f"answer: {sample['response'][:100]}"
                  f"{'...' if len(sample['response']) > 100 else ''}")
            samples.append(sample)
        print(f"Pipeline generation total: ${total_gen_cost:.4f} "
              f"(Week 9's whole run was ~$0.047)")
        log_path.write_text("\n\n".join(log_lines) + "\n", encoding="utf-8")
        print(f"Stage log: {log_path}")

        with open(samples_path, "w", encoding="utf-8") as f:
            json.dump(samples, f, indent=2)
        print(f"Samples saved: {samples_path} (re-score later with --rescore)")

    judge_llm, judge_embeddings, usage = build_judge(model)

    try:
        df = score_samples(samples, judge_llm, judge_embeddings)
    except Exception as exc:
        saved = args.rescore or samples_path
        print(f"\nScoring failed: {exc}\n"
              f"The samples are saved in {saved} — fix the env and\n"
              f"re-score with: python week10_ragas_eval.py --rescore {saved}")
        sys.exit(1)

    print("\nPer-question scores:")
    print(df.to_string(index=False))
    df.to_csv(scores_path, index=False)
    print(f"\nScores saved: {scores_path}")

    numeric = df.select_dtypes(include="number")
    print(f"\nAggregate scores (mean over {len(samples)} question(s)):")
    for col in numeric.columns:
        print(f"  {col}: {numeric[col].mean():.4f}")

    judge_cost = (usage.in_tokens / 1_000_000 * JUDGE_INPUT_PRICE_PER_MTOK
                  + usage.out_tokens / 1_000_000 * JUDGE_OUTPUT_PRICE_PER_MTOK)
    print(f"\nJudge cost: {usage.in_tokens} in / {usage.out_tokens} out tokens, "
          f"${judge_cost:.4f} ({JUDGE_MODEL} @ ${JUDGE_INPUT_PRICE_PER_MTOK}/"
          f"${JUDGE_OUTPUT_PRICE_PER_MTOK} per MTok)")
    if not args.rescore:
        gen_total = sum(s["gen_cost"] for s in samples)
        print(f"Pipeline generation total: ${gen_total:.4f}")
        print(f"Combined total: ${gen_total + judge_cost:.4f}")

    if args.second_judge:
        print("\nSecond judge: re-scoring the same samples with Ollama qwen2:7b ...")
        qwen_judge = build_second_judge()
        try:
            qwen_df = score_samples(samples, qwen_judge, judge_embeddings)
        except Exception as exc:
            saved = args.rescore or samples_path
            print(f"\nSecond-judge scoring failed: {exc}\n"
                  f"The Sonnet-judged scores above are unaffected; the qwen\n"
                  f"comparison can be re-run later with:\n"
                  f"  python week10_ragas_eval.py --rescore {saved} --second-judge")
        else:
            qwen_path = HERE / (args.second_judge_out or
                                (f"{out_stem}_qwen.csv" if out_stem
                                 else "eval_baseline_qwen.csv"))
            print("\nSecond-judge per-question scores (Ollama qwen2:7b):")
            print(qwen_df.to_string(index=False))
            qwen_df.to_csv(qwen_path, index=False)
            print(f"\nSecond-judge scores saved: {qwen_path} (local run, no API cost)")
            print("\nAggregate comparison (Sonnet judge vs qwen2:7b judge):")
            for col in df.select_dtypes(include="number").columns:
                sonnet_mean = df[col].mean()
                qwen_mean = qwen_df[col].mean() if col in qwen_df.columns else float("nan")
                print(f"  {col}: Sonnet {sonnet_mean:.4f} | qwen {qwen_mean:.4f} | "
                      f"diff {sonnet_mean - qwen_mean:+.4f}")
            print("\nqwen2:7b is the weaker judge — expect noisier scores. Where "
                  "the two judges disagree, trust your hand read and note it "
                  "in eval_report.md (spec Step 1).")

    print("\nNote: Q11's scores need a human read — the metrics were not "
          "designed for abstentions (spec Step 0). Trust your hand read "
          "and note it in eval_report.md (Step 3).")


if __name__ == "__main__":
    main()
