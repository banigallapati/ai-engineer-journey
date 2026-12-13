# Week 10 Head Start — RAGAS Evals

**Status:** Week 10 COMPLETE Dec 10, 2026 (done early — officially
Dec 21–27, LIGHT WEEK, Cancun trip; marked done Dec 10, his call).
Eight scored runs: baseline + six Step 2 fixes + the clean
framework re-run (Dec 12, after a collection bug invalidated the
Dec 10 framework run), hand verdict 11/15 through merging, 12/15
with the framework splitters run correctly. Eval report:
RAG_wk10/eval_report.md. Closing note drafted from the numbers
Dec 10, framework passage in his own words Dec 12. Unanswered
items carried to Week 11: embedding-based chunk boundaries
(started Dec 12), citation-gate fix, Q6/Q9 reranker-preference,
merging tradeoff.

**Why this week matters:** Week 9 judged the pipeline by hand — the
RAG triad as a checklist, ranks by eye. That doesn't scale, and it
can't answer the question Q11 asked: what RAGAS scores did the
pipeline get, and which metric was lowest? This week the eval becomes
a program. Two purposes. First, the Week 9 failures have known fixes
— dedupe, auto-merging, the generator prompt, abstention calibration
— and this week measures whether those fixes actually move the
scores, not just whether they feel better. Second, the eval itself
is the subject: faithfulness, answer relevancy, context precision
and recall are the standard RAG vocabulary, and LLM-as-judge is a
skill that transfers to every eval you run later — including the
Phase 3 agent evals. The deliverable is Project 2: a RAGAS eval
suite over 15 test questions and a one-page eval report.

## Read first (on the plane)

- **RAGAS docs — three exact pages (verified live Nov 29; the
  docs home is just a landing page, start here instead):**
  1. **Evaluate a simple LLM application** —
     https://docs.ragas.io/en/stable/getstarted/evals/ — the
     get-started guide: the quickstart project, `SingleTurnSample`,
     `EvaluationDataset`, choosing a provider (including Anthropic
     via `llm_factory` — its example uses
     `claude-3-5-sonnet-20241022`, substitute `claude-sonnet-5-5`),
     pre-built metrics, evaluating on a dataset.
  2. **Evaluate a simple RAG system** —
     https://docs.ragas.io/en/stable/getstarted/rag_eval/ — the
     RAG-specific guide: build a toy RAG, collect evaluation data
     (`user_input`, `retrieved_contexts`, `response`, `reference`),
     then evaluate. Two swaps needed: its example uses OpenAI
     (use ChatAnthropic + local mpnet via the LangChain wrappers,
     as in Step 1), and it scores `LLMContextRecall`,
     `Faithfulness`, `FactualCorrectness` — use the spec's four
     metrics instead (faithfulness, answer relevancy, context
     precision, context recall).
  3. **List of available metrics** —
     https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/
     — the index: Context Precision, Context Recall, Response
     Relevancy, Faithfulness are the four for RAG; Factual
     Correctness and Semantic Similarity are the extras if you
     want them later. Note: Factual Correctness sits under
     "Natural Language Comparison" on that page, not under RAG —
     it compares the response against the reference (ground
     truth), while Faithfulness compares the response against the
     retrieved context. Different metrics, different comparisons.
     Read the four metric pages for the exact
     definitions and inputs (what each needs: reference or not).
- **Hands-on guide, RAGAS 0.4.3 (current as of Oct 2026)** —
  https://dev.to/ali_82f3409ed625e8ba8515b/evaluating-rag-with-ragas-a-hands-on-guide-54ac
  — the modern collections API (`SingleTurnSample`,
  `EvaluationDataset`, `llm_factory`, metric classes from
  `ragas.metrics.collections`), and starting thresholds to read the
  scores against: faithfulness above 0.80, answer relevancy above
  0.85, context precision above 0.75, context recall above 0.80.
  Scores are estimates, not ground truth: they inherit the judge
  model's biases and drift when the judge changes.
- **RAGAS deep dive (Anthropic judge)** —
  https://github.com/dhruvmakwana/rag-deep-dive/blob/HEAD/docs/ragas.md
  — the one reference written with an Anthropic judge. Two things in
  it matter for this build: the version pins (it used
  `langchain-community==0.3.31` — verify against your installed
  versions first), and `bypass_temperature=True` on the judge LLM
  wrapper, because current Claude models don't accept a `temperature`
  parameter. That is the Week 9 temperature lesson recurring in the
  eval setup: the judge is a Claude call too. It also documents the
  two parallel APIs in RAGAS 0.4.x — the legacy `evaluate()` +
  `EvaluationDataset` + named-metric API (what every tutorial shows;
  the only path that produces the four-metrics-together diagnostic
  table) and the newer `ragas.metrics.collections` + `.ascore()` API
  (what the current docs lead with; use it for extra metrics like
  AnswerCorrectness if you want them).
- **Maintenance caveat, verified Sep 2026:** RAGAS's last release
  was v0.4.3 in Jan 2026, its last commit Feb 2026, 563 open issues,
  and the repo moved organisations. It is not archived, but it is
  not actively maintained. The plan still says RAGAS — the metrics
  are the durable learning, and the library is the vehicle. If the
  library fights you, the metric definitions transfer directly to
  promptfoo or Phoenix; don't let tooling trouble eat the vacation
  week.

## The build (~3 hrs, one script + one-page report)

Deliverable: a script, `week10_ragas_eval.py`, plus a one-page
report, `eval_report.md`. Work in the repo under a new folder,
`RAG_wk10/`, next to `RAG_wk9/`. The script runs the Week 9 app
over the 15 questions, collects (question, retrieved top-3
contexts, generated answer, ground truth) per question, and scores
them with the four RAGAS metrics. The report is the human-readable
result — one page, not a dump.

Install: `pip install ragas` (verify the version pins from the deep
dive against your environment before installing anything new;
`langchain`, `langchain-anthropic`, `langchain-community`,
`sentence-transformers` are already installed from Weeks 7–9).

### Step 0: corpus refresh + ground truth + the 15 questions

Same corpus as Week 9, same window chunks, same mpnet — the
pipeline under test does not change, only the fixes being measured
do. Refresh the schedule doc in the run folder with the current
copy (it now has the Week 9 write-up — the answers to the four new
questions live there). Do not copy any spec .md files into docs/.

The 15 questions: the 11 Week 9 questions, worded identically, so
the scores compare against the hand-judged Week 9 results — plus
four new ones (proposed below; swap any of them if you prefer
others — the requirement is only that the answer sits in the
refreshed schedule doc):

- Q12: "What did the Week 9 RAG pipeline score, and which questions
  did it miss?" (7/11; Q4, Q6, Q9, Q10.)
- Q13: "What did the citation code-gate catch in Week 9?" (The Q8
  one-character filename slip — learning_schedule vs
  learning-schedule — the gate's first true positive. The Q3 false
  alarm was the gate's own bug, fixed the same night.)
- Q14: "Why does the Week 10 plan include auto-merging retrieval?"
  (Q10: the right section was retrieved, but the wrong window
  reached the generator.)
- Q15: "What did the full Week 9 run cost?" (About $0.047 logged.)

Write one ground-truth answer per question, short, taken from the
docs — this is the Week 8 "ground truth once" idea, now required,
because context precision and context recall need a reference. For
Q11 the ground truth is "Not in the docs." — and Q11's scores need
a human read: the metrics weren't designed for abstentions, so if
RAGAS scores the abstention oddly, trust your hand read and note
it in the report.

Done Dec 5, 2026: schedule refreshed in RAG_wk9/docs/; the 15
ground truths drafted from the docs and confirmed by him. (Q6/Q9
carry the high-level verdict only — the specific numbers are not
in any corpus doc.)

### Step 1: baseline — score the Week 9 pipeline as-is

Run the Week 9 app unchanged over all 15 questions and score the
results with the four metrics. This is the answer to Q11, finally:
what RAGAS scores did the pipeline get, and which metric was
lowest? Record the aggregate scores and the per-question table.
Prediction to check, not a claim: context precision will be the
lowest — the Week 9 evidence (duplicates, question-listing chunks,
wrong windows) all pollutes the top-3, and precision is the metric
that punishes a polluted top-3.

The judge: RAGAS needs a judge LLM and embeddings. Use what you
have — `ChatAnthropic` (claude-sonnet-5-5) as the judge via
`LangchainLLMWrapper`, and your local mpnet via
`LangchainEmbeddingsWrapper` around a plain HuggingFace embeddings
object (per the deep dive, not RAGAS's own embeddings class).
Judge at temperature 0 where the wrapper allows it — and
`bypass_temperature=True`, since Claude rejects the parameter.
One honest caveat, in the report: the judge is the same model as
the generator, so the Week 3 lesson applies — the judge shares the
generator's blind spots. Mitigation, optional: spot-check two or
three questions with the Ollama qwen2:7b judge (a different model
family, weaker but independent) and note whether its verdicts
disagree with Claude's. Same-model judge is the known limitation;
a second judge is the check on it.

Starter ready Dec 5, 2026: `RAG_wk10/week10_ragas_eval.py`. It
imports the Week 9 app and reuses its collector, chunker,
collection, hybrid + rerank retrieval, and generation (including
the citation code-gate); the retrieved contexts it scores are the
expanded window texts, what the generator actually saw. It rebuilds
the collection by default (Step 0 replaced the schedule doc, so
the old collection is stale for Q12–Q15); `--no-rebuild` reuses it.
Judge cost is tracked with a callback and printed at the end.
If scoring fails, the samples are saved in `eval_samples.json`
and `--rescore` re-scores them without re-running the pipeline.
Optional `--second-judge` (added Dec 5, his call — the spot-check
was prose-only until then): re-scores the same samples with a local
Ollama qwen2:7b judge and writes `eval_baseline_qwen.csv`, with a
side-by-side aggregate comparison printed at the end.
Run Dec 10, 2026 on the merge samples (`--rescore
eval_merge_samples.json --second-judge`, output
`eval_merge_qwen.csv`): qwen agrees with Sonnet on faithfulness
(0.733 vs Sonnet re-score 0.762) and roughly on relevancy (0.443
vs 0.502), but context precision came back nan on all 15 questions
(the metric's structured output doesn't parse from the weaker
model), and recall was 0.857 vs Sonnet's 0.600 — qwen defaults to
1.0, scoring recall 1.0 on the Q5 abstention and the Q6 wrong
answer. The weak judge can do the free-form metric (relevancy)
and partly faithfulness; it cannot do the structured ones. The
Sonnet re-score itself wobbled on identical samples: faithfulness
0.817→0.762, recall 0.633→0.600.

Baseline run Dec 6, 2026 (pipeline half): reproduces Week 9 — Q1,
Q2, Q3, Q5, Q7, Q8 correct; Q4 false abstention, Q6/Q9 retrieval
misses, Q10 window failure (the same four misses); Q11 correct
abstention; Q12–Q15 all correct (the rebuild worked). Pipeline
generation $0.0821 for 15 questions. Gate failed Q2/Q3/Q7/Q8 on one
cause: the generator cited bare filenames (week5_react_starter.py)
while the gate compares full paths — every cited section was a
retrieved chunk, so the answers are grounded and the gate is too
strict. Fix for Step 2: match basename + title in the gate (still
catches the Week 9 Q8 typo, whose basenames differ). RAGAS scores:
all 60 cells empty — evaluate() returned nan on every
sample/metric; cause under diagnosis (the judge-cost line from the
terminal tail is the next evidence).

Fix Dec 6 (his diagnosis confirmed): every one of the 60 jobs failed
with LLMDidNotFinishException — the wrapper's 1024 default max_tokens
is too small, and claude-sonnet-5-5 thinks adaptively by default, so
thinking tokens eat the output budget too. Judge now sets
max_tokens=4096 explicitly. Embeddings migrated to the modern RAGAS
provider (ragas.embeddings.HuggingFaceEmbeddings) with the LangChain
wrappers as fallback. The legacy evaluate() path stays intentional,
so its DeprecationWarnings (ragas.metrics singletons,
LangchainLLMWrapper) are silenced in the script with the reasons
recorded — swapping those imports would break evaluate(). Re-score
with `python week10_ragas_eval.py --rescore eval_samples.json` — no
pipeline re-run needed, the samples are saved.

Correction Dec 6 (evening): 4096 alone did NOT fix it — the rescore
failed all 60 jobs again. The real cause, verified against the RAGAS
and langchain-anthropic source: RAGAS's default is_finished parser
does not list Anthropic's "end_turn" among the finish reasons it
accepts (its docstring says it supports OpenAI and Vertex AI), and
current langchain-anthropic reports the stop reason as
response_metadata finish_reason = "end_turn" — so every finished
Claude generation was judged unfinished, at any max_tokens. Fix: a
custom is_finished_parser (_anthropic_is_finished, tested offline
against fake LangChain-shaped results) passed to the wrapper for both
judges. The 4096 cap stays as headroom. Embeddings now go through the
version-matched embedding_factory (direct HuggingFaceEmbeddings
construction failed: its __init__ wants `model`, not `model_name`).
Re-score again with --rescore eval_samples.json.

Smoke test Dec 6 (his ask): --limit N scores only the first N
questions (4 jobs each); outputs go to eval_smoke.* unless explicit
files are named, so the baseline files are left alone. Embeddings
reverted to the LangChain wrapper as primary: embedding_factory
returns a modern-interface object with no embed_query, which the
legacy metrics need — the factory call failed at the first
answer_relevancy job. The parser fix is still unconfirmed live (only
the one embeddings error showed in the paste); the smoke test will
confirm it — if Q1's 4 jobs score, the parser works and embeddings
were the only remaining problem.

Smoke test PASSED Dec 6: Q1 scored all four metrics — faithfulness
0.889, answer relevancy 0.654, context precision 0.583, context
recall 1.0. The parser fix and the embeddings revert are both
confirmed live. The spec's prediction holds on Q1: context precision
is the lowest (the question-listing chunk sits at rerank #1, and the
success-criteria chunk is only partly relevant); recall is perfect
(the right chunk is in the top-3); relevancy is middling (the answer's
second bullet about the Week 5 spec is tangential). Full 15-question
rescore is the next step.

Full baseline Dec 6 (15/15 scored — eval_baseline.csv): faithfulness
0.692, answer relevancy 0.442, context precision 0.550, context
recall 0.667. The prediction was WRONG: answer relevancy is the
lowest, not context precision. The five abstentions (Q4, Q6, Q9, Q10,
Q11) all score 0.000 on relevancy — the metric cannot generate
questions from "Not in the docs." — and that drags the mean down;
even on answered questions only, relevancy (0.663) trails
faithfulness (0.788), precision (0.792), recall (0.900). The metrics
are unreliable on abstentions: Q6 and Q9 have the identical response
but faithfulness 1.0 vs 0.0; Q11's recall is 1.0 for an abstention.
The hand read stays the authority for the five abstentions, as Step 0
warned. Judge non-determinism: Q1's faithfulness moved 0.889 → 0.800
and relevancy 0.654 → 0.873 between the smoke test and the full run —
bypass_temperature leaves the judge at the model's default
temperature (temperature=0 is rejected on this model), so scores
wobble run to run; Step 2 comparisons must beat that noise. The four
Week 9 misses are still the worst rows (Q4 all zeros; Q6/Q9/Q10
precision and recall 0). Judge cost: 184,524 in / 23,087 out
tokens, $0.5999 — about 7x the $0.0821 pipeline run, as the spec
warned (several judge calls per question per metric).

### Step 2: the fixes, each re-measured

Do what fits — light week. In priority order; stop whenever the
week is done, the baseline + report is the must-have:

1. **Dedupe** — by chunk id before reranking, and inside the
   top-3. Re-run the questions where duplicates stole slots (Q1,
   Q6, Q9, Q11) and re-score. Cheapest fix, do it first.
   Built Dec 6: `DedupRetriever` wraps the ensemble in
   `week9_rag_app.build_pipeline` (the reranker sees deduped
   candidates) and `dedupe_docs` runs again on the top-3 in both
   `run_question` and the eval script's mirror. Key is (source,
   section, text) — the chunk id itself can't be the key because
   the dense side doesn't carry it in metadata. Deliberately
   exact-chunk only: different windows of one section are NOT
   collapsed (that would risk keeping the wrong window — Q10's
   lesson); collapsing a section is auto-merging's job, item 2.
   Re-run: full eval with explicit outputs so the baseline files
   survive — `python week10_ragas_eval.py --no-rebuild
   --samples-out eval_dedupe_samples.json --scores-out
   eval_dedupe.csv --log-out eval_dedupe_log.txt`. Re-run pending.
   Result Dec 6 (eval_dedupe.csv): no measurable change — aggregates
   faithfulness 0.692→0.704, relevancy 0.442→0.427, precision
   0.550→0.550, recall 0.667→0.600, all within the judge's wobble.
   Decisive check: the retrieved top-3 contexts are IDENTICAL to the
   baseline for all 15 questions. The duplicates in the top-3 were
   different windows of the same section, not exact copies — so
   exact-chunk dedupe had nothing to collapse there. Per-question
   swings are judge noise: Q6 faithfulness flipped 1.0→0.0 and Q14
   recall 1.0→0.0 with identical responses and identical contexts.
   Dedupe is harmless but a no-op at top-3 on this corpus; the
   duplicate problem is section-level, which is auto-merging's job
   (item 2). Dedupe run cost: judge $0.6082 (186,417 in / 23,537
   out), pipeline $0.0834, combined $0.6916.
   Cleanup Dec 6 (his call): the top-3 dedupe was removed — dedupe
   lives before the reranker only. Deduplicating after the reranker
   can only shrink the generator's evidence (3 → 2 or 1); deduping
   the candidates lets the reranker fill all three slots with
   distinct chunks. No re-run needed: the removed code never fired
   (all 15 questions kept 3 contexts in the dedupe run).
   Correction Dec 6 (Q6 diagnostic): the ensemble already collapses
   exact copies — it returned 17 candidates (dense 10 + BM25 10, 3
   shared) and dedupe_docs removed 0. The Nov 25 claim that
   LangChain doesn't dedupe across sub-retrievers was wrong: the
   "duplicates" were always different windows of one section, never
   the same chunk twice. Dedupe was a no-op at both levels.
2. **Auto-merging** — retrieve window chunks, return the parent
   heading section as the context. Re-run Q1, Q6, Q9, Q10 and
   re-score. The Q10 fix, and the strongest Week 9 evidence for it.
   Q6 diagnostic Dec 6: the verdict IS in the candidate pool — at
   fused rank 12, via a Phase 1 neighbor window whose window_text
   contains the verdict (win2, the chunk whose own text has it, is
   not in the pool). The reranker is Q6's failure point: it scores
   the 2-sentence chunk, while the generator sees the 6-sentence
   window — the rank-12 window's text doesn't look like an answer,
   so code stays in the top-3. Consequence: top-3-only merging
   (expand after reranking) CANNOT fix Q6 — the Phase 1 window
   isn't in the top-3. Only candidate-stage merging (expand to
   parents before reranking) could — or, more surgically, reranking
   on the window_text the generator actually sees. Note: parent
   sections may exceed the cross-encoder's 512-token limit (Phase 1
   is ~11 windows).
   Token-limit check Dec 6 (his question): candidate-stage merging
   WOULD exceed it — measured on the local mirror, passage budget
   ~495 tokens after the query: Phase 1 ~1,108 tokens, Phase 2
   ~2,090, week5 module ~1,212, week4 module ~672, routing module
   ~630 — 5 of Q6's 12 candidate parents over. It would not crash
   (the cross-encoder truncates to the first ~495 tokens), but the
   reranker would score truncated passages: Phase 1's verdict sits
   ~240 tokens in, so it survives, but the signal is diluted by the
   section's other content, and other sections' key sentences could
   be cut entirely. The generator would also receive 3 long sections
   as context. So literal parent-section merging is too coarse for
   this corpus; the alternatives are reranking on the window_text
   (6 sentences, ~100-150 tokens, no truncation) — chosen Dec 6,
   his call, see item 8 — or capped merging (expand to ~400 tokens
   max).
   Built Dec 6 (his call) as capped merging: `MergeRetriever` in
   `week9_rag_app.build_pipeline` expands each deduped candidate
   toward its parent section (a <=~400-token span centered on the
   chunk, title prepended) BEFORE reranking, so the reranker scores
   the expanded passage and the generator sees it too (both
   page_content and metadata window_text are replaced, so
   expand_to_windows yields the same text). The section map is
   built from the collected docs — no corpus or collection change,
   so the re-run uses --no-rebuild. Verified offline on the local
   mirror: the Q4 opening-window chunk expands to a passage that
   contains the tool list, and the Q6 rank-12 Phase 1 window
   expands to a passage that contains "routing lost", both inside
   the cap. Re-run:
   `python week10_ragas_eval.py --no-rebuild --samples-out
   eval_merge_samples.json --scores-out eval_merge.csv --log-out
   eval_merge_log.txt`. Watch Q4 and Q10 (window failures) and
   Q6/Q9 (verdict in parent). Re-run pending.
   Result Dec 6 (eval_merge.csv): merging fixed Q4 and Q10 — Q4
   now lists all three tools (faithfulness 1.0, precision/recall
   0→1.0), Q10 now names multi-qa as the winner with the 4/5 vs
   3/5 vs 3/5 scores (recall 1.0). But it broke Q5 and Q15, both
   correct in every previous run: Q5's top-3 lost the "How it
   works" chunk (the reranker preferred short merged passages over
   its long diluted one) and Q15's top-3 lost the $0.047 figure
   (the retrieved Phase 2 spans sit in the Week 8 part of the
   section; the figure is at the end). And Q6/Q9 still miss — no
   Phase 1 passage in either top-3; the carries-over section's
   merged passages still win. Hand verdict still 11/15 (six runs
   in a row), composition changed: fixed 2, broke 2. Aggregates:
   faithfulness 0.817 (+0.125 vs baseline, highest yet), relevancy
   0.495, precision 0.656 (down from the filter's 0.767 — longer
   passages dilute precision, as expected), recall 0.633. Judge
   cost: $0.7126 (217,488 in / 27,762 out), pipeline $0.1064,
   combined $0.8190.
3. **Generator prompt + abstention calibration** — instruct the
   generator to use only chunks that actually answer the question
   (Q2's filler bullet), and soften the grounding rule so a
   one-line description counts as an answer (Q4's false
   abstention). Both are prompt changes; do them together and
   re-run Q2 + Q4.
   Built Dec 6 (his call): two new rules in `GENERATION_PROMPT`
   (week9_rag_app.py; the eval script imports the same prompt, so
   one change covers both). (1) Answer ONLY from passages that
   actually state the fact asked for — a passage that merely
   mentions a keyword without stating the answer does not count.
   (2) A short statement counts: a one-line description of each
   item is enough when the question asks what something is or does.
   Q2's filler is already gone (the window run fixed it by
   retrieval), so the re-run's real targets are Q4 (should now
   answer from the one-line tool list) and Q6 (should abstain on
   the carries-over lesson instead of answering from it — the
   window run's new wrong-answer shape). Full re-run, not just
   Q2/Q4/Q6: the softened rule must not flip the correct
   abstentions (Q9/Q10/Q11) into wrong answers. Re-run:
   `python week10_ragas_eval.py --no-rebuild --samples-out
   eval_calib_samples.json --scores-out eval_calib.csv --log-out
   eval_calib_log.txt`. Re-run pending.
   Result Dec 6 (eval_calib.csv): contexts identical to the window
   run on all 15 (a pure generation experiment), hand verdict
   unchanged at 11/15. Aggregates: faithfulness 0.692→0.622
   (−0.070, the biggest move yet — down), relevancy 0.442→0.526
   (+0.084), precision 0.550→0.628 (+0.078), recall 0.667→0.700
   (+0.033). But the moves are judge noise, not real change: Q4
   STILL abstains — the softened rule did not fix its primary
   target (third abstention in three runs, despite the one-line
   tool list sitting at rerank #2); Q6 still answers wrongly, now
   hedged ("the passages state only the lesson, not the results...
   the lesson is...") — the "use only answering chunks" rule did
   not produce an abstention, and the relevancy gain (0→0.614) is
   the metric rewarding an engaging wrong answer. Q9/Q10 still
   abstain correctly — the softened rule did not flip them. Q11
   abstains with an explanation (not a regression). The
   faithfulness drop is noise: Q7's correct answer scored
   1.0→0.571 and Q10's bare abstention 0.625→0.000 with the same
   evidence. Conclusion: prompt calibration alone does not fix Q4
   or Q6; the fixes have to be retrieval-side (Q4: the
   question-listing chunk polluting the top-3 — item 4; Q6/Q10:
   getting the verdict/right window into the top-3 — item 2's
   capped merging). Judge cost: $0.6476 (188,212 in / 27,120 out),
   pipeline $0.0872, combined $0.7348.
   Correction Dec 6 (filter run): Q4 is a WINDOW failure, not a
   generation failure — the retrieved week4 module window never
   contains the tool names, so the generator's abstention was
   correct given its evidence. This calibration fix was aimed at
   the wrong layer for Q4.
4. **Question-restating filter** — his note's new item: the
   test-questions sections restate the questions and confuse the
   reranker (the question-listing chunk hit rerank #1 on Q1–Q4).
   Try excluding those sections from the corpus and re-run Q1–Q4.
   Built Dec 6 (his call): `collect_docs` in week9_rag_app.py
   skips any .md section whose title starts with "test questions"
   or "test queries" (case-insensitive) and prints the excluded
   titles, so the run output shows the filter is active. The .py
   test_* docstrings (test_routes, test_tools) are real sources
   and stay — Q4's answer depends on the test_tools docstring.
   Verified locally: the pattern catches the Week 4, 5, 7 and 8
   test-questions sections and nothing else (no other section
   title starts with those words). In his corpus the Week 8 spec
   is absent (Nov 24 check), so expect 102 → 99 docs, and the
   exclusion line should name the Week 4, 5 and 7 sections. The
   corpus changes, so the re-run must rebuild (--rebuild, not
   --no-rebuild). Re-run:
   `python week10_ragas_eval.py --rebuild --samples-out
   eval_filter_samples.json --scores-out eval_filter.csv --log-out
   eval_filter_log.txt`. Watch Q1–Q4 (spec's focus) — does the
   question-listing chunk leave the top-3, and does Q4 finally
   answer? — plus Q6/Q9, whose questions the Week 8 listing also
   restates. Re-run pending.
   Result Dec 6 (eval_filter.csv): the filter worked — zero
   test-listing chunks in any top-3 (the Week 7 "Test queries"
   chunk had hit rerank #1 on Q1–Q4 in every run), and context
   precision jumped to 0.7667 (+0.217 vs baseline 0.5500, the
   first aggregate move clearly beyond the judge's wobble; Q1/Q2/
   Q3/Q5 precision all 1.000). Faithfulness 0.7339 and relevancy
   0.5341 are also the highest yet; recall 0.6333 slipped
   (−0.033, within wobble — Q8's recall flipped 1.0→0.0 on
   identical contexts). But the hand verdict is still 11/15:
   Q4 STILL abstains, Q6 still answers from the lesson, Q9/Q10
   still abstain. The filter did not fix Q4 — and the run
   revealed why: Q4's retrieved week4 module window is the
   docstring's OPENING sentences and never contains the tool
   names (verified: no retrieved context mentions calculator/
   web_search/current_datetime). The generator's claim that
   "none of them names the tools" is TRUE of its evidence.
   CORRECTION: Q4 is a WINDOW failure, not a generation failure
   — the Week 9 diagnosis ("the generator judged the one-line
   tool list too thin") was wrong; the generator never saw the
   tool list. The calibration fix (item 3) was aimed at the
   wrong layer for Q4 and could not have worked. Q4 now joins
   Q10 as a window failure: the fix is getting the right window
   (or parent) to the generator — item 2's capped merging.
   Judge cost: $0.6904 (198,491 in / 29,341 out), pipeline
   $0.0888, combined $0.7792.
5. **Weight tuning** — rerun the hybrid stage at 0.5/0.5 and
   0.7/0.3 on Q1, Q6, Q9. Turns the 0.6/0.4 starting point into a
   measured choice.
   Checked Dec 10 (his call) and NOT run: the weights are dead
   knobs in this pipeline. LangChain source verified Dec 10
   (master): `EnsembleRetriever` returns ALL unique candidates
   sorted by RRF with no truncation, and `CrossEncoderReranker`
   scores every input document and keeps its own top 3 by
   cross-encoder score — so the weights only reorder a list the
   reranker fully re-scores. The top-3 set cannot change, so no
   answer can change. Running the two re-runs would only confirm
   the no-op (~$1.60). Skipped unless he wants the empirical
   confirmation.
6. **Framework splitters** — rebuild the same corpus with
   LlamaIndex's `SentenceWindowNodeParser` + `MarkdownHeaderTextSplitter`
   and compare ranks against the hand-rolled Week 9 run. Biggest
   rebuild; last.
   Built Dec 10 (his call): `collect_docs_fw` +
   `framework_window_chunks` in `week9_rag_app.py` (same chunk-dict
   shape as the hand-rolled path, separate collection
   `notes_window_mpnet_fw`), `--framework` flag in the app and in
   `week10_ragas_eval.py` (outputs default to `eval_fw_*`). Verified
   Dec 10 against the real libraries: 1 sentence per node (vs 2),
   +/-3-sentence window (vs +/-2), ~2x as many retrieval units
   (1,187 vs 576 chunks on the workspace mirror) with a comparable
   window (mean ~771 chars vs ~715); the heading split reproduces
   the hand-rolled sections exactly (identical 153 doc titles on
   the mirror); the .py docstring harvest has no framework
   equivalent and stays custom; node texts over 450 chars are
   hard-split like the hand-rolled chunker. Notably, Q4's tool
   list and Q6's verdict now sit in a node's OWN text (node 3 of
   the week4 module, node 6 of Phase 1) instead of only in a
   window — the framework may fix both without merging. Needs
   `pip install llama-index-core langchain-text-splitters` plus
   NLTK data (`punkt_tab`, `stopwords` — auto-downloads on first
   use, say it explicitly). Re-run pending:
   `python week10_ragas_eval.py --framework --rebuild` (from
   `RAG_wk10/`; --rebuild because the chunking and collection are
   new). Compare the hand verdict + aggregates against the merge
   run (faith 0.817, rel 0.494, prec 0.656, rec 0.633, hand 11/15).
   Ran Dec 10 (his call): faith 0.841, rel 0.503, prec 0.611,
   rec 0.500, hand verdict 9/15 — WORSE than the merge run.
   Fixed Q5 (answered, though thinner than baseline — no run
   total) but broke Q8 (split only, no tool assignment), Q10
   (abstains — the "Success criteria" sections won over the
   verdict), and Q12 (7/11 but no miss list — the retrieved Phase
   2 spans cut off before it). Q6 still misses: the verdict now
   sits in a node's own text, but the reranker still prefers the
   carries-over lesson. The only aggregate move beyond the
   judge's wobble is context recall 0.633→0.500 — the finer
   chunks retrieve evidence covering fewer of the reference
   facts. Chunking granularity is not the lever for the
   reranker-preference problem. The hand-rolled + merge pipeline
   stays the default; the framework path stays an option
   (`--framework`). Cost: judge $0.7361, pipeline $0.0990,
   combined $0.8351; seven-run eval total now $5.27.
   **Correction + clean re-run, Dec 12:** the Dec 10 run was a
   mixed pipeline — `build_pipeline` hardcoded the hand-rolled
   collection for dense retrieval, so dense read hand-rolled
   chunks while BM25 read framework chunks (found while wiring
   the semantic chunker; fixed the same day, collection name is
   now a parameter). Clean re-run Dec 12 (his call): faith
   0.913, rel 0.546, prec 0.656, rec 0.633, hand verdict
   **12/15** — best of any run; misses Q6, Q9, Q15 only. Vs the
   merge run it fixes Q5; Q8/Q10/Q12 all correct; precision and
   recall match merging exactly, faithfulness is the highest
   recorded. His words: "Framework splitter with wrong hybrid
   model i.e. BM25 using framework and dense using the old hand
   rolled caused the model degradation and got only 9/15 right.
   But fixing the bug and using the framework splitter correctly
   for both BM25 and dense embeddings actually performed better
   than the hand rolled splitting and gave the best performance
   and got 12/15. But a single question improvement is still
   within noise and we should be careful to switch the default
   splitting logic." Q6/Q9 miss in every run — reranker
   preference stands as the lever there. Cost: judge $0.7001,
   pipeline $0.1049, combined $0.8050; eight-run total $6.08.
7. **Embedding-based chunk boundaries (carried over from Week 8,
   his call Nov 26)** — the Week 8 stretch variant: embed each
   sentence with mpnet, split where the cosine similarity between
   neighboring sentences drops. Pick the threshold by looking at
   the similarity distribution first (a fixed number guessed blind
   is the wrong way to do this), then rebuild the corpus with these
   semantic chunks and compare: top-10 ranks on the Week 8
   questions against the three Week 8 strategies, plus the RAGAS
   context precision/recall on the 15 questions. This is the one
   chunking idea Week 8 never tried — heading-based semantic
   chunking won 4/10, fixed-size 5/10, window 6/10; does meaning-based
   splitting beat all three? Last in the order, after the framework
   splitters — it is a new experiment, not a fix to the Week 9
   pipeline, so it only runs if the week still has room.
8. **Rerank on the window text (new, from the Q6 diagnostic —
   doing next, his call Dec 6)** — the reranker scores each
   candidate's 6-sentence window (what the generator sees) instead
   of the 2-sentence chunk. The Q6 failure was exactly this
   mismatch: the rank-12 Phase 1 window's thin text didn't look like
   an answer, while its window contains the verdict. Windows are
   ~100-150 tokens, inside the cross-encoder's budget with no
   truncation — the fix candidate-stage auto-merging couldn't be.
   Re-run Q1, Q6, Q9, Q10 and re-score; the hand verdict on Q6/Q9/
   Q10 is the primary signal (did they get answered?), the
   aggregates supporting. Built Dec 6: `WindowReranker` wraps the
   CrossEncoderReranker in `week9_rag_app.build_pipeline`, mapping
   reranked window-docs back to the original chunk docs. Re-run:
   `python week10_ragas_eval.py --no-rebuild --samples-out
   eval_window_samples.json --scores-out eval_window.csv --log-out
   eval_window_log.txt`. Re-run pending.
   Result Dec 6 (eval_window.csv): retrieval changed on 13/15
   questions (only Q1, Q10 kept identical top-3s), but the hand
   verdict is unchanged at 11/15 and the aggregates moved within
   the wobble (faithfulness 0.692→0.698, relevancy 0.442→0.451,
   precision 0.550→0.606, recall 0.667→0.633). Q2 is the clear win:
   the filler bullet is gone, recall 0.500→1.000, faithfulness
   0.636→1.000. Q11 precision 0.333→1.000. But Q6/Q9/Q10 still
   miss: Q6's top-3 became test_routes + 2× "What Week 3 carries
   over" windows — the rank-12 Phase 1 window still didn't make it
   (the carries-over section is topically tighter; the Phase 1
   window's verdict is diluted by its neighbors) — and the
   generator answered from that lesson instead of abstaining, a
   confident wrong answer replacing an honest abstention. Q9 still
   abstains; Q10's top-3 is identical to baseline and it still
   abstains. Q4 untouched (false abstention). Judge cost: $0.6383
   (191,291 in / 25,575 out), pipeline $0.0922, combined $0.7306.

Each fix gets one line in the report: what changed, which questions
re-ran, and whether the scores moved. A fix that doesn't move the
scores is still a result — say so.

### Step 3: the one-page eval report

`RAG_wk10/eval_report.md`, one page: the four aggregate scores
(baseline vs after fixes), the lowest metric and why, a per-question
table (15 rows: question, the four scores, verdict), the judge
caveat (same-model judge; Ollama spot-check if done), and the
Week 11 carryover (what the eval says to fix next). The report is
the deliverable the schedule doc calls Project 2 — the scores are
the point, not the script.
Done Dec 6, 2026 (his call — report written after five fixes
measured): `RAG_wk10/eval_report.md`, all six runs' aggregates
verified against the CSVs (one correction caught in verification:
merge relevancy is 0.494, not 0.495). Headline: hand verdict 11/15
in every run, composition changed (merging fixed Q4/Q10, broke
Q5/Q15); lowest metric answer relevancy in baseline (0.442) and
final (0.494) — the spec's context-precision prediction was wrong.

## What carries over — and what it does NOT

- **Code-gate, carried over:** citations are still checked in code
  before an answer is shown. The eval adds a second check —
  faithfulness is the gate's automated cousin — but the gate stays,
  because faithfulness is a judge's opinion and the gate is code.
- **No same-model critic — new tension, carried over with eyes
  open:** RAGAS's judge IS an LLM judging the pipeline. If the
  judge is claude-sonnet-5-5, the Week 3 lesson applies directly.
  Note it in the report; the Ollama spot-check is the mitigation.
  The triad is now scored by RAGAS, but the hand check becomes the
  audit: spot-check a few RAGAS verdicts by eye — if the judge
  disagrees with your hand read, trust your hand read and note it.
- **Window chunks + mpnet + hybrid + rerank, carried over:** the
  pipeline under test doesn't change except for the fixes being
  measured. Week 10 measures the pipeline; it doesn't rebuild it.
- **Cost logging per call, carried over — and it matters more
  here:** the judge makes several calls per question per metric,
  so the eval can cost more than the pipeline run itself. Log it
  (Week 9's whole run was ~$0.047; budget the eval separately).
- **What does NOT carry over:** hand-judging as the scorecard. The
  triad moves from a hand-held checklist to RAGAS scores. The rank
  table is gone as an eval — the question is now "what did the
  pipeline score, and which metric was lowest?"

## Success criteria (Week 10 practice spec)

- [x] RAGAS docs read — done Dec 5, 2026: the three exact docs
      pages (evaluate a simple LLM app, evaluate a simple RAG
      system, metrics index) + the 0.4.3 hands-on guide + the
      Anthropic deep dive. Factual Correctness clarified — it
      sits under "Natural Language Comparison", not RAG, and
      compares response vs reference, not vs retrieved context.
- [x] Baseline RAGAS scores for the Week 9 pipeline over the 15
      questions (the Q11 answer, finally) — done Dec 6, 2026:
      faithfulness 0.692, answer relevancy 0.442, context precision
      0.550, context recall 0.667; hand verdict 11/15.
- [x] At least the dedupe + auto-merging fixes tried and re-scored
      (the two highest-value Week 9 fixes) — done Dec 6, 2026:
      dedupe (no measurable change) and capped auto-merging
      (fixed Q4/Q10, broke Q5/Q15). Three further fixes also tried
      and re-scored the same day: rerank on window text, abstention
      calibration, question-restating filter.
- [x] One-page eval report written (`RAG_wk10/eval_report.md`) —
      done Dec 6, 2026: aggregate scores, lowest metric and why,
      per-question table, judge caveat. Framework run added
      Dec 10; clean re-run Dec 12 after the collection bug
      (eight runs, hand 12/15, relevancy still the lowest metric).
- [x] A short note, in your own words, on what the scores said —
      which metric was lowest, whether the fixes moved it, and
      whether you trust the judge — drafted from the numbers
      Dec 10 (his call to mark the week done); framework passage
      in his own words Dec 12, after the clean re-run:
      "Answer relevancy was the lowest metric — 0.442 at baseline,
      0.494 after the fixes. The fixes moved the numbers more than
      the verdict: the filter lifted precision from 0.550 to 0.767,
      and merging lifted faithfulness from 0.692 to 0.817, but the
      hand verdict stayed 11/15 through all of them — merging fixed
      Q4 and Q10 and broke Q5 and Q15. Framework splitter with wrong
      hybrid model i.e. BM25 using framework and dense using the old
      hand rolled caused the model degradation and got only 9/15
      right. But fixing the bug and using the framework splitter
      correctly for both BM25 and dense embeddings actually
      performed better than the hand rolled splitting and gave the
      best performance and got 12/15. But a single question
      improvement is still within noise and we should be careful to
      switch the default splitting logic. I don't fully trust the
      judge: it wobbles about ±0.05 on identical samples, it's the
      same model as the generator, and it scores abstentions badly.
      The hand read is the authority; the judge is supporting
      evidence."

Standing rule (Nov 26): before marking this week done, ask him
whether he wants to do the stretch items — the Step 2 fixes not
yet done. If he asks to carry over, carry them into the Week 11
spec. Never drop a stretch item silently; every topic and challenge
gets done or explicitly carried forward. Dec 10, his call: mark
Week 10 done; the unanswered items carry to Week 11 —
embedding-based chunk boundaries, citation-gate fix (basename +
title), Q6/Q9 reranker-preference (discourse-role signal), and
the merging tradeoff. Nothing dropped.

## What to tell Sunday's check-in (Dec 27, 8pm)

Week 10 closed early Dec 10 (his call) — the four scores, lowest
metric, whether the fixes moved it, and whether he trusts the
judge are in the closing note above and in RAG_wk10/eval_report.md.
The Dec 27 check-in is a confirm-the-carryover check: Week 11
picks up embedding-based chunk boundaries, the citation-gate fix,
and the Q6/Q9 reranker-preference question.

## Timing note

Light week by design — Cancun Dec 20–27. Read on the plane, run
the eval script in short sessions; the script does the long work.
If the week fills up, the baseline scores + report are the
deliverable and the fixes wait for Week 11. Nothing here is
allowed to eat the trip.
