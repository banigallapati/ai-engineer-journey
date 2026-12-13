# Week 10 — RAGAS eval report (Project 2)

Pipeline: the Week 9 RAG app (sentence-window chunks + mpnet, hybrid dense + BM25 fused by RRF, cross-encoder rerank to top 3, claude-sonnet-5-5 generation) over 15 questions — the 11 Week 9 questions verbatim plus 4 new ones about the Week 9 run. Eight scored runs, Dec 6–12, 2026: the baseline plus one run per Step 2 fix, the framework-splitters run (Dec 10), and its clean re-run (Dec 12, after a collection bug was found in the Dec 10 run — see the correction below). A ninth run (Dec 12) tested embedding-based semantic chunk boundaries as Week 11 carryover 1, and a tenth (Dec 12) re-ran it with capped merging to separate the chunking from the missing span. Scores are RAGAS legacy `evaluate()` with a claude-sonnet-5-5 judge (mpnet embeddings). Hand verdicts are by hand; the judge's numbers are supporting evidence (see the caveat).

## Aggregate scores (mean of 15)

| run | faithfulness | answer relevancy | context precision | context recall | hand verdict |
|---|---|---|---|---|---|
| baseline | 0.692 | 0.442 | 0.550 | 0.667 | 11/15 |
| + dedupe | 0.704 | 0.427 | 0.550 | 0.600 | 11/15 |
| + rerank on window text | 0.698 | 0.451 | 0.606 | 0.633 | 11/15 |
| + abstention calibration | 0.622 | 0.526 | 0.628 | 0.700 | 11/15 |
| + question-restating filter | 0.734 | 0.534 | 0.767 | 0.633 | 11/15 |
| + capped auto-merging | 0.817 | 0.494 | 0.656 | 0.633 | 11/15 |
| + framework splitters (Dec 10, mixed pipeline — see correction) | 0.841 | 0.503 | 0.611 | 0.500 | 9/15 |
| + framework splitters (clean re-run, Dec 12) | 0.913 | 0.546 | 0.656 | 0.633 | 12/15 |
| semantic boundaries, no merging (Dec 12) | 0.698 | 0.442 | 0.561 | 0.467 | 8/15 |
| semantic boundaries + merging (Dec 12) | 0.755 | 0.526 | 0.622 | 0.600 | 10/15 |

The hand verdict is 11/15 in every run through merging — but the composition changed: merging fixed Q4 and Q10 and broke Q5 and Q15. The framework-splitters run dropped it to 9/15: it fixed Q5, but broke Q8, Q10, and Q12.

**Correction (Dec 12, 2026): the framework run was a mixed pipeline.** `build_pipeline` hardcoded the hand-rolled collection name for dense retrieval, so that run's dense side read hand-rolled window chunks while BM25 read framework chunks. The 9/15 and the recall drop are therefore not a clean measurement of the framework chunking, and the conclusions drawn from them below (granularity is not the lever; hand-rolled + merge stays default) are provisional pending a clean re-run. The bug is fixed (collection name is now a parameter, passed by both call sites); the other six runs are unaffected — they all used the hand-rolled collection for both build and read. **Clean re-run, Dec 12 (his call): faithfulness 0.913, relevancy 0.546, precision 0.656, recall 0.633, hand verdict 12/15** — the best hand verdict of any run (merge run 11/15; misses Q6, Q9, Q15, with Q5 fixed vs merging and Q8/Q10/Q12 all correct). Precision and recall exactly match the merge run; faithfulness is the highest recorded (+0.096 over merging, beyond the judge's ±0.05 wobble). The Dec 10 conclusion reverses: framework chunking is not worse than hand-rolled — on this evidence marginally better, within one question of noise. Q6/Q9 still miss, as in every run; that part of the conclusion (reranker preference, not granularity or recall) stands. Eight-run eval total $6.08.

## Lowest metric: answer relevancy

Lowest in the baseline (0.442) and still lowest after all five fixes (0.494). The spec predicted context precision would be lowest; it was wrong — precision rose to 0.767 with the filter. Relevancy is low because abstentions score 0 on it: the metric generates questions from the response, and "Not in the docs." generates nothing. The baseline had 5 abstentions (Q4, Q6, Q9, Q10, Q11); the merge run has 4 (Q5, Q9, Q11, Q15); the clean framework run has 3 (Q9, Q11, Q15). Even on answered questions only, relevancy trails the other metrics — merge run 0.674 vs faithfulness 0.873, precision 0.803, recall 0.773 (baseline 0.663 vs 0.789 / 0.792 / 0.900). Q6's wrong answer drags it down further. In the contaminated Dec 10 framework run, context recall (0.500) appeared lowest — an artifact of the mixed pipeline (see the correction above); in the clean re-run relevancy (0.546) is lowest again, though the highest relevancy of any run.

## Per-question scores (baseline → merge → framework, clean re-run) and hand verdict

F/R/P/R = faithfulness / answer relevancy / context precision / context recall. The framework column is the clean Dec 12 re-run; the verdict column is its hand verdict, and the notes say what changed vs the merge run. (The contaminated Dec 10 framework scores are in the correction note above, not this table.)

| Q | question | baseline | merge | framework (clean) | verdict |
|---|---|---|---|---|---|
| 1 | failed tool call | 0.80/0.87/0.58/1.00 | 1.00/0.81/0.50/1.00 | 1.00/0.84/0.50/1.00 | ✓ |
| 2 | code-gate | 0.64/0.75/0.33/0.50 | 1.00/0.83/1.00/1.00 | 1.00/0.72/1.00/1.00 | ✓ |
| 3 | "Thought" refusal | 1.00/0.46/0.50/1.00 | 1.00/0.17/1.00/1.00 | 0.67/0.32/1.00/1.00 | ✓ |
| 4 | Week 4 tools | 0.00/0.00/0.00/0.00 | 1.00/0.79/1.00/1.00 | 1.00/0.89/1.00/1.00 | ✓ (fixed by merging; stays fixed) |
| 5 | cost logging | 0.83/0.54/1.00/1.00 | 0.00/0.00/0.00/0.00 | 1.00/0.72/0.50/0.00 | ✓ (fixed vs merging; thinner than baseline — no run total) |
| 6 | routing verdict | 1.00/0.00/0.00/0.00 | 0.50/0.58/0.00/0.00 | 0.83/0.52/0.00/0.00 | ✗ (lesson, not verdict) |
| 7 | empty response | 0.62/0.68/1.00/1.00 | 0.86/0.56/1.00/1.00 | 1.00/0.74/1.00/1.00 | ✓ |
| 8 | static/dynamic split | 1.00/0.41/1.00/1.00 | 1.00/0.39/1.00/1.00 | 1.00/0.40/1.00/1.00 | ✓ (split + all three tools) |
| 9 | evaluator-optimizer check | 0.00/0.00/0.00/0.00 | 0.83/0.00/0.00/0.00 | 0.86/0.00/0.00/0.00 | ✗ (abstains) |
| 10 | Week 7 models | 0.50/0.00/0.00/0.00 | 0.70/0.76/0.33/1.00 | 1.00/0.67/0.50/1.00 | ✓ (multi-qa 4/5 verdict) |
| 11 | RAGAS scores | 1.00/0.00/0.33/1.00 | 0.82/0.00/1.00/1.00 | 0.86/0.00/1.00/1.00 | ✓ (correct abstention) |
| 12 | Week 9 score | 1.00/0.82/0.50/1.00 | 1.00/0.80/1.00/1.00 | 0.73/0.72/0.33/1.00 | ✓ (7/11; misses derived by elimination) |
| 13 | gate catch | 0.67/0.52/1.00/0.50 | 0.75/0.88/1.00/0.50 | 0.75/0.81/1.00/0.50 | ✓ |
| 14 | auto-merging why | 1.00/0.80/1.00/1.00 | 0.80/0.85/1.00/0.00 | 1.00/0.83/1.00/0.00 | ✓ |
| 15 | Week 9 cost | 0.33/0.77/1.00/1.00 | 1.00/0.00/0.00/0.00 | 1.00/0.00/0.00/0.00 | ✗ (abstains) |

## What each fix did

- **Dedupe** (exact-chunk, before reranker): no measurable change — the retrieved top-3 was identical on all 15 questions. The ensemble already collapses exact copies; the "duplicates" were different windows of one section.
- **Rerank on the window text**: retrieval changed on 13/15, but the verdict didn't move. Q2's filler bullet disappeared (recall 0.50→1.00). Q6's rank-12 Phase 1 window still didn't make the top-3 — the carries-over section won instead, and the generator answered from that lesson rather than abstaining.
- **Abstention calibration** (prompt: answer only from passages that state the fact; a one-line description counts): contexts identical to the window run, verdict unchanged. Q4 still abstained — the prompt couldn't fix it, because the evidence never contained the answer (see below).
- **Question-restating filter** (test-questions sections out of the corpus): precision 0.550→0.767, the first aggregate move clearly beyond the judge's wobble; the listing chunks left every top-3. It also revealed Q4's true cause: a window failure, not a generation failure — the retrieved week4 module window never contains the tool names.
- **Capped auto-merging** (~400-token span of the parent section, before reranking): fixed Q4 (all three tools) and Q10 (multi-qa wins, 4/5 vs 3/5 vs 3/5) — but broke Q5 and Q15, both correct in every earlier run: the longer passages diluted the focused evidence and changed the reranker's picks. Q6/Q9 still miss; no Phase 1 passage reached either top-3.
- **Framework splitters** (MarkdownHeaderTextSplitter + SentenceWindowNodeParser, 1 sentence per node, +/-3-sentence window, ~2x as many units, separate collection): the Dec 10 run (hand 9/15, recall 0.500) was a mixed pipeline — dense retrieval read the hand-rolled collection because `build_pipeline` hardcoded its name (see the correction above). Clean re-run Dec 12: hand verdict 12/15, the best of any run — Q5 fixed vs merging (answered, though thinner than the baseline, no run total), Q8/Q10/Q12 all correct, misses Q6/Q9/Q15 only. Precision and recall match the merge run exactly; faithfulness 0.913 is the highest recorded. Framework chunking is not worse than hand-rolled — marginally better on this evidence, within one question of noise, so the default doesn't switch on this alone (his call). Q6 still misses: the verdict sits in a node's own text, but the reranker still prefers the carries-over lesson — reranker preference, not granularity, is the lever there.
- **Semantic boundaries** (Week 11 carryover 1, Dec 12: mpnet sentence embeddings, split where adjacent cosine similarity < 0.119 — the p10 of the measured distribution over 99 docs / 524 sentences / 425 pairs, mean similarity 0.306; tiny chunks merged into a neighbor, over-gate chunks split at their weakest internal boundary; capped merging deliberately skipped to isolate the chunking): hand verdict 8/15, the worst of the three chunkings — correct Q1, Q2, Q3, Q5, Q7, Q8, Q11, Q13; misses Q4, Q6, Q9, Q10, Q12, Q14, Q15. Context recall 0.467 is the lowest of any run: topic-sized chunks with no window expansion and no merged span give the generator thinner evidence. The Q4/Q10 window failures return without merging, Q12 abstains for the first time, and Q14 gives only the process answer (carried finding, priority list) without the Q10 wrong-window reason. Caveat: this run changed two things vs the merge/framework runs (chunking and no merging), by design. It establishes that semantic boundaries alone don't match window+merge or framework+merge. Cost: judge $0.6159, pipeline $0.0750, combined $0.6910.
- **Semantic boundaries + merging** (Dec 12 follow-up, his call: `--semantic --merge`, same collection, merging forced on): hand verdict 10/15 — correct Q1, Q2, Q3, Q4, Q7, Q8, Q10, Q11, Q13, Q14; misses Q5, Q6, Q9, Q12, Q15. Merging recovered most of the loss (8/15 → 10/15: Q4, Q10, Q14 fixed by the span, Q12 partially — 7/11 with three of four misses named), so the bigger share of the semantic-alone loss was the missing span, not the boundaries. But semantic + merging still trails hand-rolled + merging (11/15, by Q12) and framework + merging (12/15, by Q5 and Q12); faithfulness 0.755 vs 0.817 / 0.913, recall 0.600 vs 0.633 / 0.633. Q5 breaks under merging here as in the hand-rolled merge run — only framework + merging kept it, so the merging tradeoff is chunking-dependent. Ranking with merging held constant: framework ≥ hand-rolled > semantic, by one to two questions — within or near noise; the default doesn't switch. Cost: judge $0.6873, pipeline $0.1005, combined $0.7878; ten-run total $7.56.

## Judge caveat — read this before trusting a number

- The judge is the same model as the generator (claude-sonnet-5-5), so self-preference bias applies. The Ollama qwen2:7b second judge was run Dec 10 on the merge samples: it agrees with Sonnet on faithfulness (0.733 vs Sonnet's 0.762) and roughly on relevancy (0.443 vs 0.502), but context precision came back nan on all 15 questions — the metric's structured output doesn't parse from the weaker model — and recall was 0.857 vs Sonnet's 0.600, because qwen defaults to 1.0 (it scored recall 1.0 on the Q5 abstention and the Q6 wrong answer). The weak judge can do the free-form metric (relevancy) and partly faithfulness; it cannot do the structured ones.
- The judge wobbles run to run, more than most fix effects: Q1 faithfulness 0.889 (smoke test) → 0.800 (full baseline); Q10's bare abstention scored faithfulness 0.500, 0.625 and 0.000 across runs; Q8's recall flipped 1.000→0.000 on identical contexts; Q6 and Q9 gave identical responses but faithfulness 1.0 vs 0.0 in the baseline. Re-scoring the identical merge samples with Sonnet moved faithfulness 0.817→0.762 and recall 0.633→0.600 — a ±0.05 wobble on the same judge and the same samples. Only the filter's precision move (+0.217), the merge's faithfulness move (+0.125), and the clean framework run's faithfulness (+0.096 over merging) clearly exceed it. (The Dec 10 framework recall drop, -0.133, was an artifact of the mixed pipeline, not a judge signal.)
- The metrics are unreliable on abstentions: all five baseline abstentions score 0 on relevancy, and Q11's correct abstention scored recall 1.0. The hand read is the authority for abstentions — and for the verdict overall. A fix counts as working only if the hand verdict changes AND the aggregates move beyond the wobble.

## Cost

Judge $6.6364 across the ten runs (0.5999 + 0.6082 + 0.6383 + 0.6476 + 0.6904 + 0.7126 + 0.7361 + 0.7001 + 0.6159 + 0.6873); pipeline generation $0.9195 (0.0821 + 0.0834 + 0.0922 + 0.0872 + 0.0888 + 0.1064 + 0.0990 + 0.1049 + 0.0750 + 0.1005). Combined total $7.56. The judge costs ~7x the pipeline run it scores. The second-judge run (Dec 10) re-scored the merge samples with Sonnet once more before qwen; its judge cost wasn't recorded here. Qwen itself runs locally and costs nothing.

## Week 11 carryover

- Q6/Q9: the verdict is in the candidate pool (fused rank 12) but the reranker prefers the carries-over section. Both framework runs confirm the lever is reranker preference, not recall or granularity — the verdict sits in a node's own text and still doesn't reach the top 3. A discourse-role signal is the open question.
- Weight tuning: checked Dec 10 and skipped — the weights are dead knobs in this pipeline (the ensemble returns all candidates untruncated and the reranker re-scores them all), so the top-3 set cannot change.
- Merging is a tradeoff: it fixes window failures (Q4, Q10) and breaks focused-fact questions (Q5, Q15). Candidates: a tighter cap, merge-only-when-needed, or scoring both the chunk and the merged passage.
- Framework splitters are done (clean re-run Dec 12): hand verdict 12/15 vs 11/15 for the hand-rolled + merge pipeline, faithfulness highest recorded. One question is within noise, so the default doesn't switch on this alone (his call); the framework path stays an option (`--framework`).
- Embedding-based chunk boundaries: done Dec 12 as Week 11 carryover 1 — threshold 0.119 (p10 of the measured similarity distribution), hand 8/15 without merging, 10/15 with merging (follow-up run, his call). Merging recovered most of the loss, so the missing span mattered more than the boundaries; with merging held constant the ranking is framework (12/15) ≥ hand-rolled (11/15) > semantic (10/15).
- Citation-gate fix (match basename + title) — queued, untested; the gate still false-alarms on bare-filename citations (Q1, Q7 in the final run).
