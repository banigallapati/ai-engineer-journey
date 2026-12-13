# AI Engineer (Agents) — Learning Schedule

**Pace:** 5 hrs/week · **Start:** Mon Oct 19, 2026 · **Target finish:** Jun 12, 2027 (34 weeks, ~170 hrs)
**You:** ML basics ✓ · strong math ✓ · strong Python ✓ · no big projects yet
**Goal:** expert AI engineer who builds agents and multi-agent systems that talk to each other

**Weekly rhythm (suggested):** two 1.5-hr weeknight sessions + one 2-hr weekend block.

**Cost: $0.** Every resource below is free. The only justifiable spend in the entire plan is ~1 month of DeepLearning.AI Pro (~$30) if you want Andrew Ng's certificate on your profile — the free material teaches more.

**How to use this doc:** each week lists what to **Watch**, what to **Read**, and what to **Practice**. The practice item is the real work — reading/watching without building doesn't count toward the 5 hours.

---

## Phase 0 — Foundations sprint (Wks 1–2 · Oct 19–Nov 1)
*Agents are async, typed, API-driven programs. This is the tooling layer everything else sits on.*

**Week 1 (Oct 19–25): Python asyncio**
- Watch: Corey Schafer, "Python Tutorial: AsyncIO — Complete Guide to Asynchronous Programming with Animations" (1h42m) — https://www.youtube.com/watch?v=oAkLSJNr5zY
- Read: Real Python, "Python's asyncio: A Hands-On Walkthrough" — https://realpython.com/async-io-python/
- Practice: take a script that fetches 10 URLs sequentially with `requests` and rewrite it with `aiohttp` + `asyncio.gather`. Measure the speedup. Then add `asyncio.Semaphore` to cap concurrency at 5.

**Week 2 (Oct 26–Nov 1): Pydantic + LLM APIs**
- Watch: 3Blue1Brown, "Attention in transformers, visually explained" (~20 min) — https://www.youtube.com/watch?v=aircAruvnKk
- Read: Pydantic v2 docs (docs.pydantic.dev) — BaseModel, Field, validators; plus the OpenAI or Anthropic API quickstart (pick one provider and stick with it for the whole plan)
- Practice: ✅ **Phase milestone** — an async script that sends 5 prompts concurrently to the LLM API and parses every response into a Pydantic model (use `response_format` / structured outputs). Log tokens used and cost per call.

## Phase 1 — How agents think (Wks 3–6 · Nov 2–29)
*Learn the patterns before the frameworks. Build a ReAct agent by hand.*

**Week 3 (Nov 2–8): The canonical essay + prompting** ✅ **COMPLETE Nov 7, 2026**
- Read: Anthropic, "Building Effective Agents" — https://www.anthropic.com/engineering/building-effective-agents (the most important 30 minutes in the field; teaches when NOT to over-engineer)
- Read: your provider's prompt-engineering docs (Anthropic: docs.anthropic.com prompt engineering section; OpenAI: platform.openai.com/docs/guides/prompt-engineering)
- Practice: ✅ implement 3 of the essay's workflow patterns in raw Python — prompt chaining (outline → check → write), routing (classifier → specialist), and evaluator-optimizer (generator + critic loop). All three run live Nov 7 against real meal logs. Verdict, in his own words: "In this example chaining is sufficient and worked as expected." Evidence: chaining's code gate caught a bad outline; routing lost to the single-prompt baseline on every meal; the evaluator-optimizer's same-model critic passed a flawed draft.

**Week 4 (Nov 9–15): Agent fundamentals** ✅ **COMPLETE Nov 12, 2026**
- Watch/Read: Hugging Face AI Agents Course, Unit 1 — tools, thoughts, actions, observations, chat templates — https://huggingface.co/learn/agents-course/unit1/introduction (note: the schedule previously linked unit0 here, which is onboarding only — corrected to unit1)
- Practice: ✅ define 3 tools as plain Python functions (calculator, web search via DuckDuckGo's free API, current datetime). Write a tool-calling loop: LLM picks a tool → you execute it → feed the observation back. No framework. Unit 1 done + Certificate of Fundamentals earned; first smolagents agent (Alfred: current time + image generator) published at https://huggingface.co/spaces/banigallapati/First_agent_template; all three hand-rolled test questions run live (Q1 calculator + datetime, Q2 search-only — headings needed a fetch tool, model stated its limits honestly, Q3 all three tools in order, clean pass). Verdict, in his own words: the loop helped in all 3 cases; static knowledge the model can answer directly, but for dynamic knowledge the agent must interact with the environment — tools are a must.

**Week 5 (Nov 16–22): ReAct, hand-rolled** ✅ **COMPLETE Nov 13, 2026** (started early Fri Nov 13)
- Read: the ReAct paper's core loop — https://arxiv.org/abs/2210.03629 — read §1–§2 (the method); skim §3–§4 (the experiments: HotpotQA/FEVER, ALFWorld/WebShop) for the result tables and failure analysis. There is no separate "Evals" section — §§3–4 are the evaluation. Main paper ~9 pages; the 33-page PDF is mostly appendices (prompts, trajectories) — reference, not reading.
- Practice: ✅ build the full ReAct loop from scratch — Thought → Action → Observation, with max-iterations guard, error handling, and a transcript log. Test it on 5 multi-step questions (e.g., "What was the population of the city where the 2024 Olympics were held, doubled?"). All five run live Nov 13. Two live bugs found and fixed the same day: an empty model response wrongly treated as a finished answer (now retried once, then a named error), and the word "Thought" in the system prompt triggering `reasoning_extraction` refusals from Q3 on (prompt re-worded by Giridhar as "short notes to the user", now verbatim in the starter). Verdict, in his own words: Q1 reasoning picked the latest Paris population from multiple hits; Q5 the agent changed plan after empty results and re-searched with "2024 city proper" queries — without reasoning and observation the model could have hallucinated from memory. "This framework is very powerful." Stretch also done Nov 13: Q6 (the Week 4 Q2 headings question) retried with `--question 6 --fetch` — listed all current Unit 1 sections from the live page, closing the Week 4 Q2 gap.

**Week 6 (Nov 23–29): Polish Project 1 (Thanksgiving week — light)** ✅ **COMPLETE Nov 13, 2026** (done early, ahead of the holiday week)
- Practice: ✅ **Project 1 done** — harden your ReAct agent (timeouts, retries, clean logging), push to GitHub with a README explaining the loop. No new material this week; the holiday week is for finishing. Done Nov 13: README added and committed (ca27758, "Add README for Week 5 ReAct starter"); ReAct_wk5/ holds README.md + week5_react_starter.py. Hardening was already in the starter: fetch 20s timeout, empty-response retry, transcript logging.

## Phase 2 — RAG (Wks 7–10 · Nov 30–Dec 27)
*Grounding agents in real data. Evals start here and never stop.*

**Week 7 (Nov 30–Dec 6): Embeddings + vector DB** — COMPLETE Nov 15, 2026 (started early Nov 14, finished before Thanksgiving week)
- Read: Chroma docs — getting started (https://docs.trychroma.com/docs/overview/getting-started — note: the old docs.trychroma.com/getting-started URL is a 404, corrected Nov 14); sentence-transformers docs (sbert.net) for local embeddings
- Practice: collect ~100 documents (your own notes, docs, anything). Embed them, store in Chroma, and build a cosine-similarity search notebook. Experiment: same query, different embedding models — compare top-5 results by hand.
- Results: ✅ 3-model × 5-query experiment run Nov 15 — multi-qa 4/5, mpnet 3/5, MiniLM 3/5. Winners by question: Q1 mpnet, Q2 MiniLM, Q3 mpnet and multi-qa, Q4 multi-qa, Q5 mpnet only. Verdict: no single model wins everything; rank matters more than hit-or-miss. His insight, in his own words: "At least one Model disagreed in all the questions except the 1st one. If we take 2nd question simple key word search does not full explain what the code gating is. It is explained in the week3-practice-workflows.md simple key word search points to different parts of the code." Notebook: RAG_wk7/week7_embeddings_notebook.ipynb (12 cells; persistent Chroma, cosine set explicitly, embeddings passed explicitly, one collection per model, dimension code-gate). Note carried forward: MiniLM's 256-token limit truncates long sections — that previewed Week 8 chunking.

**Week 8 (Dec 7–13): Chunking + advanced retrieval** — started early Nov 16, COMPLETE Nov 21, 2026 (finished before Thanksgiving week)
- Watch: DeepLearning.AI, "Building and Evaluating Advanced RAG" — https://www.deeplearning.ai/courses/building-evaluating-advanced-rag (free, ~2h: sentence-window + auto-merging retrieval, RAG triad evals) — watched Nov 20, 2026 (2h5m, 6 lessons; graded assignment needs PRO, not needed)
- Practice: chunking experiments on your corpus — fixed-size vs. semantic chunks vs. sentence-window. Measure which retrieves the right chunk for 10 test questions.
- Results: ✅ same corpus re-chunked three ways on multi-qa, rank of the correct chunk by hand — sentence-window 6/10, fixed-size 5/10, semantic 4/10. Window ties the Week 7 baseline on the original five questions (4/5 hits each) with better ranks on Q3 (4 to 3), Q4 (2 to 1), Q5 (missed to 2); baseline better only on Q1, window tied it on Q2 at rank 5. Q5 is where the window hurt vs fixed (rank 2 vs 1). Spot-check on window, original five: mpnet 4/5 (MRR 0.45) beat multi-qa 4/5 (MRR 0.41); MiniLM 4/5 (MRR 0.28). Verdict, in his own words: "Between 3 strategies, 'Window rank' performed better. Overall chunking helped most of the cases except for the first question. For the first 5 questions, baseline only performed better on first question. Question 3 we clearly see that chunking improved the ranking in all 3 strategies. In Q5, window hurt compared to the fixed rank with overlap." Two findings carried to Week 9: the best model depends on the chunking (multi-qa led on Week 7's heading sections, mpnet leads on window chunks), and cosine-only retrieval fails on conclusion questions — Q6 and Q9 were genuine misses even though the conclusions were in the corpus twice (schedule doc and Week 3 spec), and Q10's conclusion was in no doc at all until the Nov 21 refresh added the Week 7 verdict to this doc, making Q10 answerable in Week 9. His words on the eval's limit: no cross-encoding with an LLM, distance is purely cosine similarity, and answers are not using the context — which is why Week 9 adds a cross-encoder rerank plus generation. Notebook: RAG_wk8/week8_chunking_notebook.ipynb (9 cells, tested on the 97-document corpus). Q1 remains missed by every model on every chunking — only the baseline heading section catches it.

**Week 9 (Dec 14–20): RAG pipeline end-to-end** — started early Nov 21, spec drafted (week9-practice-rag-pipeline.md); read both LlamaIndex and LangChain, practice with LangChain; target done Sun Nov 29 evening
- Read: LlamaIndex and LangChain retrieval docs — hybrid search (dense + BM25) and cross-encoder reranking
- Practice: build the full RAG QA app — retrieve → rerank → generate with citations. Every answer must cite the chunk it came from.
- Results: ✅ full pipeline run Nov 24–25 on all 11 questions (window chunks + mpnet, hybrid dense + BM25 fused by RRF, cross-encoder rerank to top 3, generation with citations, claude-sonnet-5-5) — 7/11 correct. Q1 finally caught (hybrid 5 → rerank 3, correct answer, gate PASS) after missing in every Week 7/8 strategy. Q2 correct with a filler bullet; Q3 correct after a citation-gate regex fix (greedy comma split); Q5 cleanest run (hybrid 5 → rerank 1); Q7 clean (hybrid 1 → rerank 1); Q8 correct after a re-run (gate caught a one-character filename slip, learning_schedule vs learning-schedule — the gate's first true positive); Q11 abstention test passed ("Not in the docs." in 9 tokens, RAGAS scores don't exist yet — Week 10). Failures: Q4 false abstention (right chunk hybrid 1 → rerank 2, generator judged the one-line tool list too thin); Q6 and Q9 retrieval misses (verdict chunks never entered the top-10 — both are conclusion questions, the retrievers match topic, not discourse role; the specific numbers for both live only in the chat record, not the corpus); Q10 window failure (right section retrieved at hybrid 1, five times in the top-10, but the wrong window reached the generator). Verdict, in his own words: "Hybrid retriever with an ensemble or fusion of dense and BM25 is a major improvement over any one particular strategy like Fixed size rank, Semantic rank, or sentence window rank seen in Week 8. This is seen in Q1. Hybrid retriever picked up the right answer though it was placed at rank #3. Crossencoder re-ranker moved this rank to #3 and final generator using LLM picked the right answer. This strategy is a great improvement over what we saw earlier. Q6 failed due to retriever not picking the right document. Important lesson here is that there are duplicates taking multiple slots. We should de-duplicate the document so that retriever gets more chances of picking up the right document. Q9 high level verdict is right as the corpus did not have the answer but there are some near misses resulting in LLM deliberating more. Q4 was a miss from the generator. Retriever and re-ranker got the answer but generator missed. The model deliberated and judged that the document text is too thin to answer from. This could be improved by changing the SYSTEM prompt. Q10 failed due generator not seeing the right window. We need to improve this by using auto-merging technique to get the parent chunk. Overall, this new pipeline of Hybrid retriever, passing to CrossEncoder to get the top 3 ranked documents which then passed LLM generator to answer is a great improvement over previous weeks strategies. We can still improve further by removing duplicates, removing or ignoring the documents that are simple re-statement of question which are confusing the re-ranker and using auto-merging the chunks and also improving the system prompt to losen the strictness of the ground rule." Findings carried to Week 10: dedupe the ensemble (duplicates took up to 4 slots in a top-10, and two of the three reranked slots on Q11); ignore question-restating chunks that confuse the reranker; auto-merging to return parent sections; loosen the generator's grounding rule. Script: RAG_wk9/week9_rag_app.py (102-document corpus). Total logged cost ~$0.047. Correction Dec 6 (Week 10 filter run): Q4 is a window failure, not a generation failure — the retrieved week4 module window is the docstring's opening sentences and never contains the tool names, so the generator's abstention was correct given its evidence; the calibration fix could not have worked.

**Week 10 (Dec 21–27): RAGAS evals — LIGHT WEEK (Cancun trip 🏖️)** — spec drafted Nov 26 (week10-practice-ragas-evals.md); done early Dec 10, 2026 (his call — marked done, unanswered items carried to Week 11). Baseline RAGAS scores over 15 questions (the 11 Week 9 questions + 4 new ones from the Week 9 write-up), then the Week 9 fixes re-measured in priority order: dedupe, auto-merging, generator prompt + abstention calibration, question-restating filter, weight tuning, framework splitters, embedding-based chunk boundaries (carried from Week 8, Nov 26)
- Read (on the plane): RAGAS docs (docs.ragas.io) — faithfulness, answer relevancy, context precision/recall
- Practice: ✅ **Project 2 done** — write a RAGAS eval suite over 15 test questions and produce a one-page eval report. Keep it light; you're on vacation.
- Results: ✅ seven scored runs Dec 6–10 (baseline + six Step 2 fixes, claude-sonnet-5-5 judge, mpnet embeddings): baseline faith 0.692, relevancy 0.442, precision 0.550, recall 0.667, hand 11/15; dedupe no measurable change; rerank on window text changed retrieval on 13/15 but not the verdict; abstention calibration moved relevancy to 0.526 but couldn't fix Q4 (the evidence never contained the answer); question-restating filter lifted precision to 0.767, the first aggregate move clearly beyond the judge's ±0.05 wobble; capped auto-merging lifted faithfulness to 0.817 and fixed Q4/Q10 but broke Q5/Q15; framework splitters (Dec 10) gave faith 0.841, relevancy 0.503, precision 0.611, recall 0.500, hand 9/15 — but that run was a mixed pipeline (build_pipeline hardcoded the hand-rolled collection, so dense retrieval read hand-rolled chunks while BM25 read framework chunks; bug found and fixed Dec 12). Clean re-run Dec 12: faith 0.913, relevancy 0.546, precision 0.656, recall 0.633, hand 12/15 — best verdict of any run, Q5 fixed vs merging, Q6/Q9/Q15 still miss. Framework chunking is not worse than hand-rolled; marginally better on this evidence, within one question of noise. Weight tuning checked Dec 10 and skipped: the weights are dead knobs (the ensemble returns all candidates untruncated and the reranker re-scores them all). Second judge (qwen2:7b, Dec 10) agrees with Sonnet on faithfulness/relevancy but can't do context precision (nan on all 15) and defaults recall to 1.0. Lowest metric: answer relevancy in the baseline (0.442) and after the fixes (0.494); in the clean framework run relevancy (0.546) is still lowest. Eight-run eval total $6.08. Report: RAG_wk10/eval_report.md. Closing note (drafted from the numbers Dec 10; framework passage in his own words Dec 12, after the clean re-run): "Answer relevancy was the lowest metric — 0.442 at baseline, 0.494 after the fixes. The fixes moved the numbers more than the verdict: the filter lifted precision from 0.550 to 0.767, and merging lifted faithfulness from 0.692 to 0.817, but the hand verdict stayed 11/15 through all of them — merging fixed Q4 and Q10 and broke Q5 and Q15. Framework splitter with wrong hybrid model i.e. BM25 using framework and dense using the old hand rolled caused the model degradation and got only 9/15 right. But fixing the bug and using the framework splitter correctly for both BM25 and dense embeddings actually performed better than the hand rolled splitting and gave the best performance and got 12/15. But a single question improvement is still within noise and we should be careful to switch the default splitting logic. I don't fully trust the judge: it wobbles about ±0.05 on identical samples, it's the same model as the generator, and it scores abstentions badly. The hand read is the authority; the judge is supporting evidence." Carried to Week 11: embedding-based chunk boundaries, citation-gate fix (basename + title), Q6/Q9 reranker-preference (a discourse-role signal is the open question), and the merging tradeoff (tighter cap, merge-only-when-needed, or scoring both chunk and merged passage).

## Phase 3 — LangGraph, deep (Wks 11–16 · Dec 28–Feb 7)
*The production-standard agent framework. Checkpointing, human-in-the-loop, memory.*

**Week 11 (Dec 28–Jan 3): Graphs 101 (New Year week — moderate)**
- Watch: LangChain Academy, "Introduction to LangGraph" — Modules 1–2 (motivation, simple graph, chain, router, state schemas) — https://academy.langchain.com/courses/intro-to-langgraph (free, 55 lessons, ~6h total)
- Practice: rebuild your Week 3 prompt-chaining workflow as a LangGraph graph.

**Week 12 (Jan 4–10): Control flow**
- Watch: LangGraph Modules 3–4 (streaming, breakpoints, editing state, parallelization, subgraphs)
- Practice: an agent with a **human-in-the-loop approval step** (interrupt before any "send email / delete file" style tool). Approve/reject from the console.

**Week 13 (Jan 11–17): Memory**
- Watch: LangGraph Module 5 (short vs. long-term memory, the Store)
- Practice: give your agent persistent memory across sessions — it should remember user preferences from a previous run. Test: close it, reopen, ask what it remembers.

**Week 14 (Jan 18–24): Port your ReAct agent**
- Practice: port the Phase 1 hand-rolled ReAct agent to LangGraph. Compare: what got simpler, what got harder? Write the comparison in your README.

**Weeks 15–16 (Jan 25–Feb 7): Milestone**
- Watch: LangGraph Module 6 (deployment concepts) — skim; you'll go deep in Phase 7
- Practice: ✅ **Phase milestone** — one LangGraph agent with memory + human-in-the-loop + streaming output, on GitHub with architecture notes.

## Phase 4 — Multi-agent systems (Wks 17–21 · Feb 8–Mar 14)
*Agents talking to agents: supervision, handoffs, debate.*

**Week 17 (Feb 8–14): Multi-agent patterns**
- Read: Anthropic, "How we built our multi-agent research system" (anthropic.com/engineering — orchestrator spawning parallel subagents; note the 15× token-cost warning)
- Practice: two-agent handoff prototype in LangGraph — a triage agent that hands off to a specialist agent based on the request.

**Week 18 (Feb 15–21): Supervisor/workers**
- Read: LangGraph docs on the supervisor pattern (langchain-ai.github.io/langgraph)
- Practice: a supervisor agent coordinating 2 worker subagents (e.g., a "planner" + a "web researcher") with shared state.

**Week 19 (Feb 22–28): CrewAI pass**
- Watch/Read: CrewAI docs quickstart (docs.crewai.com) — roles, goals, backstories
- Practice: rebuild the Week 18 system in CrewAI in one sitting. Note what CrewAI makes easy (role-based setup) vs. what LangGraph controls better (state, durability). One page of notes.

**Weeks 20–21 (Mar 1–14): The centerpiece**
- Practice: ✅ **Project 3 (core)** — multi-agent research analyst: a LangGraph supervisor coordinating **researcher → critic → writer** subagents that talk to each other. Input: a topic. Output: a cited brief. The critic must reject weak drafts and send them back — show the debate in the trace.

## Phase 5 — MCP: tools done right (Wks 22–25 · Mar 15–Apr 11)
*The standard protocol for giving agents tools. Build both sides.*

**Week 22 (Mar 15–21): What MCP is**
- Watch/Read: Hugging Face MCP Course, Units 0–1 (built with Anthropic — the definitive course) — https://huggingface.co/learn/mcp-course/unit0/introduction
- Practice: run a sample MCP server (e.g., the filesystem server) and connect it to an MCP client; inspect the JSON-RPC messages.

**Week 23 (Mar 22–28): Build a server**
- Watch/Read: MCP course continued — building servers (stdio transport)
- Practice: build your own MCP server exposing 3 tools (e.g., over your Phase 2 RAG corpus: search, fetch-chunk, list-sources).

**Week 24 (Mar 29–Apr 4): Wire it in**
- Read: MCP course — resources and prompts (not just tools)
- Practice: connect your MCP server to your multi-agent research analyst. The researcher subagent should now use YOUR tools through MCP.

**Week 25 (Apr 5–11): Milestone**
- Practice: ✅ **Phase milestone** — custom MCP server (RAG-backed) serving tools to the multi-agent system, documented in the repo README.

## Phase 6 — Evals + observability (Wks 26–29 · Apr 12–May 9)
*What separates demos from production: measured quality.*

**Week 26 (Apr 12–18): The eval mindset**
- Read: Hamel Husain, "Your AI Product Needs Evals" — https://hamel.dev/blog/posts/evals/ (the mental model: error analysis → test-writing loop)
- Practice: do error analysis on your research analyst — run 10 topics, read every trace, categorize the failures. Write 5 eval cases from what you find.

**Week 27 (Apr 19–25): DeepEval in CI**
- Read: DeepEval docs (docs.confident-ai.com) — pytest-style evals, trajectory assertions
- Practice: implement DeepEval trajectory evals for your multi-agent system (did the critic actually run? did the writer cite sources?) and run them in GitHub Actions on every push.

**Week 28 (Apr 26–May 2): Tracing**
- Read: Langfuse docs (langfuse.com/docs) — tracing, sessions, scores
- Practice: instrument the research analyst with Langfuse. Build a dashboard: latency, cost, and quality scores per run.

**Week 29 (May 3–9): Milestone**
- Practice: ✅ **Phase milestone** — CI eval suite gating merges + live Langfuse dashboard. Break something on purpose and watch the evals catch it.

## Phase 7 — Ship it (Wks 30–34 · May 10–Jun 12)
*Deploy the capstone. Portfolio polish. Done.*

**Week 30 (May 10–16): API**
- Read: FastAPI official tutorial (fastapi.tiangolo.com/tutorial) — path operations, Pydantic models, background tasks, streaming responses
- Practice: wrap the research analyst in a FastAPI service — POST a topic, stream the agent's progress back (SSE).

**Week 31 (May 17–23): Docker**
- Watch: TechWorld with Nana's Docker series on YouTube (search "TechWorld with Nana Docker tutorial") — containers, images, compose
- Practice: containerize the FastAPI service (multi-stage build, small image). `docker compose up` should run the whole thing locally.

**Week 32 (May 24–30): Deploy**
- Read: Fly.io or Render docs (pick one; both have free tiers)
- Practice: deploy it. Hit the public URL, run an end-to-end topic through it, check the Langfuse trace. ✅ **Capstone deployed.**

**Week 33 (May 31–Jun 6): Portfolio**
- Practice: 3 GitHub repos, each with a README (what it does, architecture diagram, how to run, eval results), pinned to your profile. Record a 2-minute demo of the capstone (screen recording is fine).

**Week 34 (Jun 7–12): Finish line**
- Practice: write one short write-up per project (what you built, what broke, what the evals taught you). Review the whole arc. You're done — and hireable.

---

## Rules of the road
1. **Build every week.** Reading/watching without the practice item doesn't count toward the 5 hours.
2. **No framework before Phase 3.** The hand-rolled ReAct agent is what makes frameworks make sense.
3. **Evals are not optional.** Every project from Phase 2 on ships with an eval suite.
4. **Avoid stale material:** skip pre-2024 LangChain agent tutorials (deprecated), pre-0.4 AutoGen content, MCP tutorials teaching HTTP+SSE transport (deprecated Mar 2025), and generic Udemy "AI agent" courses of unknown vintage.
5. **Stretch weeks:** when you have more than 5 hours, push the current phase forward — don't skip ahead.
6. **Vacation weeks are real:** Wk 10 (Cancun) is deliberately light. Rest is part of the plan.

## Tracking
- Progress is tracked on your "Become an expert AI engineer (agents)" goal; Muse logs milestones as you hit them.
- **Weekly nudge:** every Sunday ~8pm ET, Muse checks in on what you completed and what's next.
- Behind or stuck? Say so — the schedule flexes; the streak matters more than the date.
