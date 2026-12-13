# Talent Market Scout Agent

A LangGraph hiring-market intelligence agent with a human-in-the-loop clarification pause, deterministic Python compensation and skill analytics, structured LLM extraction/synthesis on Groq, and a Gradio interface.

Given a request such as *"Senior data analyst in Bangalore, India"*, the agent asks for missing context when it must, searches the Adzuna Jobs API, extracts grounded facts from the postings in small parallel batches, computes salary and skill statistics in Python, and produces a Markdown/JSON market brief.

> Current state: the graph is fully wired, the Gradio UI ships with a "Market Scout" and a "How to Use" tab, and the test suite (11 tests) runs completely offline.

## Overview & Design Philosophy

The project deliberately splits work between two very different engines:

- **LLMs decide and write.** Intake, planning, per-posting extraction, and the final narrative all use `llm.with_structured_output(...)` with Pydantic v2 schemas, so nodes only ever handle validated objects. Default provider is Groq with `openai/gpt-oss-120b` for reasoning stages and `openai/gpt-oss-20b` for high-volume batch extraction (`src/nodes_intake.py`).
- **Python computes.** Salary median, 25th–75th percentiles, range, disclosure share, and deduplicated skill frequencies are computed from real postings in `src/nodes_analyze.py`. They are pinned onto the `MarketBrief` after synthesis, so the deliverable can never drift from the evidence. Undisclosed pay stays `None` rather than becoming a guess.
- **Humans clarify.** When the market or role is too vague, the graph pauses with LangGraph `interrupt()` and resumes from the same checkpoint on the same `thread_id` via `Command(resume=...)`.
- **Everything is bounded.** Batch sizes, posting caps, token limits, request timeouts, retries, and even file lengths are capped so a live demo fails softly instead of hanging or flooding a rate limit.

## Architecture & Control Flow

The graph is built in `src/graph.py`. Routes are pure functions over `ScoutState`; extraction fans out with `Send`; synthesis runs once after the parallel branches merge through `operator.add`.

```mermaid
flowchart TD
    S([User request]) --> I["intake<br/>ClarificationCheck + deterministic guardrails"]
    I -->|failed| E([END])
    I -->|"needs_clarification and no answer yet"| C["clarify<br/>interrupt(questions)"]
    C -.->|"Command(resume=answer)<br/>same thread_id"| C
    C -->|answer folded into request| P["plan<br/>SearchPlan"]
    I -->|clear request| P
    P -->|failed / no plan| E
    P --> F["fetch<br/>Adzuna pages, dedupe, attempt++"]
    F -->|"no postings and attempts < 3"| P
    F -->|"no postings and attempts = 3"| E
    F -->|postings found| D{{"Send fan-out<br/>batches of 3, max 12 postings"}}
    D --> X["extract_batch<br/>BatchExtraction, job_id pinned"]
    X -->|"429 / rate_limit"| R["soft fail<br/>errors only, no fallback"]
    X -->|"other batch error"| B["per-posting fallback<br/>0.3 s spacing"]
    X -->|batch ok| Y["synthesize<br/>Python salary + skill stats,<br/>BriefNarrative, pinned MarketBrief,<br/>deterministic Markdown"]
    B --> Y
    R --> Y
    Y --> Z["Brief + .md and .json exports<br/>in the Gradio UI"]
    Z --> E
```

### Stage notes

1. **Intake** (`src/nodes_intake.py`) classifies the request with `ClarificationCheck`. A deterministic `_apply_ambiguity_guardrails` backstop forces clarification when the LLM misses a bare umbrella title (`engineer`, `developer`, `analyst`, `manager`, `consultant`, `specialist`, `designer`, `director`) or a broad state/country-only market (`texas`, `california`, `india`, `uk`, `united states`, `australia`, …) with no city and no `remote`/`statewide`/`nationwide` scope. Questions are de-duplicated and capped at three.
2. **Clarify** pauses inside `interrupt(questions)`. The UI collects one answer and calls `resume_scout`, which sends `Command(resume=answer)` to the same checkpointed thread.
3. **Plan** returns a validated `SearchPlan` (country code, keywords, optional city, page size, sort order, fallback query list, broaden round).
4. **Fetch** (`fetch_node`) calls the `search_adzuna_jobs` tool page by page, stops early on a short page, deduplicates, and increments `search_attempts`. Empty searches re-plan with broader keywords up to `MAX_FETCH_ATTEMPTS = 3`.
5. **Extract** fans out over `min(len(postings), 12)` postings in batches of 3. Each `Send` carries a `batch_index`; branch *n* sleeps `n × 0.5 s` before its call to avoid a simultaneous TPM burst. One `BatchExtraction` call covers the whole batch, and every item's `job_id` is re-pinned to the source posting in Python.
6. **Synthesize** computes salary stats and skill counts, asks the model for a compact `BriefNarrative`, and assembles the final `MarketBrief` in Python with deterministic `salary`, `top_skills`, and `run_notes`, then renders Markdown with `render_brief_markdown`.
7. **Export**: results are displayed in the Gradio UI and written as sibling `.md` and `.json` files into a per-process temporary directory.

## Key Engineering Guardrails

**Hybrid ambiguity detection.** The intake prompt names umbrella titles and broad markets, and the deterministic guardrail independently enforces them. A "clear" LLM verdict is overridden when needed, and `Engineer, Texas` pauses for both a discipline and a city/scope question.

**Zero LLM arithmetic.** `compute_salary_stats` uses only disclosed, non-predicted salaries, computes median plus inclusive quartiles (`statistics.quantiles`, `method="inclusive"`), and reports the disclosure share over all postings. Postings without pay stay `None`; no imputation, no currency conversion. `compute_skill_counts` is case-insensitive, per-posting deduplicated, and capped at the top 15. Synthesis receives these numbers as authoritative input.

**Pinned brief contract.** The synthesis schema (`BriefNarrative`) contains only narrative fields: `summary`, `insights`, `recommendations`, `hiring_outlook`, `outlook_reason`, and `assumptions`. The application builds `MarketBrief` itself, copying the Python statistics and assembling `RunNotes`, so model output cannot overwrite the numbers.

**Role-mismatch handling.** The synthesis prompt compares extracted titles/`role_family` values with the requested role. If fewer than 20% match (for example, a Civil Engineer request returning Data Analyst postings), the first summary sentence must say the dataset contains no matching postings and name the unrelated roles, and the model must not present the salary/skill statistics as benchmarks: `salary_band` becomes `"Insufficient role-matched salary data"` and both skill lists become empty.

**Messy Adzuna records.** `normalize_posting` strips HTML and unescapes entities, repairs swapped min/max salaries, coerces junk salaries such as `"N/A"` to `None`, tolerates missing ids and non-dict `company`/`location` values, maps the country to its currency, and deduplicates repeated ids while backfilling salary/description data.

**Rate-limit and timeout protection.** Groq clients use `max_retries=1`, `timeout=15.0`, and `max_tokens=2048` for the fast batch model or `4096` for the reasoning model. Structured calls request `method="json_schema"` (falling back to the default on `TypeError`). A batch error containing `429` or `rate_limit` short-circuits immediately — no per-posting fallback — while other failures fall back to one posting at a time with 0.3 s spacing, stopping at the first rate-limit error. Adzuna requests get 3 attempts with `Retry-After` support and capped exponential backoff (1 s base, 8 s cap) around a 10 s read / 5 s connect timeout.

**Deterministic output.** Final Markdown comes from `render_brief_markdown`, so the UI and the `.md` export are identical and reproducible.

**Bounded modules.** Every Python file is kept strictly under 250 lines; the largest is `src/nodes_analyze.py` at 248. UI work is split across `ui/theme.py`, `ui/guide_tab.py`, `ui/handlers.py`, and a thin `app.py`.

## Repository Layout

```
.
├── app.py                     # Gradio entrypoint: two tabs, nine session outputs, launch(theme, css)
├── src/
│   ├── __init__.py            # Package marker
│   ├── schemas.py             # ScoutState TypedDict + Pydantic models (SearchPlan, JobPosting, MarketBrief, …)
│   ├── adzuna_tool.py         # @tool Adzuna fetcher, country/currency map, normalization, dedupe, backoff
│   ├── prompts.py             # System prompts and message builders for every LLM stage
│   ├── nodes_intake.py        # get_llm, ambiguity guardrails, intake, clarify (interrupt), plan, fetch
│   ├── nodes_analyze.py       # Send fan-out, batch/fallback extraction, salary/skill math, synthesis, Markdown
│   └── graph.py               # StateGraph wiring, routing, start_scout, resume_scout, MAX_FETCH_ATTEMPTS
├── ui/
│   ├── __init__.py            # Public re-exports for the UI package
│   ├── theme.py               # Vibrant Base theme, CSS classes, badge/card helpers
│   ├── guide_tab.py           # In-app "How to Use" tab (workflow, pause/resume, samples, provenance)
│   └── handlers.py            # Session thread_id state, _submit/_resume/_reset, .md/.json exports, .env load
├── tests/
│   ├── test_graph.py          # Offline end-to-end graph, batching, rate-limit, ambiguity tests
│   ├── test_adzuna_tool.py    # Fixture search, HTML/salary normalization, dedupe, messy records
│   └── fixtures/
│       └── adzuna_sample.json # Canned Adzuna payload used by USE_FIXTURE=1 and the tests
├── samples/                   # Saved brief exports: 1 live run + 2 offline fixture runs
│   ├── scout-d58357a93796.md  # Fixture: "Engineer, Texas" → clarify → Civil Engineer, Dallas (role mismatch)
│   ├── scout-d58357a93796.json
│   ├── scout-f3e1733557d5.md  # Fixture: Senior Data Analyst, Bangalore (clear request)
│   ├── scout-f3e1733557d5.json
│   ├── scout-f6d531c45f3a.md  # Live Adzuna: Senior Backend Engineer (Python), London
│   └── scout-f6d531c45f3a.json
├── .opencode/skills/gradio-ui/SKILL.md  # Maintenance guide for app.py + ui/
├── .env.example               # Placeholder credentials
├── AGENTS.md                  # Engineering brief for the coding agent
└── pyproject.toml             # Pytest configuration (pythonpath, testpaths)
```

## Sample Artifacts

Three saved briefs live in `samples/`, each exported by the UI as a `.md`/`.json` pair with the same stem. The JSON is the `MarketBrief` payload; the Markdown is the deterministic render of that same brief.

| Run | Request and mode | What it demonstrates |
| --- | --- | --- |
| `samples/scout-f6d531c45f3a.md` + `samples/scout-f6d531c45f3a.json` | Live Adzuna: Senior Backend Engineer (Python), London | Clear request with no clarification. Four postings; GBP 108,500 median from 2 disclosed salaries; Python in 100% of postings; competitive outlook. |
| `samples/scout-f3e1733557d5.md` + `samples/scout-f3e1733557d5.json` | Offline fixture: Senior Data Analyst, Bangalore | Clear request under `USE_FIXTURE=1`. All 50 fixture postings are counted in the salary stats (52% disclosure, INR 925,000 median) while 12 are extracted and analysed; SQL leads at 25%. |
| `samples/scout-d58357a93796.md` + `samples/scout-d58357a93796.json` | Offline fixture: "Engineer, Texas", answered as Civil Engineer, Dallas | Ambiguous request pauses via `interrupt()` with a discipline question and a Texas city/scope question, then resumes via `Command(resume=...)`. The fixture matches only five Data Analyst postings, so the brief states no Civil Engineer roles are present, returns `Insufficient role-matched salary data`, and leaves both skill recommendation lists empty. |

## Setup, Environment Variables & Modes

### Install

Python 3.14 is used in this repository (`.venv` is on 3.14.4). Dependencies are not declared in `pyproject.toml`; install what the imports require:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install gradio langgraph langchain-core langchain-groq httpx pydantic python-dotenv pytest
# optional, only for LLM_PROVIDER=openai:
pip install langchain-openai
```

`python-dotenv` is optional: `ui/handlers.py` imports it lazily and the app works with shell-exported variables alone.

### Environment variables

| Variable | Required | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | Yes when `LLM_PROVIDER` is unset or `groq` | Groq API key; `get_llm` raises a clear error when missing |
| `OPENAI_API_KEY` | Only when `LLM_PROVIDER=openai` | OpenAI API key |
| `LLM_PROVIDER` | No (default `groq`) | `groq` or `openai` |
| `LLM_MODEL` | No | Overrides the reasoning model (defaults: `openai/gpt-oss-120b` on Groq, `gpt-5.4-mini` on OpenAI) |
| `LLM_FAST_MODEL` | No | Overrides the batch/extraction model (defaults: `openai/gpt-oss-20b` on Groq, `gpt-5.4-mini` on OpenAI) |
| `ADZUNA_APP_ID` | Live mode only | Adzuna application id |
| `ADZUNA_APP_KEY` | Live mode only | Adzuna application key |
| `USE_FIXTURE` | No | `1` serves `tests/fixtures/adzuna_sample.json` instead of calling Adzuna |

Start from `.env.example`, copy it to `.env`, and fill in real values. `.env` is git-ignored; never commit keys. `ui/handlers.py` loads it with `load_dotenv(..., override=False)`, so shell exports win.

### Session, quota, and safety guards

- Each browser session holds its own `thread_id` in `gr.State` (`scout-<12 hex>`); the compiled graph and its `MemorySaver` are process-wide, so pause/resume works by checkpoint, not by global run state.
- Extraction is capped at 12 postings per run, in batches of 3, staggered by `batch_index × 0.5 s`.
- LLM calls are bounded by `timeout=15.0`, `max_retries=1`, and `max_tokens` of 2048 (fast) or 4096 (reasoning); batch descriptions are clipped to 1,200 characters.
- Adzuna retries are capped at 3 attempts with at most 8 s of backoff; search broadening is capped at 3 fetch attempts in the graph.
- Exports are written only to a temporary directory (`talent-scout-*`), never into the repository.

### Run locally

```bash
# Offline, deterministic postings from the fixture (recommended for demos/tests)
USE_FIXTURE=1 gradio app.py

# Live Adzuna + Groq
gradio app.py     # requires GROQ_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY (via .env or shell)
```

`python app.py` works too; both call `demo.queue()` and `demo.launch(theme=THEME, css=CSS)`.

In the UI: type a request in **Market Scout**, press **Scout market**, answer any clarification, then read the brief. **Run notes** and **Structured JSON** open in accordions, errors render inline, and **Exports (.md and .json)** holds the two files. **New run** allocates a fresh thread. The **How to Use** tab documents the workflow, sample prompts, and which outputs are deterministic versus model-written.

### Tests

```bash
pytest -v
```

The suite is fully offline: graph tests patch both `get_llm` bindings with a stub and set `USE_FIXTURE=1` (or an empty fake Adzuna tool), and tool tests use the fixture. No API keys or network access are required. The tests cover clear and ambiguous request flows, pause/resume on one thread, batch fan-out and merging, rate-limit short-circuiting, per-posting fallback, retry exhaustion, ambiguity guardrails, and messy Adzuna records.
