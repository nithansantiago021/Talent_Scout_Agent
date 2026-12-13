# Talent Market Scout

Turns a natural-language hiring request into a grounded market brief: the agent clarifies ambiguous asks, searches Adzuna, extracts facts from postings in parallel batches, and writes a narrative over salary and skill statistics computed in Python. Salary/skill numbers are pinned onto the final `MarketBrief`, so model prose cannot override the evidence. A Gradio UI exposes the run, the pause/resume loop, and Markdown/JSON exports.

## Architecture & Workflow

Six-node LangGraph `StateGraph` compiled in `src/graph.py`:

```mermaid
flowchart TD
    S([request]) --> I[intake]
    I -->|needs_clarification| C[clarify]
    C -->|Command resume on same thread_id| C
    C --> P[plan]
    I -->|clear| P
    P -->|SearchPlan| F[fetch]
    F -->|postings| X{{"Send fan-out: batches of 3, max 12"}}
    X --> E[extract_batch]
    E -->|operator.add merge| Y[synthesize]
    F -->|"no postings, attempts < MAX_FETCH_ATTEMPTS (3)"| P
    I -->|failed| Z([END])
    P -->|failed| Z
    F -->|"no postings, attempts = 3"| Z
    Y --> Z
```

### Module map

| File | Responsibility |
| --- | --- |
| `app.py` | Gradio `Blocks` wiring: "Market Scout" + "How to Use" tabs, nine session outputs, `launch(theme=THEME, css=CSS)` |
| `src/graph.py` | `build_graph`, conditional routers, `MAX_FETCH_ATTEMPTS = 3`, `start_scout` / `resume_scout`, `MemorySaver` |
| `src/schemas.py` | `ScoutState` TypedDict with `operator.add` reducers on `analyses`/`errors`; Pydantic models (`SearchPlan`, `JobPosting`, `MarketBrief`, …) |
| `src/nodes_intake.py` | `get_llm`, `_apply_ambiguity_guardrails`, `intake_node`, `clarify_node`, `plan_node`, `fetch_node` |
| `src/nodes_analyze.py` | `fanout_batches`, `extract_batch_node`, `compute_salary_stats`, `compute_skill_counts`, `synthesize_node`, `render_brief_markdown` |
| `src/prompts.py` | System prompts and message builders for intake, planning, extraction, synthesis |
| `src/adzuna_tool.py` | `@tool search_adzuna_jobs`, `normalize_posting`, `dedupe_postings`, retry/backoff |
| `ui/handlers.py` | Session `thread_id`, `_submit` / `_resume` / `_reset`, `.md`/`.json` exports |

Extraction fans out with `Send` from `route_after_fetch`; each branch appends to `analyses` via the `operator.add` reducer, then `synthesize` runs once.

## Quickstart & Configuration

Python 3.14 (the repo's `.venv` is 3.14.4). Dependencies are not declared in `pyproject.toml`, so install them explicitly:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install gradio langgraph langchain-core langchain-groq httpx pydantic pytest
pip install langchain-openai          # only for LLM_PROVIDER=openai
cp .env.example .env                  # then fill in real values
```

`python-dotenv` is optional: `ui/handlers.py` loads `.env` lazily with `override=False`, so shell exports win.

| Variable | Required | Notes |
| --- | --- | --- |
| `GROQ_API_KEY` | Yes when `LLM_PROVIDER` is unset or `groq` | `get_llm` raises a clear error if missing |
| `OPENAI_API_KEY` | Only when `LLM_PROVIDER=openai` | |
| `LLM_PROVIDER` | No | `groq` (default) or `openai` |
| `LLM_MODEL` | No | Reasoning model; defaults `openai/gpt-oss-120b` (Groq), `gpt-5.4-mini` (OpenAI) |
| `LLM_FAST_MODEL` | No | Batch extraction model; defaults `openai/gpt-oss-20b` (Groq), `gpt-5.4-mini` (OpenAI) |
| `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` | Live mode only | Ignored when `USE_FIXTURE=1` |
| `USE_FIXTURE` | No | `1` serves `tests/fixtures/adzuna_sample.json` instead of calling Adzuna |

`.env` is git-ignored; never commit keys.

### Run

```bash
python app.py                  # live Adzuna + Groq (needs all three keys)
USE_FIXTURE=1 python app.py    # offline, deterministic postings
gradio app.py                  # equivalent Gradio CLI entrypoint
```

In the UI: **Scout market** starts a run, clarification questions appear inline, **Submit answer** resumes the same thread, and **Exports (.md and .json)** holds both files.

### Test

```bash
pytest -v
```

The suite (11 tests) is fully offline: graph tests stub both `get_llm` bindings and set `USE_FIXTURE=1`; tool tests read the fixture. No keys or network needed.

## Design Highlights & Known Limitations

**Deterministic statistics.** `compute_salary_stats` derives median, p25/p75, range, sample size, and `disclosure_share` from disclosed, non-predicted salaries only. `compute_skill_counts` is case-insensitive, per-posting deduplicated, and capped at 15. `synthesize_node` pins both onto `MarketBrief`; the LLM only fills `BriefNarrative` fields (`summary`, `insights`, `recommendations`, `hiring_outlook`, `outlook_reason`, `assumptions`).

**Single-round HITL.** `intake_node` plus `_apply_ambiguity_guardrails` flag umbrella titles (`UMBRELLA_ROLES`) and broad markets (`BROAD_LOCATIONS`) without a `SCOPE_MARKERS` term. `clarify_node` then calls `interrupt(questions)`; `resume_scout` sends `Command(resume=answer)` to the checkpointed `thread_id` held in `MemorySaver`. `clarify` edges straight to `plan`, so there is exactly one clarification round.


## Saved outputs

- **Saved runs:** `samples/scout-f6d531c45f3a.*` (live London backend search) and `samples/scout-ec995ffdb41a.*` ("Engineer, Texas" → clarify → Civil Engineer, Dallas).
