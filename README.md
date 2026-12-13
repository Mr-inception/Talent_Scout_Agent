# Talent Market Scout Agent

A human-in-the-loop AI agent (LangGraph + LangChain) that turns a hiring request such as
"Data Analyst, Bangalore" into an evidence-backed talent market brief: open jobs, pay,
in-demand skills and a hiring outlook. Counts, medians, confidence tags and the outlook label are computed in Python from real Adzuna postings; the LLM only writes the wording, and any sentence containing a number that is not in the computed facts is replaced by the Python fact.

## How it works

![Talent Market Scout Agent LangGraph flow and architecture](assets/architecture.jpg)

```
START -> check_clarity --(unclear)--> ask_user [interrupt] --> check_clarity
              | (clear)
              v
         plan_search --(--review-plan)--> approve_plan [interrupt]
              |                                 |
              | (default)                       |
              +--------------> fetch_postings <-+ --(too few, max 2 retries)--> broaden_search -> fetch_postings
                                     | (enough, or retries used up)
                                     v
                               compute_stats -> extract_skills x N (parallel, Send API) -> merge_skills -> write_brief -> END
```

- **State:** `ScoutState` (typed dict) in `src/state.py`. Structured LLM outputs are Pydantic models.
- **Routing decision 1** (`route_after_check`): clear request skips the pause; unclear pauses with 1-3 questions (max 2 rounds).
- **Human-in-the-loop:** `ask_user` calls `interrupt()`; the run is resumed with `Command(resume=answers)` on the same
  `thread_id`, with `MemorySaver` as the checkpointer. With `--review-plan`, `approve_plan` adds an optional second `interrupt()` after `plan_search` so you can approve or edit the search plan before fetching.
- **Tool calling:** `search_jobs` (`@tool`, `src/tools.py`) wraps the Adzuna API. The model makes the tool calls for the title variants (any title it skips is searched directly by the code);
  location, country and date range are pinned from the plan to avoid hallucinated arguments. 429/5xx/timeouts are retried with backoff.
- **Routing decision 2** (`route_after_fetch`): fewer than 30 relevant postings -> broaden (90 days, then 180 days; the location is widened only if it contains a comma, e.g. 'Dallas, Texas' -> 'Texas'), at most 2 retries.
- **Relevance filter:** an LLM pass drops postings that only share a keyword with the role (fail-open if it errors).
- **Analysis:** demand and salary are pure Python (median, quartiles, disclosure rate; Adzuna-predicted salaries are excluded).
  Skills are extracted by the LLM in batches of 40, in parallel with the `Send` API, merged with an alias table, counted once per posting.
- **Brief:** `MarketBrief` Pydantic model, output as JSON and Markdown. Confidence tags and the hiring outlook label come from Python rules;
  the LLM only writes the wording.

  

### Confidence thresholds (heuristics, not tuned on data)
- High: 30+ postings behind the insight. Medium: 10-29. Low: under 10.
- Skill insights are Medium only when the sample has 30+ postings and the skill appears in 5+ of them, otherwise Low; never High (Adzuna only gives a description snippet). A lead skill needs 3+ mentions.
- A salary band is only recommended when 5+ postings disclose pay.

### Hiring outlook rules
Demand-side proxy only (talent supply is not measured):
- under 10 relevant postings -> Hard to fill (not a measured shortage)
- top 3 employers hold 60%+ of postings -> Favourable
- 20+ distinct employers and a fresh-posting share 1.25x above an even pace -> Competitive
- otherwise -> Favourable

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env           # then fill in your keys
```

Keys: Gemini API key (https://aistudio.google.com/apikey) and an Adzuna `app_id` / `app_key` (https://developer.adzuna.com).

## Run

```bash
python -m src.main "Data Analyst, Bangalore"
python -m src.main "Engineer, Texas"            # asks clarifying questions in the terminal
python -m src.main "Engineer, Texas" my-folder  # optional: save to samples/my-folder
python -m src.main "Data Analyst, Bangalore" --review-plan  # pause to review/edit the search plan
```

Each run saves `brief.json`, `brief.md` and `questions.json` under `samples/`.

### Reviewing the search plan (`--review-plan`)
Pass `--review-plan` to pause right after `plan_search` and inspect the planned `title_variants`, `where`, `country`, and `max_days_old` before any jobs are fetched. Press Enter (or type `yes`) to approve as is, or enter a JSON object with any subset of those keys (e.g. `{"where": "Mumbai", "max_days_old": 14}`). Invalid fields are ignored with a note in `run_notes`, and running without `--review-plan` keeps the default one-pause behavior unchanged.

## Samples
- `samples/1-clear-data-analyst-bangalore` - clear request, no pause
- `samples/2-ambiguous-engineer-texas` - ambiguous request, clarifying questions asked (2 in the saved run), then resumed
- `samples/3-no-results-basket-weaver` - no postings found; shows retries and the empty-result path
- `samples/4-plan-review-data-analyst` - clear request run with `--review-plan`; the search plan was edited at the second pause (max_days_old 30 -> 60)

## Known limitations
- Adzuna returns only a short description snippet, so skill counts are undercounted.
- Only the first page (up to 50) per title variant is fetched, so "postings" is a sample, not the market size.
- The LLM relevance filter and skill extraction vary from run to run, so skill counts and the number of relevant postings move between runs.
- Salary comes only from the postings that disclose it (often under 10%), so salary insights are frequently Low.
- Confidence thresholds and outlook rules are hand-picked heuristics.
- A transient jobs API error (HTTP 503) can leave a title variant empty; it is noted in the run notes.
- Terminal only, no web UI, no deployment. Gemini free-tier rate limits can slow parallel batches.
## Tests

```bash
python -m pip install pytest
python -m pytest -q
```
