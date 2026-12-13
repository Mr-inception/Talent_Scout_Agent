# Talent Market Scout Agent: write-up

## Architecture
A LangGraph `StateGraph` over a typed `ScoutState` (request, role, location, clarifications, plan, postings, analysis, skill_results, brief, run_notes, and two loop counters). Nodes: `check_clarity -> ask_user -> plan_search -> fetch_postings -> broaden_search -> compute_stats -> extract_skills (xN) -> merge_skills -> write_brief`.

Routing is done in the graph, not inside nodes: `route_after_check` (clear request skips the pause, max 2 clarify rounds) and `route_after_fetch` (under 30 relevant postings means broaden and refetch, max 2 retries). Skill extraction fans out with the `Send` API, one batch of 40 postings per parallel node, and merges through an `operator.add` reducer.

Design choice: the LLM is not allowed to introduce a number (any generated sentence with a number outside the computed facts is replaced by the Python fact). Counts, medians, quartiles, disclosure rates, confidence tags and the hiring-outlook label are computed in Python; the LLM extracts skills, filters irrelevant postings and writes wording. Each insight carries its posting count; salary and skill insights also carry evidence posting IDs (capped at 10), and the run notes record every fetch, so figures trace back to real Adzuna postings. Output schemas are Pydantic models; nodes that call the LLM or API have a `RetryPolicy` (skill extraction has its own 3-attempt loop), and the jobs tool retries 429/5xx/timeouts itself.

## Human-in-the-loop
`ask_user` calls `interrupt()` with 1-3 questions. The run is saved by `MemorySaver` under a `thread_id`; the terminal collects answers and resumes with `Command(resume=answers)`. On resume the node restarts from its first line, which is safe because nothing with side effects runs before the interrupt. The answers go into state, and `check_clarity` re-evaluates; vague or conflicting answers trigger another question, capped at 2 rounds so it cannot loop.

## Failure modes (honest)
- **Thin skill data.** Adzuna returns only a short description snippet, so skill counts are undercounted and skill insights are capped at Medium. Lead skills can include a skill seen in just 1 posting.
- **Sample, not market size.** Only the first page (up to 50) per title variant is fetched. "Postings" is a sample.
- **LLM variance.** The relevance filter is subjective: for the same Bangalore query the relevant count ranged from 37 to 99 across runs. Skill counts move between runs too.
- **Outlook is a demand-side proxy.** Talent supply is not measured; the thresholds (30/10 postings, 60% concentration, 1.25x freshness, 20 employers) are hand-picked, not tuned.
- **Zero postings is ambiguous.** An empty result defaults to "Hard to fill", but I cannot tell a non-existent role from an API error (one run had an HTTP 503 on a title variant).
- **Salary.** Often under 10% of postings disclose pay, so bands are frequently withheld or Low. Predicted Adzuna salaries are excluded. Currency is set per country, with no conversion.
- **Clarify step follows the user.** If an answer changes the role entirely, the agent follows it.
- **Environment.** `langgraph` is pinned below 1.3.2 because a newer dependency was blocked on my machine.

## What's next
A second pause to approve or edit the search plan before fetching; a small web UI for the pause; pagination and full job descriptions for better skill coverage; a fallback model and tests that replay saved API responses; a LangGraph Store for remembered preferences such as currency; and a small evaluation set to tune the confidence and outlook thresholds instead of guessing them.