import re
from pydantic import ValidationError
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Send, RetryPolicy

from src.config import require_keys
from src.llm import get_llm
from src.state import ScoutState, ClarityCheck, SearchPlan, BatchInput
from src.tools import search_jobs
from src.analysis import compute_stats, make_batches, extract_batch, merge_skills
from src.brief import make_brief
from src.relevance import filter_relevant

MAX_CLARIFY_ROUNDS = 2
MAX_FETCH_ATTEMPTS = 3   # 1 pehli fetch + max 2 broaden retries
MIN_POSTINGS = 30        # isse kam relevant postings = "too few"
MAX_QUERIES = 6          # ek fetch me zyada se zyada itni searches


# ---------- Clarify step ----------
def check_clarity(state: ScoutState):
    qa = state.get("clarifications", [])
    qa_text = "\n".join(f"Q: {x['question']}\nA: {x['answer']}" for x in qa) or "None yet"
    prompt = f"""You are the intake step of a job-market research agent.
Decide if the hiring request is specific enough to search a jobs API.

Hiring request: {state['request']}

Clarifying Q&A so far:
{qa_text}

Rules:
- Ambiguous role (e.g. just "Engineer") or ambiguous location (e.g. just "Texas") -> is_clear=false.
- If clear, set is_clear=true and questions=[].
- If not clear, ask 1-3 short, targeted questions.
- Always fill role and location with your best understanding."""
    result = get_llm().with_structured_output(ClarityCheck).invoke(prompt)
    return {
        "role": result.role,
        "location": result.location,
        "is_clear": result.is_clear,
        "clarifying_questions": [] if result.is_clear else result.questions[:3],
    }


def ask_user(state: ScoutState):
    # Yahan graph PAUSE hota hai. Resume pe interrupt() ki return value = user ke answers
    answers = interrupt({"questions": state["clarifying_questions"]})
    if isinstance(answers, str):
        answers = [answers]
    elif not isinstance(answers, (list, tuple)):
        answers = []
    pairs = [{"question": q, "answer": str(a)} for q, a in zip(state["clarifying_questions"], answers)]
    return {
        "clarifications": pairs,
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
    }


def route_after_check(state: ScoutState):
    """Routing decision 1: clarify ya skip."""
    if state["is_clear"] or state.get("clarify_rounds", 0) >= MAX_CLARIFY_ROUNDS:
        return "plan_search"
    return "ask_user"


# ---------- Plan + fetch ----------
def plan_search(state: ScoutState):
    qa = state.get("clarifications", [])
    qa_text = "\n".join(f"Q: {x['question']}\nA: {x['answer']}" for x in qa) or "None"
    prompt = f"""Create a job-postings search plan.
Original request: {state['request']}
Understood role: {state['role']}
Understood location: {state['location']}
Clarifications: {qa_text}

Give 2-4 title variants (close synonyms of the role, same occupation only), the location string for the API,
the Adzuna country code, max_days_old=30 and target_postings=100."""
    plan = get_llm().with_structured_output(SearchPlan).invoke(prompt)
    variants = [t.strip() for t in plan.title_variants if t and t.strip()] or [state["role"]]
    plan_dict = plan.model_dump()
    plan_dict["title_variants"] = variants
    notes = [f"Search plan: titles={variants}, where='{plan.where}', country={plan.country}, days={plan.max_days_old}"]
    if not state.get("is_clear"):
        notes.append("Request stayed vague after max clarification rounds; proceeding with assumptions.")
    return {"plan": plan_dict, "postings": [], "fetch_attempts": 0, "run_notes": notes}


EDITABLE_PLAN_KEYS = ("title_variants", "where", "country", "max_days_old")


def apply_plan_edits(plan: dict, edits) -> tuple[dict, list[str]]:
    """Validate and apply user edits to a SearchPlan dict, ignoring invalid fields."""
    updated = dict(plan)
    if edits is None or edits == {} or (isinstance(edits, str) and edits.strip().lower() in ("", "yes")):
        return updated, ["Plan approved by user without changes."]
    if not isinstance(edits, dict):
        return updated, [f"Plan edit rejected (expected dict, got {type(edits).__name__}); kept original plan."]

    changed = []
    notes = []
    for key, raw_val in edits.items():
        if key not in EDITABLE_PLAN_KEYS:
            notes.append(f"Plan edit rejected for '{key}': field cannot be edited.")
            continue

        val = raw_val
        if key == "title_variants":
            if isinstance(val, list) and all(isinstance(x, str) for x in val):
                val = [x.strip() for x in val if x.strip()]
            if not isinstance(val, list) or not val:
                notes.append(f"Plan edit rejected for '{key}': must be a non-empty list of strings (kept {updated.get(key)!r}).")
                continue
        elif key == "where":
            if isinstance(val, str):
                val = val.strip()
            if not isinstance(val, str) or not val:
                notes.append(f"Plan edit rejected for '{key}': must be a non-empty string (kept {updated.get(key)!r}).")
                continue
        elif key == "max_days_old":
            if isinstance(val, int) and not isinstance(val, bool) and val <= 0:
                notes.append(f"Plan edit rejected for '{key}': must be a positive integer (kept {updated.get(key)!r}).")
                continue

        candidate = {**updated, key: val}
        try:
            validated = SearchPlan.model_validate(candidate, strict=True)
        except ValidationError:
            notes.append(f"Plan edit rejected for '{key}': invalid value {raw_val!r} (kept {updated.get(key)!r}).")
            continue

        new_val = getattr(validated, key)
        if new_val != updated.get(key):
            changed.append(f"{key}: {updated.get(key)!r} -> {new_val!r}")
            updated[key] = new_val

    if changed:
        notes.insert(0, f"Plan edited by user: {'; '.join(changed)}")
    elif not notes:
        notes.append("Plan approved by user without changes.")
    return updated, notes


def approve_plan(state: ScoutState):
    # Optional doosra HITL pause: resume pe "" / "yes" ya edits dict aata hai
    resume_val = interrupt({"plan": state["plan"]})
    new_plan, notes = apply_plan_edits(state["plan"], resume_val)
    return {"plan": new_plan, "run_notes": notes}


def route_after_plan(state: ScoutState):
    """Optional plan review: sirf review_plan=True ho to approve_plan pe bhejo."""
    if state.get("review_plan"):
        return "approve_plan"
    return "fetch_postings"


def _norm(s):
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def dedupe(postings: list) -> list:
    seen_ids, seen_keys, out = set(), set(), []
    for p in postings:
        key = (_norm(p.get("title")), _norm(p.get("company")), _norm(p.get("location")))
        if p.get("id") in seen_ids or key in seen_keys:
            continue
        seen_ids.add(p.get("id"))
        seen_keys.add(key)
        out.append(p)
    return out


def fetch_postings(state: ScoutState):
    plan = state["plan"]
    attempt = state.get("fetch_attempts", 0) + 1
    titles = [t for t in plan.get("title_variants", []) if isinstance(t, str) and t.strip()] or [state["role"]]
    notes = []

    # Model tool calls karta hai; hum uske calls safely padhte hain (galat format se crash nahi)
    requested = []
    prompt = f"""You are the data-gathering step of a job-market agent.
Call the search_jobs tool once for EACH of these title variants: {titles}
Use where='{plan['where']}', country='{plan['country']}', max_days_old={plan['max_days_old']}.
Make all the tool calls now."""
    try:
        resp = get_llm().bind_tools([search_jobs]).invoke(prompt)
        for c in (resp.tool_calls or []):
            args = c.get("args") if isinstance(c, dict) else None
            what = args.get("what") if isinstance(args, dict) else None
            if isinstance(what, str) and what.strip():
                requested.append(what.strip())
    except Exception as e:
        notes.append(f"Tool-calling step failed ({type(e).__name__}); searching the planned titles directly.")

    queries = list(dict.fromkeys(requested))
    have = {q.lower() for q in queries}
    missing = [t for t in titles if t.lower() not in have]
    if missing:
        notes.append(f"Model's tool calls covered {len(titles) - len(missing)} of {len(titles)} planned titles; searched the rest directly: {missing}")
    queries = (queries + missing)[:MAX_QUERIES]

    existing = list(state.get("postings", []))        # pichle attempts ke relevant postings
    seen_before = {p["id"] for p in existing}
    fetched = []
    for q in queries:
        # where/country/days plan se pin karte hain taaki model hallucinate na kare
        args = {"what": q, "where": plan["where"], "country": plan["country"], "max_days_old": plan["max_days_old"]}
        try:
            out = search_jobs.invoke(args)
        except Exception as e:
            out = {"ok": False, "error": type(e).__name__, "jobs": []}
        if out.get("ok"):
            fetched.extend(out["jobs"])
        else:
            notes.append(f"Search failed for '{q}': {out.get('error')}")

    # loop ke BAAD: dedupe, sirf naye postings pe relevance filter (ek hi baar)
    fresh = [p for p in dedupe(existing + fetched) if p["id"] not in seen_before]
    relevant_new = filter_relevant(fresh, state["role"], titles, notes)
    postings = existing + relevant_new
    notes.append(f"Fetch attempt {attempt}: {len(queries)} search(es), {len(fetched)} raw -> "
                 f"{len(fresh)} new unique -> {len(relevant_new)} relevant (total kept {len(postings)})")
    return {"postings": postings, "fetch_attempts": attempt, "run_notes": notes}


def route_after_fetch(state: ScoutState):
    """Routing decision 2: enough postings ya broaden karke dobara fetch."""
    if len(state["postings"]) >= MIN_POSTINGS or state["fetch_attempts"] >= MAX_FETCH_ATTEMPTS:
        return "compute_stats"
    return "broaden_search"


def broaden_search(state: ScoutState):
    plan = dict(state["plan"])
    if state["fetch_attempts"] == 1:
        plan["max_days_old"] = 90
        note = "Too few postings: broadened date range to 90 days."
    else:
        plan["max_days_old"] = 180
        parts = [p.strip() for p in plan["where"].split(",")]
        if len(parts) > 1:
            plan["where"] = parts[-1]
        note = f"Still too few postings: date range 180 days, location '{plan['where']}'."
    return {"plan": plan, "run_notes": [note]}


# ---------- Analysis (fan-out / fan-in with Send) ----------
def compute_stats_node(state: ScoutState):
    postings = state["postings"]
    notes = []
    if len(postings) < MIN_POSTINGS:
        notes.append(f"Only {len(postings)} postings after {state['fetch_attempts']} attempts; findings are low confidence.")
    stats = compute_stats(postings, state["plan"]["country"])
    if stats.get("empty"):
        notes.append("No postings found; analysis skipped.")
    return {"analysis": stats, "run_notes": notes}


def fan_out_batches(state: ScoutState):
    """Conditional edge: har batch ke liye ek Send => batches parallel chalte hain."""
    postings = state["postings"]
    if not postings:
        return "merge_skills"
    batches = make_batches(postings)
    return [Send("extract_skills", {"batch": b, "batch_no": i, "total": len(batches)})
            for i, b in enumerate(batches, 1)]


def extract_skills(inp: BatchInput):
    # skill_results me reducer (operator.add) parallel outputs ko jod deta hai
    return {"skill_results": [extract_batch(inp)]}


def merge_skills_node(state: ScoutState):
    analysis = dict(state["analysis"])
    if analysis.get("empty"):
        return {"run_notes": []}
    skills, notes = merge_skills(state.get("skill_results", []), len(state["postings"]))
    analysis["skills"] = skills
    return {"analysis": analysis, "run_notes": notes}


def write_brief(state: ScoutState):
    return {"brief": make_brief(state)}


def build_graph():
    require_keys()   # keys missing ho to shuru me hi saaf error
    retry = RetryPolicy(max_attempts=3, initial_interval=2.0, backoff_factor=2.0, retry_on=Exception)

    g = StateGraph(ScoutState)
    g.add_node("check_clarity", check_clarity, retry_policy=retry)
    g.add_node("ask_user", ask_user)   # interrupt() wala node, retry nahi
    g.add_node("plan_search", plan_search, retry_policy=retry)
    g.add_node("approve_plan", approve_plan)   # interrupt() wala node, retry nahi
    g.add_node("fetch_postings", fetch_postings, retry_policy=retry)
    g.add_node("broaden_search", broaden_search)
    g.add_node("compute_stats", compute_stats_node)
    g.add_node("extract_skills", extract_skills)   # apna 3-attempt loop analysis.extract_batch me
    g.add_node("merge_skills", merge_skills_node)
    g.add_node("write_brief", write_brief, retry_policy=retry)

    g.add_edge(START, "check_clarity")
    g.add_conditional_edges("check_clarity", route_after_check, ["ask_user", "plan_search"])
    g.add_edge("ask_user", "check_clarity")
    g.add_conditional_edges("plan_search", route_after_plan, ["approve_plan", "fetch_postings"])
    g.add_edge("approve_plan", "fetch_postings")
    g.add_conditional_edges("fetch_postings", route_after_fetch, ["broaden_search", "compute_stats"])
    g.add_edge("broaden_search", "fetch_postings")
    g.add_conditional_edges("compute_stats", fan_out_batches, ["extract_skills", "merge_skills"])
    g.add_edge("extract_skills", "merge_skills")
    g.add_edge("merge_skills", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=MemorySaver())