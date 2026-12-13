import re
from collections import Counter
from typing import Literal
from pydantic import BaseModel, Field
from src.llm import get_llm

# ---- Thresholds (heuristics: write-up me justify karna, data se tune nahi hue) ----
HIGH_N = 30                  # n >= 30 High
MEDIUM_N = 10                # 10-29 Medium, <10 Low
SKILL_MIN_MENTIONS = 5       # skill Medium tab, jab sample 30+ ho aur skill 5+ postings me ho
MIN_LEAD_MENTIONS = 3        # lead skill ke liye kam se kam itni postings
MIN_SALARIES_FOR_BAND = 5    # isse kam disclosed salaries pe band nahi dete
MIN_POSTINGS_FOR_OUTLOOK = 10
BRISK_FACTOR = 1.25          # last-7-day share, even pace (7/days) ka 1.25x+ ho to "brisk"
MANY_EMPLOYERS = 20          # itne distinct employers = "many"
CONCENTRATED_TOP3 = 0.60     # top 3 employers >= 60% postings = concentrated


def confidence(n: int) -> str:
    if n >= HIGH_N:
        return "High"
    if n >= MEDIUM_N:
        return "Medium"
    return "Low"


def skill_confidence(mentions: int, total: int) -> str:
    """Adzuna sirf snippet deta hai, isliye skill kabhi High nahi."""
    return "Medium" if (total >= HIGH_N and mentions >= SKILL_MIN_MENTIONS) else "Low"


# ---------- Final brief schema ----------
class Insight(BaseModel):
    text: str
    confidence: Literal["High", "Medium", "Low"]
    postings_behind: int
    evidence_posting_ids: list[str] = Field(default_factory=list)


class SalaryBand(BaseModel):
    currency: str
    period: str
    low: int | None = None
    high: int | None = None
    basis: str


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand
    lead_skills: list[str]


class Outlook(BaseModel):
    label: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Outlook
    run_notes: list[str]


# ---------- Schema jo LLM bharta hai (sirf text; numbers aur outlook label Python se) ----------
class FactText(BaseModel):
    fact_id: str = Field(description="ID of the fact, copied exactly")
    text: str = Field(description="One clear sentence stating this fact, using only the numbers given")


class LLMBrief(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location, using only given numbers")
    insights: list[FactText]
    job_title: str = Field(description="Recommended job title for the ad")
    lead_skills: list[str] = Field(description="3-5 skills to lead the job description with, chosen ONLY from the skill facts")
    outlook_reason: str = Field(description="One line explaining the given outlook label using the given signals")


# ---------- Number guard: LLM koi naya number nahi la sakta ----------
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> set:
    out = set()
    for m in _NUM.findall(text or ""):
        m = m.replace(",", "")
        if "." in m:
            m = m.rstrip("0").rstrip(".")
        out.add(m)
    return out


def _grounded(text: str, *sources: str) -> bool:
    """True agar text ka har number kisi source (Python fact) me maujood ho."""
    allowed = set()
    for s in sources:
        allowed |= _numbers(s)
    return bool(text and text.strip()) and _numbers(text) <= allowed


# ---------- Employer stats (name variants merge: 'WSP' + 'WSP USA') ----------
_SUFFIX = {"usa", "us", "india", "inc", "llc", "ltd", "limited", "pvt", "private",
           "corp", "corporation", "hotels", "resorts"}


def _employer_key(name: str) -> str:
    words = re.sub(r"[^a-z0-9 ]", " ", name.lower()).split()
    core = [w for w in words if w not in _SUFFIX]
    return " ".join(core) or " ".join(words)


def _employer_stats(postings: list) -> dict:
    groups, display = Counter(), {}
    for p in postings:
        c = p.get("company")
        if not c:
            continue
        k = _employer_key(c)
        groups[k] += 1
        display.setdefault(k, c)
    known = sum(groups.values())
    top = groups.most_common(3)
    return {
        "known": known,
        "distinct": len(groups),
        "top3_share": round(sum(c for _, c in top) / known, 2) if known else 0.0,
        "top3": [(display[k], c) for k, c in top],
    }


# ---------- Hiring outlook: Python rules ----------
def decide_outlook(postings: list, a: dict, plan: dict) -> dict:
    n = len(postings)
    emp = _employer_stats(postings)
    days = max(plan["max_days_old"], 7)
    fresh_share = (a["demand"]["posted_last_7_days"] / n) if n else 0.0
    expected = min(7 / days, 1.0)
    brisk = fresh_share >= BRISK_FACTOR * expected

    if n < MIN_POSTINGS_FOR_OUTLOOK:
        label = "Hard to fill"
        rule = (f"Only {n} relevant postings: too little data to assess; the role may be niche or mis-specified "
                f"(not a measured shortage).")
    elif emp["top3_share"] >= CONCENTRATED_TOP3:
        label = "Favourable"
        rule = (f"Top 3 employers hold {round(emp['top3_share'] * 100)}% of postings, so demand is concentrated "
                f"in few employers and fewer compete for the same talent.")
    elif brisk and emp["distinct"] >= MANY_EMPLOYERS:
        label = "Competitive"
        rule = (f"{emp['distinct']} distinct employers are posting and {round(fresh_share * 100)}% of postings are from "
                f"the last 7 days (about {round(expected * 100)}% would be expected if posting were even).")
    elif not brisk:
        label = "Favourable"
        rule = (f"Hiring pace is not unusually brisk: {round(fresh_share * 100)}% of postings are from the last 7 days "
                f"(about {round(expected * 100)}% expected if posting were even), spread over {emp['distinct']} distinct employers.")
    else:
        label = "Favourable"
        rule = (f"Posting pace is brisk, but only {emp['distinct']} distinct employers are hiring "
                f"(fewer than {MANY_EMPLOYERS}), so competition for the same talent looks limited.")
    return {"label": label, "rule": rule, "fresh_share": fresh_share, "expected": expected, "emp": emp}


# ---------- Facts (Python se, traceable) ----------
def build_facts(a: dict, plan: dict, postings: list) -> list:
    d, s = a["demand"], a["salary"]
    n = d["relevant_postings"]
    facts = [{
        "id": "demand", "n": n, "evidence": [],
        "fact": (f"{n} unique relevant postings in the last {plan['max_days_old']} days (a sample, not total market size); "
                 f"median age {d['median_age_days']} days; {d['posted_last_7_days']} posted in the last 7 days."),
    }]
    emp = _employer_stats(postings)
    if emp["known"]:
        top = ", ".join(f"{name} ({c})" for name, c in emp["top3"])
        facts.append({"id": "employers", "n": emp["known"], "evidence": [],
                      "fact": (f"{emp['distinct']} distinct employers (name variants merged); top 3 are {top}, "
                               f"together {round(emp['top3_share'] * 100)}% of postings.")})
    k = s["postings_with_salary"]
    facts.append({
        "id": "pay_transparency", "n": s["postings_total"], "evidence": [],
        "fact": f"{k} of {s['postings_total']} postings disclose pay ({round(s['disclosure_rate'] * 100)}%).",
    })
    if k >= 1:
        band = f"; middle 50% {s['p25']:,}-{s['p75']:,}" if "p25" in s else ""
        facts.append({
            "id": "salary", "n": k, "evidence": s.get("salary_posting_ids", [])[:10],
            "fact": f"Median disclosed salary is {s['median']:,} {s['currency']} per {s['period']}{band} (based on {k} postings).",
        })
    for i, sk in enumerate(a.get("skills", [])[:5], 1):
        facts.append({
            "id": f"skill_{i}", "n": sk["postings"], "evidence": sk["posting_ids"][:10],
            "confidence": skill_confidence(sk["postings"], n),
            "fact": f"{sk['skill']} is requested in {sk['postings']} of {n} postings ({round(sk['share'] * 100)}%).",
        })
    for f in facts:
        f.setdefault("confidence", confidence(f["n"]))
    return facts


def _salary_band(a: dict) -> SalaryBand:
    s = a["salary"]
    k = s["postings_with_salary"]
    if k >= MIN_SALARIES_FOR_BAND and "p25" in s:
        return SalaryBand(currency=s["currency"], period=s["period"], low=s["p25"], high=s["p75"],
                          basis=f"Middle 50% of {k} disclosed (non-estimated) salaries")
    if k >= 1:
        return SalaryBand(currency=s["currency"], period=s["period"],
                          basis=f"Only {k} posting(s) disclose pay (median {s['median']:,} {s['currency']}); too few to recommend a band")
    return SalaryBand(currency=s["currency"], period=s["period"], basis="No posting disclosed pay; no band computed")


def make_brief(state: dict) -> dict:
    a, plan = state["analysis"], state["plan"]
    postings = state.get("postings", [])
    role, location = state.get("role", ""), state.get("location", "")

    notes = [f"Postings analysed: {len(postings)}"]
    for qa in state.get("clarifications", []):
        notes.append(f"Asked: {qa['question']} -> Answered: {qa['answer']}")
    notes.extend(state.get("run_notes", []))
    notes.append("Adzuna returns only a description snippet per posting, so skill counts likely undercount.")
    notes.append("Postings are a sample (first page per title variant), not the total market size.")

    # Empty case: LLM ki zarurat nahi, kuch bhi invent nahi karna
    if a.get("empty"):
        notes.append("Assumption: with zero postings, outlook defaults to 'Hard to fill'; this is not a measured result.")
        brief = MarketBrief(
            role=role, location=location,
            summary=f"No relevant postings were found for {role} in {location}, so no market statistics could be computed.",
            insights=[Insight(text="No postings found, so demand, pay and skills could not be assessed.",
                              confidence="Low", postings_behind=0)],
            recommendations=Recommendations(
                job_title=role,
                salary_band=SalaryBand(currency="N/A", period="N/A", basis="No data"),
                lead_skills=[]),
            hiring_outlook=Outlook(label="Hard to fill", reason="No visible postings; the role may be niche or mis-specified (unverified)."),
            run_notes=notes)
        return brief.model_dump()

    facts = build_facts(a, plan, postings)
    outlook = decide_outlook(postings, a, plan)
    notes.append(f"Outlook rule fired: {outlook['rule']}")

    facts_for_llm = [{"id": f["id"], "fact": f["fact"], "n": f["n"], "confidence": f["confidence"]} for f in facts]
    prompt = f"""You write a talent market brief for a customer success manager.
Role: {role}
Location: {location}

FACTS (these are the only numbers you may use):
{facts_for_llm}

HIRING OUTLOOK (already decided by rules, do NOT change it): {outlook['label']}
Rule that produced it: {outlook['rule']}

Rules:
- Do NOT invent or change any number. Write exactly one insight text per fact_id.
- If a fact has confidence Low, word it cautiously ("only", "directional").
- Postings are a sample, not the total market: never call the market "small" or "modest" from the count alone.
- lead_skills must come only from the skill_* facts.
- outlook_reason: one line explaining the label from the rule; say it is a demand-side proxy (talent supply is not measured).
- recommended job_title: the clearest, most common title for this role."""

    out, err = None, None
    for _ in range(2):  # LLM fail ho to ek aur try, phir Python-only fallback
        try:
            out = get_llm().with_structured_output(LLMBrief).invoke(prompt)
            break
        except Exception as e:
            err = type(e).__name__

    all_fact_text = [f["fact"] for f in facts]
    replaced = 0
    if out is None:
        notes.append(f"Wording LLM failed ({err}); the text below is generated directly from the computed facts.")
        summary = " ".join(f["fact"] for f in facts[:2])
        text_by_id = {}
        job_title = role
        lead_raw = []
        reason = outlook["rule"]
    else:
        summary = out.summary
        if not _grounded(summary, *all_fact_text, outlook["rule"]):
            summary = " ".join(f["fact"] for f in facts[:2])
            replaced += 1
        text_by_id = {x.fact_id: x.text for x in out.insights}
        job_title = out.job_title.strip() or role
        lead_raw = out.lead_skills
        reason = out.outlook_reason
        if not _grounded(reason, *all_fact_text, outlook["rule"]):
            reason = outlook["rule"]
            replaced += 1

    insights = []
    for f in facts:
        text = text_by_id.get(f["id"])
        if not _grounded(text, f["fact"]):
            if text is not None:
                replaced += 1
            text = f["fact"]
        insights.append(Insight(text=text, confidence=f["confidence"],
                                postings_behind=f["n"], evidence_posting_ids=f["evidence"]))
    if replaced:
        notes.append(f"{replaced} LLM sentence(s) contained a number not in the computed facts and were replaced by the Python fact.")

    eligible = {sk["skill"].lower(): sk["skill"] for sk in a.get("skills", []) if sk["postings"] >= MIN_LEAD_MENTIONS}
    lead = list(dict.fromkeys(eligible[x.lower()] for x in lead_raw if x.lower() in eligible))[:5]
    if not lead:
        lead = [sk["skill"] for sk in a.get("skills", []) if sk["postings"] >= MIN_LEAD_MENTIONS][:3]
        if lead:
            notes.append("LLM lead skills were not usable; used the top counted skills.")
    if not lead:
        notes.append(f"No skill appears in {MIN_LEAD_MENTIONS}+ postings, so no lead skills are recommended.")

    brief = MarketBrief(
        role=role, location=location, summary=summary, insights=insights,
        recommendations=Recommendations(job_title=job_title, salary_band=_salary_band(a), lead_skills=lead),
        hiring_outlook=Outlook(label=outlook["label"], reason=reason),
        run_notes=notes)
    return brief.model_dump()


# ---------- Markdown ----------
def to_markdown(b: dict) -> str:
    sb = b["recommendations"]["salary_band"]
    band = (f"{sb['low']:,}-{sb['high']:,} {sb['currency']} per {sb['period']}" if sb["low"] is not None else "n/a")
    lines = [f"# Talent Market Brief: {b['role']}, {b['location']}", "",
             "## Summary", b["summary"], "", "## Insights"]
    for i in b["insights"]:
        lines.append(f"- **[{i['confidence']}]** {i['text']} _(postings behind this: {i['postings_behind']})_")
    r = b["recommendations"]
    lines += ["", "## Recommendations",
              f"- **Job title:** {r['job_title']}",
              f"- **Salary band:** {band} ({sb['basis']})",
              f"- **Lead the JD with:** {', '.join(r['lead_skills']) or 'n/a'}",
              "", "## Hiring outlook",
              f"**{b['hiring_outlook']['label']}**: {b['hiring_outlook']['reason']}",
              "", "## Run notes"]
    lines += [f"- {n}" for n in b["run_notes"]]
    return "\n".join(lines) + "\n"