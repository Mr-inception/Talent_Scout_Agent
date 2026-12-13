import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pydantic import BaseModel, Field
from src.llm import get_llm

BATCH_SIZE = 40

CURRENCY = {"in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "de": "EUR",
            "fr": "EUR", "es": "EUR", "it": "EUR", "nl": "EUR", "at": "EUR", "be": "EUR",
            "br": "BRL", "mx": "MXN", "nz": "NZD", "pl": "PLN", "sg": "SGD", "za": "ZAR", "ch": "CHF"}

# Spelling variants merge karne ke liye (LLM ke canonical naming ke upar safety net)
ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "powerbi": "Power BI", "power bi": "Power BI", "microsoft power bi": "Power BI",
    "js": "JavaScript", "javascript": "JavaScript", "node": "Node.js", "nodejs": "Node.js",
    "node.js": "Node.js", "reactjs": "React", "react.js": "React", "react": "React",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "amazon web services": "AWS", "aws": "AWS", "gcp": "GCP", "google cloud": "GCP",
    "mysql": "MySQL", "sql": "SQL", "python": "Python", "tableau": "Tableau",
}
ALIASES.update({
    "pe": "Professional Engineer (PE)", "p.e.": "Professional Engineer (PE)",
    "professional engineer": "Professional Engineer (PE)",
    "professional engineer (pe)": "Professional Engineer (PE)",
    "pe license": "Professional Engineer (PE)", "pe licensure": "Professional Engineer (PE)",
    "eit": "Engineer in Training (EIT)", "e.i.t.": "Engineer in Training (EIT)",
    "engineer in training": "Engineer in Training (EIT)", "engineer-in-training": "Engineer in Training (EIT)",
})
ALIASES.update({
    "civil 3d": "AutoCAD Civil 3D", "autocad civil 3d": "AutoCAD Civil 3D",
    "autodesk civil 3d": "AutoCAD Civil 3D", "civil3d": "AutoCAD Civil 3D",
})


# ---------- Structured output schemas ----------
class PostingSkills(BaseModel):
    id: str = Field(description="The posting ID exactly as given")
    skills: list[str] = Field(description="Distinct technical/professional skills or tools explicitly named in this posting")


class SkillBatch(BaseModel):
    items: list[PostingSkills]


# ---------- Pure-Python stats (no LLM) ----------
def _age_days(created):
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max((datetime.now(timezone.utc) - dt).days, 0)
    except (ValueError, TypeError, AttributeError):
        return None


def compute_demand(postings: list[dict]) -> dict:
    ages = [a for a in (_age_days(p.get("created")) for p in postings) if a is not None]
    employers = Counter(p["company"] for p in postings if p.get("company"))
    return {
        "relevant_postings": len(postings),
        "median_age_days": statistics.median(ages) if ages else None,
        "posted_last_7_days": sum(1 for a in ages if a <= 7),
        "top_employers": [{"employer": e, "postings": c} for e, c in employers.most_common(8)],
    }


def compute_salary(postings: list[dict], country: str) -> dict:
    """Sirf real (non-predicted) salaries. Midpoint of min/max per posting."""
    disclosed = []
    for p in postings:
        lo, hi = p.get("salary_min"), p.get("salary_max")
        if p.get("salary_is_predicted"):
            continue
        vals = [v for v in (lo, hi) if v]
        if vals:
            disclosed.append((sum(vals) / len(vals), p["id"]))
    n, k = len(postings), len(disclosed)
    out = {
        "currency": CURRENCY.get(country, "UNKNOWN"),
        "period": "year",
        "postings_total": n,
        "postings_with_salary": k,
        "disclosure_rate": round(k / n, 2) if n else 0.0,
    }
    if k >= 1:
        mids = sorted(m for m, _ in disclosed)
        out["median"] = round(statistics.median(mids))
        if k >= 4:
            q = statistics.quantiles(mids, n=4, method="inclusive")
            out["p25"], out["p75"] = round(q[0]), round(q[2])
        out["min"], out["max"] = round(mids[0]), round(mids[-1])
        out["salary_posting_ids"] = [pid for _, pid in disclosed]
    return out


def compute_stats(postings: list[dict], country: str) -> dict:
    if not postings:
        return {"empty": True}
    return {"demand": compute_demand(postings), "salary": compute_salary(postings, country)}


# ---------- Skills: batches (parallel) + merge ----------
def make_batches(postings: list[dict]) -> list[list[dict]]:
    return [postings[i:i + BATCH_SIZE] for i in range(0, len(postings), BATCH_SIZE)]


def _canon(skill: str):
    key = skill.strip().lower()
    return key, ALIASES.get(key, skill.strip())


def extract_batch(inp: dict) -> dict:
    """Ek batch ke skills. Fail-soft: 3 attempts backoff ke saath, phir bhi fail to crash nahi, note jaata hai."""
    batch, no, total = inp["batch"], inp["batch_no"], inp["total"]
    text = "\n\n".join(f"ID: {p['id']}\nTitle: {p['title']}\nDescription: {p['description']}" for p in batch)
    prompt = f"""Extract skills from each job posting below.
Rules:
- Only skills/tools/technologies explicitly mentioned in that posting's text. Do not guess.
- Use the standard name (e.g. 'PostgreSQL' not 'Postgres', 'Power BI' not 'powerbi').
- Skip generic words like 'communication'. Also skip broad domain terms like 'AI', 'Data Analytics', 'Analytics', 'API'.
- Keep only named tools, languages, platforms, frameworks, methods or certifications (e.g. SQL, Power BI, AutoCAD, Six Sigma).
- Return one item per posting, with the ID copied exactly.

{text}"""
    valid_ids = {p["id"] for p in batch}
    last_err = None
    for attempt in range(3):
        try:
            res = get_llm().with_structured_output(SkillBatch).invoke(prompt)
            items = [{"id": it.id, "skills": it.skills} for it in res.items if it.id in valid_ids]  # hallucinated IDs ignore
            return {"batch_no": no, "items": items, "ok": True, "note": f"Skill batch {no}/{total}: {len(items)} postings parsed"}
        except Exception as e:
            last_err = type(e).__name__
            time.sleep(2 ** attempt)
    return {"batch_no": no, "items": [], "ok": False,
            "note": f"Skill batch {no}/{total} skipped after 3 attempts ({last_err}); those {len(batch)} postings have no skill data"}


def merge_skills(results: list[dict], total_postings: int):
    skill_ids, display, notes = defaultdict(set), {}, []
    ok_batches = 0
    for r in sorted(results, key=lambda r: r["batch_no"]):
        if not r["ok"]:
            notes.append(r["note"])
            continue
        ok_batches += 1
        for item in r["items"]:
            for s in item["skills"]:
                if not s.strip():
                    continue
                key, name = _canon(s)
                display.setdefault(key, name)
                skill_ids[key].add(item["id"])   # set => ek posting me ek hi baar count
    top = sorted(skill_ids.items(), key=lambda kv: -len(kv[1]))[:15]
    skills = [{"skill": display[k], "postings": len(ids), "share": round(len(ids) / total_postings, 2),
               "posting_ids": sorted(ids)[:50]} for k, ids in top]
    notes.append(f"Skills extracted in {len(results)} parallel batch(es) of up to {BATCH_SIZE} postings ({ok_batches} succeeded), then merged.")
    return skills, notes