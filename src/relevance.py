from pydantic import BaseModel, Field
from src.llm import get_llm

BATCH_SIZE = 50


class RelevantIds(BaseModel):
    relevant_ids: list[str] = Field(description="IDs of postings that are genuinely for the target role")


def _classify(batch: list[dict], role: str, variants: list[str]) -> set[str]:
    text = "\n\n".join(
        f"ID: {p['id']}\nTitle: {p['title']}\nCompany: {p['company']}\nSnippet: {(p.get('description') or '')[:300]}"
        for p in batch
    )
    prompt = f"""Target role: {role}
Acceptable equivalent titles: {variants}

From the job postings below, return the IDs of postings that are hiring for the target role
or a close equivalent (same function, similar seniority, even if the exact title differs).
When unsure, KEEP the posting. Exclude only postings that are clearly a different job
that merely shares a keyword, and postings that are not real jobs (e.g. resume-writing services, course ads).
Copy IDs exactly.

{text}"""
    out = get_llm().with_structured_output(RelevantIds).invoke(prompt)
    return set(out.relevant_ids) & {p["id"] for p in batch}


def filter_relevant(postings: list[dict], role: str, variants: list[str], notes: list[str]) -> list[dict]:
    if not postings:
        return postings
    kept, dropped, failed = [], 0, 0
    for i in range(0, len(postings), BATCH_SIZE):
        batch = postings[i:i + BATCH_SIZE]
        ids = None
        for _ in range(2):  # malformed output pe ek retry
            try:
                ids = _classify(batch, role, variants)
                break
            except Exception:
                continue
        if ids is None:      # fail-open: filter fail ho to postings mat phenko
            kept.extend(batch)
            failed += len(batch)
            continue
        kept.extend(p for p in batch if p["id"] in ids)
        dropped += sum(1 for p in batch if p["id"] not in ids)
    notes.append(f"Relevance filter: kept {len(kept)}, dropped {dropped} off-topic postings.")
    if failed:
        notes.append(f"Relevance filter failed for {failed} postings; kept them unfiltered.")
    return kept
