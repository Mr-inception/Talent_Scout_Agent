import json
import re
import sys
import uuid
from pathlib import Path
from langgraph.types import Command
from src.graph import build_graph
from src.brief import to_markdown


def run(request: str, folder: str | None = None):
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    result = graph.invoke({"request": request}, config)

    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print("\n--- Agent ko clarification chahiye ---")
        answers = [input(f"\n{q}\n> ") for q in payload["questions"]]
        result = graph.invoke(Command(resume=answers), config)

    brief = result["brief"]
    md = to_markdown(brief)

    slug = folder or re.sub(r"[^a-z0-9]+", "-", request.lower()).strip("-")[:40]
    out_dir = Path("samples") / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "brief.json").write_text(json.dumps(brief, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "brief.md").write_text(md, encoding="utf-8")
    (out_dir / "questions.json").write_text(
        json.dumps({"request": request, "clarifications": result.get("clarifications", [])}, indent=2, ensure_ascii=False),
        encoding="utf-8")

    print(md)
    print(f"(saved to {out_dir})")


if __name__ == "__main__":
    req = sys.argv[1] if len(sys.argv) > 1 else "Data Analyst, Bangalore"
    run(req, sys.argv[2] if len(sys.argv) > 2 else None)