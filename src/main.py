import argparse
import json
import re
import uuid
from pathlib import Path
from langgraph.types import Command
from src.graph import build_graph
from src.brief import to_markdown


def _print_plan(plan: dict):
    titles = ", ".join(plan.get("title_variants", []))
    print("\n--- Search plan review ---")
    print(f"Title variants: {titles}")
    print(f"Where:          {plan.get('where', '')}")
    print(f"Country:        {plan.get('country', '')}")
    print(f"Max days old:   {plan.get('max_days_old', '')}")


def _prompt_plan_decision():
    for attempt in range(2):
        raw = input("\nPress Enter to approve, or type edits as JSON:\n> ").strip()
        if raw == "" or raw.lower() == "yes":
            return raw
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as e:
            print(f"Invalid JSON ({e.msg}).")
            if attempt == 0:
                continue
            print("Approving plan as is.")
            return ""
        if not isinstance(parsed, dict):
            print('Invalid edits: please enter a JSON object (e.g. {"where": "Mumbai"}).')
            if attempt == 0:
                continue
            print("Approving plan as is.")
            return ""
        return parsed
    return ""


def run(request: str, folder: str | None = None, review_plan: bool = False):
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    initial_state = {"request": request}
    if review_plan:
        initial_state["review_plan"] = True
    result = graph.invoke(initial_state, config)

    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        if "questions" in payload:
            print("\n--- Agent ko clarification chahiye ---")
            answers = [input(f"\n{q}\n> ") for q in payload["questions"]]
            result = graph.invoke(Command(resume=answers), config)
        elif "plan" in payload:
            _print_plan(payload["plan"])
            decision = _prompt_plan_decision()
            result = graph.invoke(Command(resume=decision), config)
        else:
            raise ValueError(f"Unsupported interrupt payload: {payload}")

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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("request", nargs="?", default="Data Analyst, Bangalore",
                        help="Hiring request, e.g. 'Data Analyst, Bangalore'")
    parser.add_argument("folder", nargs="?", default=None,
                        help="Optional subfolder name under samples/")
    parser.add_argument("--review-plan", action="store_true",
                        help="Pause after planning to review or edit the search plan")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    run(args.request, args.folder, review_plan=args.review_plan)