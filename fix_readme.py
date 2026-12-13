from pathlib import Path

p = Path("README.md")
lines = p.read_text(encoding="utf-8").split("\n")
new = ("- `samples/4-plan-review-data-analyst` - clear request run with `--review-plan`; "
       "the search plan was edited at the second pause (max_days_old 30 -> 60)")

if any("samples/4-plan-review-data-analyst" in l for l in lines):
    print("already present")
else:
    for i, l in enumerate(lines):
        if l.startswith("- `samples/3-no-results-basket-weaver`"):
            lines.insert(i + 1, new)
            p.write_text("\n".join(lines), encoding="utf-8")
            print("added after line", i + 1)
            break
    else:
        print("MISSING: samples/3 line not found")