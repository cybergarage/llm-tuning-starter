"""Read the saved before/after outputs without calling a model."""
import argparse
import json
from pathlib import Path

FIELDS = ("schema", "category", "priority", "evidence", "exact")


def compare(root):
    root = Path(root)
    before, after = (json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
                     for name in ("base", "lora"))
    if [(s["id"], s["expected"]) for s in before["samples"]] != [
            (s["id"], s["expected"]) for s in after["samples"]]:
        raise ValueError("The two runs did not use the same questions and answers.")
    if before["cases"] != after["cases"] or before["cases"] != len(before["samples"]):
        raise ValueError("Sample counts do not match.")
    n = before["cases"]
    lines = ["metric          before    after"]
    for field in FIELDS:
        lines.append(f"{field:<14} {before['counts'][field]:>2}/{n}     {after['counts'][field]:>2}/{n}")
    pairs = list(zip(before["samples"], after["samples"]))
    pick = next(((a, b) for a, b in pairs if a["answer"] is None and b["answer"] is not None
                 and b["answer"] != b["expected"]), None)
    if pick is None:
        pick = next(((a, b) for a, b in pairs if a["answer"] != b["answer"]
                     or a["raw"] != b["raw"]), None)
    if pick is None:
        lines.append("No changed output found; showing the first evaluation case.")
        pick = pairs[0]
    a, b = pick
    lines.append("case: " + a["id"])
    for key, val in (("expected", a["expected"]), ("before", a["raw"]), ("after", b["raw"])):
        lines.append(f"{key}: " + json.dumps(val, ensure_ascii=False))
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(compare(parser.parse_args().run))
