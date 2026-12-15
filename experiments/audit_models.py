"""Recompute the model comparison from per-recording edit counts."""

import csv
from pathlib import Path

with (Path(__file__).resolve().parents[1] / "reports/model-comparison.csv").open(encoding="utf8") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 184
print("model      hits    short CER    answer CER")
for model in ["base", "V1", "V2", "V3", "V4", "V5", "V6", "human162"]:
    scores = []
    for group, size, chars in [("term", 18, 360), ("answer", 5, 520)]:
        subset = [r for r in rows if r["model"] == model and r["group"] == group]
        assert sorted(int(r["case"]) for r in subset) == list(range(1, size + 1))
        assert sum(int(r["chars"]) for r in subset) == chars
        if group == "term":
            hits = sum(int(r["term_hit"]) for r in subset)
        scores.append(sum(int(r["edits"]) for r in subset) / chars)
    print(f"{model:9} {hits:2}/18    {scores[0]:7.2%}      {scores[1]:7.2%}")
