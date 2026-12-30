import json
from collections import Counter

def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

name = "dataset_docs_private"
questions = load(f"data/datasets/private/AnsweredQuestions/{name}.json")
results = load("evaluations/retrieval/2026-12-30_18-40-01/"
               f"search_results/{name}_search_results.json")
indexed = {c["file_path"] for c in load("data/processed/metadata.json")}
found = {r["question_id"]: r["retrieved_sources"][:5]
         for r in results["search_results"]}

def iou(a, b):
    a1, a2 = a["first_character_index"], a["last_character_index"]
    b1, b2 = b["first_character_index"], b["last_character_index"]
    inter = max(0, min(a2, b2) - max(a1, b1))
    return inter / max(1, a2 - a1 + b2 - b1 - inter)

reasons = Counter()
for q in questions["rag_questions"]:
    top = found.get(q["question_id"], [])
    refs = q["sources"]
    if any(r["file_path"] == s["file_path"] and iou(r, s) >= 0.05
           for r in top for s in refs):
        continue
    files = {s["file_path"] for s in refs}
    if not files & indexed:
        reason = "file not indexed"
    elif files & {r["file_path"] for r in top}:
        reason = "right file, wrong chunk"
    else:
        reason = "wrong file"
    reasons[reason] += 1
    print(reason, "|", q["question"], "|", sorted(files))
print(reasons)