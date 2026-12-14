"""Score released predictions against the released evaluation manifests.

    python -m benchmarks.score                      # all suites with answers in the manifests
    python -m benchmarks.score --gqa-questions val_balanced_questions.json   # also hydrate GQA answers

Metrics: CV-Bench official source-weighted accuracy ((ADE20K+COCO)/2 + Omni3D)/2; POPE accuracy/precision/
recall/F1 with the official POPE label rule; strict normalized exact match; Turkish ten-reference VQA consensus;
natural-spatial both-correct pairs. CV-Bench cap correction follows the frozen policy described in EVALUATION.md.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import unicodedata

HERE = Path(__file__).resolve().parent
MODELS = {"mavera": "mavera-9b-vlm", "qwen": "qwen3.5-9b-matched"}
CV_WEIGHTS = {"ADE20K": 0.25, "COCO": 0.25, "Omni3D": 0.50}
CHOICE = re.compile(r"^\s*(?:\(\s*([a-z])\s*\)|([a-z])(?=\s*[.):-]|\s*$))", re.I)
FINAL_CUE = re.compile(r"\b(?:answer|option|choice)\s*(?:is\s+|[:=]\s*)", re.I)
FINAL_OPTION = re.compile(r"^(?:\(\s*([A-Z])\s*\)|([A-Z])(?=\s*[.):-]|\s*$))", re.I)
NUMBERS = {w: str(i) for i, pair in enumerate((("zero", "sıfır"), ("one", "bir"), ("two", "iki"), ("three", "üç"),
           ("four", "dört"), ("five", "beş"), ("six", "altı"), ("seven", "yedi"), ("eight", "sekiz"),
           ("nine", "dokuz"), ("ten", "on"))) for w in pair}


def read_jsonl(path):
    with open(path) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalized(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold().replace("̇", "")))


def choice(text, count):
    match = CHOICE.match(text)
    letter = (match[1] or match[2]).upper() if match else ""
    return letter if letter and ord(letter) - ord("A") < count else ""


def final_choice(text, count, eos):
    """Leading option letter, else an explicit option letter on the final line of a completed (EOS) answer."""
    letter = choice(text, count)
    if letter or not eos:
        return letter
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    final = re.sub(r"[*_`]", "", lines[-1]).strip()
    cues = list(FINAL_CUE.finditer(final))
    final = final[cues[-1].end():] if cues else final[2:].lstrip() if final.startswith("- ") else final
    match = FINAL_OPTION.match(final)
    if not match or re.search(r"\([A-Z]\)|\b(?:or|versus)\s+[A-Z]\b", final[match.end():]):
        return ""
    letter = (match[1] or match[2]).upper()
    return letter if ord(letter) - ord("A") < count else ""


def pope_label(text):
    first = text.split(".", 1)[0].replace(",", "")
    return "no" if any(word in ("No", "not", "no") for word in first.split(" ")) else "yes"


def consensus(text, references):
    key = lambda value: NUMBERS.get(normalized(value), normalized(value))
    guess, refs = key(text), [key(r) for r in references]
    return sum(min(1, sum(r == guess for r in refs[:i] + refs[i + 1:]) / 3) for i in range(len(refs))) / len(refs)


def cvbench(rows, pick):
    by_source = defaultdict(list)
    for row in rows:
        by_source[row["source"]].append(pick(row) == choice(row["answer"], len(row["choices"])))
    return {"score": sum(CV_WEIGHTS[s] * sum(v) / len(v) for s, v in by_source.items()), "n": len(rows),
            "by_source": {s: [sum(v), len(v)] for s, v in sorted(by_source.items())},
            "invalid": sum(not pick(r) for r in rows)}


def pope(rows):
    c = Counter((r["answer"], pope_label(r["generation"]["text"])) for r in rows)
    tp, fp, fn, tn = c["yes", "yes"], c["no", "yes"], c["yes", "no"], c["no", "no"]
    return {"score": (tp + tn) / len(rows), "n": len(rows), "precision": tp / (tp + fp), "recall": tp / (tp + fn),
            "f1": 2 * tp / (2 * tp + fp + fn), "yes_ratio": (tp + fp) / len(rows)}


def exact(rows):
    hits = [normalized(r["generation"]["text"]) == normalized(r["answer"]) for r in rows]
    return {"score": sum(hits) / len(rows), "n": len(rows), "hits": sum(hits)}


def score_suite(suite, rows):
    if suite == "cvbench":
        return cvbench(rows, lambda r: choice(r["generation"]["text"], len(r["choices"])))
    if suite == "pope":
        return pope(rows)
    result = exact(rows)
    if suite == "vqav2-tr":
        result["consensus"] = sum(consensus(r["generation"]["text"], r["references"]) for r in rows) / len(rows)
    if suite == "natural-spatial":
        pairs = defaultdict(list)
        for r in rows:
            pairs[r["pair_id"]].append(normalized(r["generation"]["text"]) == normalized(r["answer"]))
        result["both_correct"] = sum(all(v) for v in pairs.values()) / len(pairs)
        result["pairs"] = len(pairs)
    return result


def joined(suite, model, gqa=None):
    path = HERE / "results/predictions" / f"{suite}-{MODELS[model]}.jsonl"
    if not path.exists():
        return None
    manifest = {r["id"]: r for r in read_jsonl(HERE / "manifests" / f"{suite}.jsonl")}
    predictions = read_jsonl(path)
    if {p["id"] for p in predictions} != manifest.keys() or len(predictions) != len(manifest):
        raise ValueError(f"{suite}/{model}: predictions do not cover the manifest exactly")
    rows = [{**manifest[p["id"]], "generation": p["generation"]} for p in predictions]
    if suite == "gqa":
        if gqa is None:
            return None
        for row in rows:
            row["answer"] = gqa[row["question_id"]]["answer"]
    return rows if all("answer" in r for r in rows) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gqa-questions", type=Path, help="GQA 1.2 val_balanced_questions.json")
    args = parser.parse_args()
    gqa = json.loads(args.gqa_questions.read_text()) if args.gqa_questions else None
    screened = json.loads((HERE / "manifests/screened-ids.json").read_text())
    report = {}
    for suite in ("cvbench", "pope", "vqav2-tr", "gqa", "recognition", "natural-spatial", "turkishmmlu-sub"):
        for model in MODELS:
            rows = joined(suite, model, gqa)
            if rows is None:
                continue
            report[f"{suite}/{model}"] = score_suite(suite, rows)
            if suite in screened:
                keep = set(screened[suite])
                report[f"{suite}-screened/{model}"] = score_suite(suite, [r for r in rows if r["id"] in keep])
            if suite == "cvbench" and model == "qwen":
                retry = {r["id"]: r for r in read_jsonl(HERE / "results/predictions/cvbench-qwen3.5-9b-matched-cap-retry-192.jsonl")}

                def corrected(row):
                    extra = retry.get(row["id"])
                    if extra and extra["prefix_matches_original"]:
                        g = extra["generation"]
                        letter = final_choice(g["text"], len(row["choices"]), g["eos"])
                        if letter:
                            return letter
                    return choice(row["generation"]["text"], len(row["choices"]))

                report["cvbench-cap-corrected/qwen"] = cvbench(rows, corrected)
                keep = set(screened["cvbench"])
                report["cvbench-screened-cap-corrected/qwen"] = cvbench([r for r in rows if r["id"] in keep], corrected)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
