#!/usr/bin/env python3
"""Robustness probe for Fata-Action iteration 3 on validation v3.

The locked test is template data with the target label verbatim in the
command, so it cannot show whether the model understands or only does
exact string matching. This probe applies deterministic, label-preserving
transforms to validation rows (never the locked test) and re-scores the
pointer/action/decision heads:

- original: sanity baseline, must match the reported validation numbers
- lowercase / uppercase: case changes in the command only
- typo_label: one interior character deleted from the target label as it
  appears in the command (user typo); rows where the label is short or not
  verbatim are skipped and counted
- quoted_label: target label wrapped in quotes in the command
- shuffle_renumber: element order shuffled and ids permuted among the
  existing id set, target remapped (order/id shortcut check)
- extra_distractors: 10 extra elements with labels sampled from other
  rows appended (dilution check); may truncate at MAX_LEN like runtime

Usage: .venv/bin/python tools/eval_robustness.py [--limit N]
Writes a JSON summary to data/generated/robustness-v3.json.
"""
import argparse
import collections
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from train_fata_action import ACTIONS, DECISIONS, encode_example  # noqa: E402

DISTRACTOR_LABELS = [
    "Settings", "Profile", "Download", "Upload", "Print", "Share",
    "Archive", "Refresh", "Details", "Preview", "Export", "Import",
    "History", "Bookmarks", "Notifications", "Account", "Help", "About",
    "Preferences", "Workspace",
]


def target_label(row):
    tid = row["label"].get("target_id")
    if tid is None:
        return None
    for e in row["elements"]:
        if e["id"] == tid:
            return e["label"]
    return None


def t_original(row, rng):
    return row


def t_lowercase(row, rng):
    row = copy.deepcopy(row)
    row["command"] = row["command"].lower()
    if row["label"].get("text"):
        row["label"]["text"] = row["label"]["text"].lower()
    return row


def t_uppercase(row, rng):
    row = copy.deepcopy(row)
    row["command"] = row["command"].upper()
    if row["label"].get("text"):
        row["label"]["text"] = row["label"]["text"].upper()
    return row


def t_typo_label(row, rng):
    label = target_label(row)
    if not label or len(label) < 4 or label not in row["command"]:
        return None
    row = copy.deepcopy(row)
    i = len(label) // 2
    typo = label[:i] + label[i + 1:]
    row["command"] = row["command"].replace(label, typo, 1)
    return row


def t_lowercase_all(row, rng):
    """Runtime-normalization candidate: casefold command AND element labels."""
    row = copy.deepcopy(row)
    row["command"] = row["command"].lower()
    for e in row["elements"]:
        e["label"] = e["label"].lower()
    if row["label"].get("text"):
        row["label"]["text"] = row["label"]["text"].lower()
    return row


def t_quoted_label(row, rng):
    label = target_label(row)
    if not label or label not in row["command"]:
        return None
    row = copy.deepcopy(row)
    row["command"] = row["command"].replace(label, f'"{label}"', 1)
    return row


def t_shuffle_renumber(row, rng):
    row = copy.deepcopy(row)
    ids = [e["id"] for e in row["elements"]]
    new_ids = ids[:]
    rng.shuffle(new_ids)
    remap = dict(zip(ids, new_ids))
    for e in row["elements"]:
        e["id"] = remap[e["id"]]
    rng.shuffle(row["elements"])
    if row["label"].get("target_id") is not None:
        row["label"]["target_id"] = remap[row["label"]["target_id"]]
    return row


def t_extra_distractors(row, rng):
    row = copy.deepcopy(row)
    used = {e["id"] for e in row["elements"]}
    labels = {e["label"] for e in row["elements"]}
    pool = [x for x in DISTRACTOR_LABELS if x not in labels]
    rng.shuffle(pool)
    next_id = max(used) + 1 if used else 1
    for label in pool[:10]:
        row["elements"].append({
            "role": rng.choice(["button", "list_item", "text_field"]),
            "label": label, "enabled": True, "selected": False,
            "x": 0.5, "y": 0.5, "id": next_id,
        })
        next_id += 1
    rng.shuffle(row["elements"])
    return row


TRANSFORMS = {
    "original": t_original,
    "lowercase": t_lowercase,
    "uppercase": t_uppercase,
    "typo_label": t_typo_label,
    "quoted_label": t_quoted_label,
    "lowercase_all": t_lowercase_all,
    "shuffle_renumber": t_shuffle_renumber,
    "extra_distractors": t_extra_distractors,
}


def evaluate(sess, sp, rows):
    feats = []
    for ex in rows:
        ids, starts, _span = encode_example(sp, ex)
        ordered = [(eid, pos) for eid, pos in
                   sorted(starts.items(), key=lambda kv: kv[1])
                   if pos < len(ids)]
        feats.append((ids, ordered))
    counts = {k: [0, 0] for k in ("action", "decision", "pointer")}
    fails = []
    B = 32
    for s in range(0, len(rows), B):
        batch, bf = rows[s:s + B], feats[s:s + B]
        width = max(len(f[0]) for f in bf)
        ii = np.zeros((len(batch), width), dtype=np.int64)
        mask = np.zeros((len(batch), width), dtype=np.int64)
        for i, f in enumerate(bf):
            ii[i, :len(f[0])] = f[0]
            mask[i, :len(f[0])] = 1
        o = sess.run(None, {"input_ids": ii, "attention_mask": mask})
        out = dict(zip(("action", "decision", "risk", "pointer",
                        "span_start", "span_end"), o))
        for i, ex in enumerate(batch):
            lab = ex["label"]
            for k, labels in (("action", ACTIONS), ("decision", DECISIONS)):
                pred = labels[int(out[k][i].argmax())]
                counts[k][1] += 1
                counts[k][0] += pred == lab[k]
            ids, ordered = bf[i]
            if lab.get("target_id") is not None and ordered:
                scores = []
                for idx, (eid, pos) in enumerate(ordered):
                    end = ordered[idx + 1][1] if idx + 1 < len(ordered) else len(ids)
                    scores.append(float(out["pointer"][i, pos:end].mean()))
                chosen = ordered[int(np.argmax(scores))][0]
                counts["pointer"][1] += 1
                good = chosen == lab["target_id"]
                counts["pointer"][0] += good
                if not good and len(fails) < 5:
                    chosen_label = next(
                        (e["label"] for e in ex["elements"] if e["id"] == chosen), "?")
                    fails.append({
                        "locale": ex["command_locale"],
                        "command": ex["command"],
                        "want": target_label(ex), "got": chosen_label,
                    })
    return counts, fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--model", default="data/generated/fata-action-v3-single.onnx")
    ap.add_argument("--validation",
                    default="data/generated/validation-12k-v3.jsonl")
    ap.add_argument("--out", default="data/generated/robustness-v3.json")
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor(
        model_file=str(ROOT / "data/generated/fata-action-tokenizer.model"))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.log_severity_level = 3
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    sess = ort.InferenceSession(
        str(model_path), so, providers=["CPUExecutionProvider"])
    val_path = Path(args.validation)
    if not val_path.is_absolute():
        val_path = ROOT / val_path
    rows = [json.loads(l) for l in open(val_path)]
    if args.limit:
        rows = rows[:args.limit]

    summary = {}
    only = [x for x in args.only.split(',') if x]
    for name, fn in TRANSFORMS.items():
        if only and name not in only:
            continue
        rng = random.Random(20261219)
        transformed, skipped = [], 0
        for row in rows:
            t = fn(row, rng)
            if t is None:
                skipped += 1
            else:
                transformed.append(t)
        counts, fails = evaluate(sess, sp, transformed)
        acc = {k: (v[0] / v[1] if v[1] else None) for k, v in counts.items()}
        summary[name] = {"rows": len(transformed), "skipped": skipped,
                         "counts": counts, "acc": acc, "fail_examples": fails}
        print(name, "rows", len(transformed), "skipped", skipped,
              {k: round(v, 4) for k, v in acc.items()}, flush=True)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
