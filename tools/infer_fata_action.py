#!/usr/bin/env python3
"""Reference end-to-end inference for Fata-Action (ONNX, CPU).

This is the behaviour the Rust runtime must mirror when it runs the ONNX
model itself. The serialization is NOT reimplemented here: it imports
`encode_example` from tools/train_fata_action.py, so inference tokenizes
exactly like training ([CMD locale] command, [APP] app, then one
"[id] role label [OFF]/[SEL]" segment per element, truncated to MAX_LEN).

Input: one observation as JSON, from a file argument or stdin:
  {"command": "...", "command_locale": "id", "app": "Editor",
   "elements": [{"id": 1, "role": "button", "label": "Save",
                 "enabled": true, "selected": false}, ...]}
Extra fields (window_title, history, x, y, ...) are ignored, so a raw
dataset row also works as input (its "label" is ignored).

Output: JSON matching the Rust `ModelOutput` contract in
crates/fatadesk-core (action, target_id, text, key, risk, decision,
confidence). With --verbose, per-head probabilities are added.

Pointer modes:
  --pointer-mode segment (default): an element's score is the mean of the
      per-token pointer logits over its whole serialized segment. This is
      how iteration 3 is trained.
  --pointer-mode first: score is the pointer logit at the segment's first
      token only. This is how iterations 1-2 were trained; use it for
      those checkpoints.

Decoding rules (the runtime must do the same):
  - target_id is the pointer argmax, but only reported when the decision
    is execute/confirm and the action is not wait/done. The pointer head
    is trained only on examples that have a target, so its argmax on an
    ask/abstain/done example is meaningless and must not be acted on.
    It is always one of the observed element ids (or null); the model
    cannot invent an element.
  - text is decoded only for action=type_text, otherwise null. The span
    start/end logits are restricted to the command tokens (end >= start),
    then mapped back through the SentencePiece offset mapping to an exact
    substring of the command; surrounding whitespace is stripped because
    the first span token's offset span includes its leading space.
  - key is always null: no head predicts a key, and no training label
    carries one, so press_key cannot be filled in by this model yet.
  - confidence is the minimum softmax probability among the chosen
    action, decision, risk and pointer (pointer softmax over the element
    scores; omitted when there are no elements). It is an honest weakest-
    head score, NOT a calibrated probability; calibration is still an
    open gate (see docs/TRAINING.md).

Modes:
  infer (default)   one observation -> ModelOutput JSON
  --benchmark N     run the same observation N times, report latency
  --evaluate FILE   score a labeled JSONL file (e.g. validation) in
                    batches; reports action/decision/risk accuracy,
                    pointer accuracy for BOTH pointer modes, and span
                    accuracy. Never point this at the locked test set
                    except for the final release gate.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_fata_action import ACTIONS, DECISIONS, RISKS, encode_example  # noqa: E402

DEFAULT_MODEL = ROOT / "data/generated/fata-action-v2-fixed-single.onnx"
DEFAULT_TOKENIZER = ROOT / "data/generated/fata-action-tokenizer.model"


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


def normalize_observation(raw):
    """Validate the fields encode_example needs; ignore everything else."""
    elements = []
    for element in raw.get("elements", []):
        elements.append({
            "id": int(element["id"]),
            "role": str(element["role"]),
            "label": str(element["label"]),
            "enabled": bool(element.get("enabled", True)),
            "selected": bool(element.get("selected", False)),
        })
    return {
        "command": str(raw["command"]),
        "command_locale": str(raw["command_locale"]),
        "app": str(raw["app"]),
        "elements": elements,
        # encode_example reads label["text"] to locate the training span;
        # at inference there is no label, so pass an empty one.
        "label": {},
    }


class Featurized:
    """One encoded observation plus the boundaries decoding needs."""

    __slots__ = ("ids", "element_ids", "segments", "cmd_start", "cmd_end",
                 "cmd_offsets", "command")

    def __init__(self, sp, observation):
        ids, element_starts, _span = encode_example(sp, observation)
        self.ids = ids
        self.command = observation["command"]
        # Command token range, recomputed only to bound span decoding;
        # the token sequence itself comes from encode_example above.
        header = f"[CMD {observation['command_locale']}] "
        self.cmd_start = len(sp.encode(header))
        encoded = sp.encode_as_offset_mapping(self.command)
        self.cmd_offsets = encoded["offsets"]
        self.cmd_end = min(self.cmd_start + len(encoded["ids"]), len(ids))
        # Segment boundaries from element_starts, in element order.
        # Elements truncated away by MAX_LEN are dropped, as in training.
        ordered = [(eid, pos) for eid, pos in element_starts.items()
                   if pos < len(ids)]
        self.element_ids = [eid for eid, _ in ordered]
        self.segments = []
        for i, (_eid, pos) in enumerate(ordered):
            end = ordered[i + 1][1] if i + 1 < len(ordered) else len(ids)
            self.segments.append((pos, max(pos + 1, end)))


def pointer_scores(feat, pointer_logits, mode):
    """Per-element pointer scores under the requested pooling mode."""
    if mode == "first":
        return np.array([pointer_logits[start]
                         for start, _ in feat.segments], dtype=np.float64)
    return np.array([pointer_logits[start:end].mean()
                     for start, end in feat.segments], dtype=np.float64)


def decode_span(feat, span_start_logits, span_end_logits):
    """Constrained span decode inside the command tokens.

    Returns (start_token, end_token, text, start_prob, end_prob) with
    token positions in the full sequence, or None if the command has no
    tokens left after truncation.
    """
    if feat.cmd_end <= feat.cmd_start:
        return None
    start_logits = span_start_logits[feat.cmd_start:feat.cmd_end]
    start = feat.cmd_start + int(np.argmax(start_logits))
    end_logits = span_end_logits[start:feat.cmd_end]
    end = start + int(np.argmax(end_logits))
    char_begin = feat.cmd_offsets[start - feat.cmd_start][0]
    char_end = feat.cmd_offsets[end - feat.cmd_start][1]
    text = feat.command[char_begin:char_end].strip()
    start_prob = float(softmax(start_logits)[start - feat.cmd_start])
    end_prob = float(softmax(span_end_logits[feat.cmd_start:feat.cmd_end])
                     [end - feat.cmd_start])
    return start, end, text, start_prob, end_prob


def decode(feat, outputs, pointer_mode, verbose=False):
    """Turn one row of ONNX outputs into a ModelOutput dict."""
    action_logits, decision_logits, risk_logits = outputs[0], outputs[1], outputs[2]
    pointer_logits, span_start_logits, span_end_logits = outputs[3], outputs[4], outputs[5]

    action_probs = softmax(action_logits)
    decision_probs = softmax(decision_logits)
    risk_probs = softmax(risk_logits)
    action = ACTIONS[int(np.argmax(action_probs))]
    decision = DECISIONS[int(np.argmax(decision_probs))]
    risk = RISKS[int(np.argmax(risk_probs))]

    scores = pointer_scores(feat, pointer_logits, pointer_mode)
    pointer_probs = softmax(scores) if len(scores) else np.array([])
    best = int(np.argmax(scores)) if len(scores) else None
    target_id = None
    if (best is not None and decision in ("execute", "confirm")
            and action not in ("wait", "done")):
        target_id = feat.element_ids[best]

    span = decode_span(feat, span_start_logits, span_end_logits)
    text = span[2] if (action == "type_text" and span) else None

    weakest = [action_probs.max(), decision_probs.max(), risk_probs.max()]
    if len(pointer_probs):
        weakest.append(pointer_probs.max())
    result = {
        "action": action,
        "target_id": target_id,
        "text": text,
        "key": None,
        "risk": risk,
        "decision": decision,
        "confidence": round(float(min(weakest)), 6),
    }
    if verbose:
        result["verbose"] = {
            "pointer_mode": pointer_mode,
            "sequence_length": len(feat.ids),
            "action_probabilities": {
                name: round(float(p), 6)
                for name, p in zip(ACTIONS, action_probs)},
            "decision_probabilities": {
                name: round(float(p), 6)
                for name, p in zip(DECISIONS, decision_probs)},
            "risk_probabilities": {
                name: round(float(p), 6)
                for name, p in zip(RISKS, risk_probs)},
            "pointer": [
                {"id": eid, "score": round(float(s), 6),
                 "probability": round(float(p), 6)}
                for eid, s, p in zip(feat.element_ids, scores, pointer_probs)
            ],
            "span": None if span is None else {
                "start_token": span[0], "end_token": span[1],
                "text": span[2],
                "start_probability": round(span[3], 6),
                "end_probability": round(span[4], 6),
            },
        }
    return result


class Runner:
    def __init__(self, model_path, tokenizer_path, threads):
        import onnxruntime as ort
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
        options = ort.SessionOptions()
        if threads > 0:
            options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        # The dynamo export declares batch=1 in output shapes while
        # actually supporting any batch; silence the shape warnings.
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options,
            providers=["CPUExecutionProvider"])
        self.threads = threads

    def run_batch(self, feats):
        """Run ONNX on a list of Featurized; returns per-row output tuples."""
        width = max(len(f.ids) for f in feats)
        input_ids = np.zeros((len(feats), width), dtype=np.int64)
        mask = np.zeros((len(feats), width), dtype=np.int64)
        for i, feat in enumerate(feats):
            input_ids[i, :len(feat.ids)] = feat.ids
            mask[i, :len(feat.ids)] = 1
        outputs = self.session.run(
            None, {"input_ids": input_ids, "attention_mask": mask})
        return [tuple(out[i] for out in outputs) for i in range(len(feats))]

    def predict(self, observation, pointer_mode, verbose=False):
        feat = Featurized(self.sp, observation)
        outputs = self.run_batch([feat])[0]
        return decode(feat, outputs, pointer_mode, verbose)


def evaluate(runner, path, batch_size):
    """Score a labeled JSONL file; both pointer modes in one pass.

    Span accuracy is reported two ways: constrained (the inference decode
    above: command tokens only, end >= start) and unconstrained (the
    training-time metric: independent argmax over the whole sequence).
    Examples whose label has no text span are counted separately and are
    not part of either span denominator; likewise pointer accuracy only
    counts examples whose label has a target_id.
    """
    examples = [json.loads(line) for line in open(path, encoding="utf-8")]
    feats = [Featurized(runner.sp, normalize_observation(ex))
             for ex in examples]
    # Gold spans come from encode_example itself (label text -> tokens).
    gold_spans = []
    for ex in examples:
        _ids, _starts, span = encode_example(runner.sp, ex)
        gold_spans.append(span)

    counts = {key: [0, 0] for key in (
        "action", "decision", "risk", "pointer_first", "pointer_segment",
        "span_constrained", "span_unconstrained")}
    no_target = no_span = span_unmapped = 0
    # Length-sorted batches only reduce padding; the attention mask makes
    # results independent of batch composition (up to float noise).
    order = sorted(range(len(examples)), key=lambda i: len(feats[i].ids))
    started = time.time()
    for offset in range(0, len(order), batch_size):
        batch_idx = order[offset:offset + batch_size]
        batch_feats = [feats[i] for i in batch_idx]
        for i, feat, outputs in zip(batch_idx, batch_feats,
                                    runner.run_batch(batch_feats)):
            label = examples[i]["label"]
            pred_action = ACTIONS[int(np.argmax(outputs[0]))]
            pred_decision = DECISIONS[int(np.argmax(outputs[1]))]
            pred_risk = RISKS[int(np.argmax(outputs[2]))]
            for key, pred, gold in (
                    ("action", pred_action, label["action"]),
                    ("decision", pred_decision, label["decision"]),
                    ("risk", pred_risk, label["risk"])):
                counts[key][0] += int(pred == gold)
                counts[key][1] += 1
            if label.get("target_id") is None:
                no_target += 1
            else:
                for mode, key in (("first", "pointer_first"),
                                  ("segment", "pointer_segment")):
                    scores = pointer_scores(feat, outputs[3], mode)
                    chosen = feat.element_ids[int(np.argmax(scores))]
                    counts[key][0] += int(chosen == label["target_id"])
                    counts[key][1] += 1
            if not label.get("text"):
                no_span += 1
            elif gold_spans[i] is None:
                span_unmapped += 1
            else:
                gold_start, gold_end = gold_spans[i]
                span = decode_span(feat, outputs[4], outputs[5])
                counts["span_constrained"][0] += int(
                    span is not None and span[0] == gold_start
                    and span[1] == gold_end)
                counts["span_constrained"][1] += 1
                counts["span_unconstrained"][0] += int(
                    int(np.argmax(outputs[4])) == gold_start
                    and int(np.argmax(outputs[5])) == gold_end)
                counts["span_unconstrained"][1] += 1
    elapsed = time.time() - started
    report = {
        "file": str(path),
        "examples": len(examples),
        "batch_size": batch_size,
        "threads": runner.threads,
        "elapsed_seconds": round(elapsed, 2),
        "ms_per_example": round(elapsed / len(examples) * 1000, 2),
        "examples_without_target": no_target,
        "examples_without_text_span": no_span,
        "text_spans_unmapped": span_unmapped,
        "accuracy": {
            key: {"correct": correct, "total": total,
                  "value": round(correct / total, 6) if total else None}
            for key, (correct, total) in counts.items()
        },
    }
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Fata-Action reference inference (ONNX, CPU)")
    parser.add_argument("input", nargs="?", type=Path,
                        help="observation JSON file (default: stdin)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--pointer-mode", choices=("first", "segment"),
                        default="segment",
                        help="segment = iteration 3 training; "
                             "first = iterations 1-2 training")
    parser.add_argument("--threads", type=int, default=4,
                        help="ONNX intra-op threads (0 = runtime default)")
    parser.add_argument("--verbose", action="store_true",
                        help="include per-head probabilities")
    parser.add_argument("--benchmark", type=int, default=0, metavar="N",
                        help="run the observation N times and report latency")
    parser.add_argument("--evaluate", type=Path, default=None,
                        help="score a labeled JSONL file instead of inferring")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="batch size for --evaluate")
    args = parser.parse_args()

    runner = Runner(args.model, args.tokenizer, args.threads)

    if args.evaluate:
        print(json.dumps(evaluate(runner, args.evaluate, args.batch_size),
                         indent=2))
        return

    raw = (args.input.read_text(encoding="utf-8") if args.input
           else sys.stdin.read())
    observation = normalize_observation(json.loads(raw))

    if args.benchmark:
        feat = Featurized(runner.sp, observation)
        for _ in range(3):  # warmup, not timed
            runner.run_batch([feat])
        latencies = []
        for _ in range(args.benchmark):
            started = time.perf_counter()
            outputs = runner.run_batch([feat])[0]
            decode(feat, outputs, args.pointer_mode)
            latencies.append((time.perf_counter() - started) * 1000)
        print(json.dumps({
            "runs": args.benchmark,
            "threads": args.threads,
            "pointer_mode": args.pointer_mode,
            "sequence_length": len(feat.ids),
            "elements": len(feat.element_ids),
            "mean_ms": round(statistics.mean(latencies), 3),
            "median_ms": round(statistics.median(latencies), 3),
            "p95_ms": round(sorted(latencies)[
                min(len(latencies) - 1, int(0.95 * len(latencies)))], 3),
            "min_ms": round(min(latencies), 3),
            "max_ms": round(max(latencies), 3),
            "note": "single observation, batch 1, includes decode; "
                    "excludes model/tokenizer load and serialization",
        }, indent=2))
        return

    print(json.dumps(runner.predict(observation, args.pointer_mode,
                                    args.verbose), indent=2,
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
