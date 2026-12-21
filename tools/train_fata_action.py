#!/usr/bin/env python3
"""Fata-Action training: small transformer encoder, 5 heads.

Heads: action, decision, risk, element pointer (pointer to the start
token of the [EL id] segment), and text span (start/end span inside the
command). The serialization here is the training=inference contract: the
Rust runtime must produce the exact same token sequence.

GPU: queues behind the Morgana job; this script does not start anything
automatically.
"""
import argparse
import gzip
import json
import math
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTIONS = ["click", "double_click", "right_click", "type_text", "press_key",
           "scroll", "select", "open_app", "focus_window", "wait", "done"]
DECISIONS = ["execute", "ask", "confirm", "abstain", "done"]
RISKS = ["safe", "confirm", "forbidden"]
MAX_LEN = 512


def encode_example(sp, ex):
    """Return ids, element_start_positions {element_id: pos}, span (s,e)|None.

    Span is the token position in the full sequence for label['text'],
    which is a slice of the command.
    """
    ids = []
    # Command segment: [CMD locale] + command. Command character offsets
    # are tracked so the text span can be mapped to tokens.
    header = f"[CMD {ex['command_locale']}] "
    ids += sp.encode(header)
    cmd_start = len(ids)
    encoded = sp.encode_as_offset_mapping(ex["command"])
    ids += encoded["ids"]
    span = None
    text = ex["label"].get("text")
    if text:
        char_at = ex["command"].find(text)
        if char_at >= 0:
            start = end = None
            for i, (begin, finish) in enumerate(encoded["offsets"]):
                if begin <= char_at < finish and start is None:
                    start = cmd_start + i
                if begin < char_at + len(text) <= finish:
                    end = cmd_start + i
            if start is not None and end is not None:
                span = (start, end)
    ids += sp.encode(f"\n[APP] {ex['app']}")
    element_starts = {}
    for element in ex["elements"]:
        element_starts[element["id"]] = len(ids)
        flags = ""
        if not element["enabled"]:
            flags += " [OFF]"
        if element["selected"]:
            flags += " [SEL]"
        ids += sp.encode(
            f"\n[{element['id']}] {element['role']} {element['label']}{flags}")
    return ids[:MAX_LEN], element_starts, span


def build_model(vocab_size, layers=8, hidden=384, heads=6):
    import torch
    from torch import nn

    class FataAction(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, hidden, padding_idx=0)
            self.position = nn.Embedding(MAX_LEN, hidden)
            layer = nn.TransformerEncoderLayer(
                d_model=hidden, nhead=heads, dim_feedforward=hidden * 4,
                dropout=0.1, batch_first=True, activation="gelu")
            self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
            self.action_head = nn.Linear(hidden, len(ACTIONS))
            self.decision_head = nn.Linear(hidden, len(DECISIONS))
            self.risk_head = nn.Linear(hidden, len(RISKS))
            self.pointer_head = nn.Linear(hidden, 1)
            self.span_start_head = nn.Linear(hidden, 1)
            self.span_end_head = nn.Linear(hidden, 1)

        def forward(self, input_ids, attention_mask):
            positions = torch.arange(input_ids.size(1), device=input_ids.device)
            hidden_states = self.embedding(input_ids) + self.position(positions)[None]
            hidden_states = self.encoder(
                hidden_states, src_key_padding_mask=~attention_mask.bool())
            pooled = ((hidden_states * attention_mask[:, :, None]).sum(1)
                      / attention_mask.sum(1, keepdim=True).clamp(min=1))
            return {
                "action": self.action_head(pooled),
                "decision": self.decision_head(pooled),
                "risk": self.risk_head(pooled),
                "pointer": self.pointer_head(hidden_states).squeeze(-1),
                "span_start": self.span_start_head(hidden_states).squeeze(-1),
                "span_end": self.span_end_head(hidden_states).squeeze(-1),
            }

    return FataAction()


def load_examples(path, limit=None):
    examples = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            examples.append(json.loads(line))
            if limit and len(examples) >= limit:
                break
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path,
                        default=ROOT / "data/generated/train-500k.jsonl")
    parser.add_argument("--validation", type=Path,
                        default=ROOT / "data/generated/validation-12k.jsonl")
    parser.add_argument("--tokenizer", type=Path,
                        default=ROOT / "data/generated/fata-action-tokenizer.model")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--pointer-loss-weight", type=float, default=3.0)
    parser.add_argument("--decision-loss-weight", type=float, default=1.0)
    parser.add_argument("--risk-loss-weight", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--limit", type=int, default=None,
                        help="limit training examples (smoke test)")
    parser.add_argument("--val-limit", type=int, default=2000)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/generated/fata-action.pt")
    parser.add_argument("--export-onnx", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    import sentencepiece as spm
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    examples = load_examples(args.dataset, args.limit)
    val_examples = (load_examples(args.validation, args.val_limit)
                    if args.validation and args.validation.exists() else [])
    print(f"training={len(examples)} validasi={len(val_examples)} "
          f"vocab={sp.get_piece_size()}", flush=True)

    def featurize(ex):
        ids, starts, span = encode_example(sp, ex)
        label = ex["label"]
        # Iteration 3: pointer scores pool each element segment (mean of
        # per-token pointer logits over the segment), not only its first
        # [id] token. The runtime knows segment boundaries from its own
        # serialization and pools the ONNX per-token pointer output the
        # same way. Pointer label = index into the element list.
        ordered = [(eid, pos) for eid, pos in starts.items() if pos < len(ids)]
        spans = []
        for i, (eid, pos) in enumerate(ordered):
            end = ordered[i + 1][1] if i + 1 < len(ordered) else len(ids)
            spans.append((pos, max(pos + 1, end)))
        element_ids = [eid for eid, _ in ordered]
        pointer = (element_ids.index(label["target_id"])
                   if label.get("target_id") in element_ids else -100)
        return {
            "input_ids": ids,
            "element_positions": [pos for _, pos in ordered],
            "element_spans": spans,
            "element_ids": element_ids,
            "action": ACTIONS.index(label["action"]),
            "decision": DECISIONS.index(label["decision"]),
            "risk": RISKS.index(label["risk"]),
            "pointer": pointer,
            "span_start": span[0] if span else -100,
            "span_end": span[1] if span else -100,
            "target_id": label.get("target_id"),
        }

    train_feats = [featurize(ex) for ex in examples]
    val_feats = [featurize(ex) for ex in val_examples]
    span_covered = sum(1 for f in train_feats if f["span_start"] >= 0)
    span_needed = sum(1 for ex in examples if ex["label"].get("text"))
    print(f"span teks terpetakan {span_covered}/{span_needed}", flush=True)

    class ActionDataset(Dataset):
        def __init__(self, feats):
            self.feats = feats

        def __len__(self):
            return len(self.feats)

        def __getitem__(self, index):
            return self.feats[index]

    def collate(batch):
        width = max(len(item["input_ids"]) for item in batch)
        input_ids = torch.zeros(len(batch), width, dtype=torch.long)
        mask = torch.zeros(len(batch), width, dtype=torch.long)
        # segment_ids[i, t] = element index owning token t, or -1.
        segment_ids = torch.full((len(batch), width), -1, dtype=torch.long)
        for i, item in enumerate(batch):
            n = len(item["input_ids"])
            input_ids[i, :n] = torch.tensor(item["input_ids"])
            mask[i, :n] = 1
            for elem_index, (start, end) in enumerate(item["element_spans"]):
                segment_ids[i, start:min(end, width)] = elem_index
        labels = {k: torch.tensor([b[k] for b in batch])
                  for k in ("action", "decision", "risk", "pointer",
                            "span_start", "span_end")}
        labels["segment_ids"] = segment_ids
        labels["max_elements"] = max(len(b["element_ids"]) for b in batch)
        return input_ids, mask, labels, batch

    def pooled_pointer(pointer_logits, segment_ids, max_elements):
        """Mean per-token pointer logit per element segment.

        Returns (batch, max_elements); elements absent in a row get -1e4.
        """
        batch_size = pointer_logits.size(0)
        valid = segment_ids >= 0
        index = segment_ids.clamp(min=0)
        sums = torch.zeros(batch_size, max_elements,
                           dtype=pointer_logits.dtype,
                           device=pointer_logits.device)
        sums.scatter_add_(1, index, pointer_logits * valid)
        counts = torch.zeros_like(sums)
        counts.scatter_add_(1, index, valid.to(pointer_logits.dtype))
        pooled = sums / counts.clamp(min=1)
        return torch.where(counts > 0, pooled,
                           torch.full_like(pooled, -1e4))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(sp.get_piece_size(), args.layers, args.hidden,
                        args.heads).to(device)
    if device == "cuda" and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
        print(f"DataParallel {torch.cuda.device_count()} GPU", flush=True)
    params = sum(p.numel() for p in model.parameters())
    print(f"parameter terukur={params:,} device={device}", flush=True)
    if args.dry_run:
        print(json.dumps({k: train_feats[0][k] for k in
                          ("action", "decision", "risk", "pointer",
                           "span_start", "span_end", "target_id")}))
        return

    loader = DataLoader(ActionDataset(train_feats), batch_size=args.batch_size,
                        shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=0.01)
    total_steps = max(1, len(loader) * args.epochs)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=total_steps)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    def evaluate(feats):
        if not feats:
            return {}
        model.eval()
        counts = {k: [0, 0] for k in
                  ("action", "decision", "risk", "pointer", "span")}
        val_loader = DataLoader(ActionDataset(feats),
                                batch_size=args.batch_size, collate_fn=collate)
        with torch.no_grad():
            for input_ids, mask, labels, batch in val_loader:
                out = model(input_ids.to(device), mask.to(device))
                pooled = pooled_pointer(
                    out["pointer"], labels["segment_ids"].to(device),
                    labels["max_elements"]).cpu()
                for key in ("action", "decision", "risk"):
                    pred = out[key].argmax(-1).cpu()
                    counts[key][0] += int((pred == labels[key]).sum())
                    counts[key][1] += len(batch)
                for i, item in enumerate(batch):
                    if item["target_id"] is not None and item["element_ids"]:
                        best = int(pooled[i, :len(item["element_ids"])].argmax())
                        chosen = item["element_ids"][best]
                        counts["pointer"][0] += int(chosen == item["target_id"])
                        counts["pointer"][1] += 1
                    if item["span_start"] >= 0:
                        s = int(out["span_start"][i].argmax().cpu())
                        e = int(out["span_end"][i].argmax().cpu())
                        counts["span"][0] += int(
                            s == item["span_start"] and e == item["span_end"])
                        counts["span"][1] += 1
        return {k: (round(c / n, 4) if n else None)
                for k, (c, n) in counts.items()}

    started = time.time()
    metrics = {}
    for epoch in range(args.epochs):
        model.train()
        total_loss = total = 0
        for input_ids, mask, labels, _ in loader:
            input_ids, mask = input_ids.to(device), mask.to(device)
            max_elements = labels.pop("max_elements")
            labels = {k: v.to(device) for k, v in labels.items()}
            with torch.autocast(device_type=device, dtype=torch.float16,
                                enabled=(device == "cuda")):
                out = model(input_ids, mask)
                pooled = pooled_pointer(out["pointer"],
                                        labels["segment_ids"], max_elements)
                loss = (args.pointer_loss_weight
                        * loss_fn(pooled, labels["pointer"])
                        + args.decision_loss_weight
                        * loss_fn(out["decision"], labels["decision"])
                        + args.risk_loss_weight
                        * loss_fn(out["risk"], labels["risk"])
                        + sum(loss_fn(out[k], labels[k])
                              for k in ("action", "span_start", "span_end")))
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss) * len(input_ids)
            total += len(input_ids)
        metrics = evaluate(val_feats)
        print(f"epoch {epoch + 1}: loss={total_loss / max(total, 1):.4f} "
              f"validasi={metrics} detik={time.time() - started:.0f}",
              flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": (model.module if hasattr(model, "module") else model).state_dict(), "params": params,
                    "config": {"layers": args.layers, "hidden": args.hidden,
                               "heads": args.heads, "vocab": sp.get_piece_size()},
                    "validation": metrics, "epoch": epoch + 1}, args.output)
        print(f"checkpoint epoch {epoch + 1}: {args.output}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": (model.module if hasattr(model, "module") else model).state_dict(), "params": params,
                "config": {"layers": args.layers, "hidden": args.hidden,
                           "heads": args.heads, "vocab": sp.get_piece_size()},
                "validation": metrics}, args.output)
    print(f"tersimpan: {args.output} ({args.output.stat().st_size:,} byte)")

    if args.export_onnx:
        model = (model.module if hasattr(model, "module") else model)
        model.eval().cpu()
        dummy_ids = torch.zeros(1, 16, dtype=torch.long)
        dummy_mask = torch.ones(1, 16, dtype=torch.long)
        torch.onnx.export(
            model, (dummy_ids, dummy_mask), str(args.export_onnx),
            input_names=["input_ids", "attention_mask"],
            output_names=["action", "decision", "risk", "pointer",
                          "span_start", "span_end"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                          "attention_mask": {0: "batch", 1: "seq"}},
            # dynamo=True is required: the traced export (dynamo=False)
            # bakes the dummy sequence length into attention reshapes
            # and fails at any other length (measured 2026-12-19:
            # seq 64/130/200 fail, dynamo export matches PyTorch).
            opset_version=17, dynamo=True)
        print(f"ONNX: {args.export_onnx} "
              f"({args.export_onnx.stat().st_size:,} byte)")


if __name__ == "__main__":
    main()
