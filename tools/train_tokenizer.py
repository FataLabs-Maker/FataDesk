#!/usr/bin/env python3
"""Train a SentencePiece BPE + byte-fallback tokenizer from our own corpus."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path,
                        default=ROOT / "data/generated/train-mvp-100k.jsonl")
    parser.add_argument("--vocab-size", type=int, default=3000)
    parser.add_argument("--output-prefix", type=Path,
                        default=ROOT / "data/generated/fata-action-tokenizer")
    args = parser.parse_args()

    lines = set()
    with args.dataset.open(encoding="utf-8") as fh:
        for line in fh:
            ex = json.loads(line)
            lines.add(ex["command"])
            lines.add(ex["app"])
            lines.add(ex["window_title"])
            for element in ex["elements"]:
                lines.add(element["label"])
    corpus = ROOT / "data/generated/tokenizer-corpus.txt"
    corpus.write_text("\n".join(sorted(lines)) + "\n", encoding="utf-8")
    print(f"baris korpus unik: {len(lines)}")

    import sentencepiece as spm
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(args.output_prefix),
        vocab_size=args.vocab_size,
        model_type="bpe",
        byte_fallback=True,
        character_coverage=0.9995,
        pad_id=0, unk_id=1, bos_id=2, eos_id=3,
    )
    sp = spm.SentencePieceProcessor(model_file=str(args.output_prefix) + ".model")
    print(f"vocab terukur: {sp.get_piece_size()}")
    for sample in ["Klik Simpan", "انقر على حفظ", "点击保存", "Нажми Сохранить"]:
        print(sample, "->", sp.encode(sample, out_type=str))


if __name__ == "__main__":
    main()
