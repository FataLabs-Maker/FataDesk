#!/usr/bin/env python3
"""CPU ONNX evaluation for Fata-Action: per-head, per-locale, calibration,
decision confusion. Segment-mean pointer pooling (iterations 3+)."""
import argparse, collections, json, sys, time
sys.path.insert(0, 'tools')
import numpy as np
import onnxruntime as ort
import sentencepiece as spm
from train_fata_action import encode_example, ACTIONS, DECISIONS, RISKS

def softmax(x):
    x = x - x.max(-1, keepdims=True); e = np.exp(x); return e / e.sum(-1, keepdims=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--offset', type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    sp = spm.SentencePieceProcessor(model_file='data/generated/fata-action-tokenizer.model')
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.model, so, providers=['CPUExecutionProvider'])
    # Streaming: read/encode in chunks to keep peak memory low (the
    # all-rows version OOM-killed at 25k rows next to another process).
    def chunks():
        buf = []; seen = 0
        with open(a.dataset) as fh:
            for line in fh:
                seen += 1
                if seen <= a.offset: continue
                buf.append(json.loads(line))
                if a.limit and seen - a.offset >= a.limit:
                    yield buf; return
                if len(buf) >= 1000:
                    yield buf; buf = []
        if buf: yield buf
    total_rows = 0
    heads = ('action', 'decision', 'risk', 'pointer', 'span')
    counts = {k: [0, 0] for k in heads}
    per_locale = collections.defaultdict(lambda: {k: [0, 0] for k in heads})
    per_role = collections.defaultdict(lambda: [0, 0])
    confusion = {k: collections.Counter() for k in ('action', 'decision', 'risk')}
    dec_by_kind = collections.defaultdict(lambda: [0, 0])  # true decision -> decision acc
    dec_by_nelem = collections.defaultdict(lambda: [0, 0])
    bins = [(0, .5), (.5, .7), (.7, .9), (.9, .95), (.95, .99), (.99, 1.0001)]
    binstat = [[0, 0, 0.0] for _ in bins]  # correct, total, conf sum
    fails = []; wrong_high = []; dec_fails = []
    exact = [0, 0]
    B = a.batch_size
    for chunk in chunks():
        feats = []
        for ex in chunk:
            ids, starts, span = encode_example(sp, ex)
            ordered = [(eid, pos) for eid, pos in sorted(starts.items(), key=lambda kv: kv[1]) if pos < len(ids)]
            feats.append((ids, ordered, span))
        order = sorted(range(len(chunk)), key=lambda i: len(feats[i][0]))
        chunk = [chunk[i] for i in order]; feats = [feats[i] for i in order]
        total_rows += len(chunk)
        for s in range(0, len(chunk), B):
            batch = chunk[s:s+B]; bf = feats[s:s+B]
            width = max(len(f[0]) for f in bf)
            ii = np.zeros((len(batch), width), dtype=np.int64)
            mask = np.zeros((len(batch), width), dtype=np.int64)
            for i, f in enumerate(bf):
                ii[i, :len(f[0])] = f[0]; mask[i, :len(f[0])] = 1
            o = sess.run(None, {'input_ids': ii, 'attention_mask': mask})
            out = dict(zip(('action', 'decision', 'risk', 'pointer', 'span_start', 'span_end'), o))
            probs = {k: softmax(out[k].astype(np.float64)) for k in ('action', 'decision', 'risk')}
            for i, ex in enumerate(batch):
                ids, ordered, span = bf[i]; lab = ex['label']; pred = {}; conf = []; ok = True
                loc = ex['command_locale']
                for k, labels in (('action', ACTIONS), ('decision', DECISIONS), ('risk', RISKS)):
                    j = int(out[k][i].argmax()); pred[k] = labels[j]
                    conf.append(float(probs[k][i, j]))
                    good = pred[k] == lab[k]
                    counts[k][1] += 1; counts[k][0] += good
                    per_locale[loc][k][1] += 1; per_locale[loc][k][0] += good
                    confusion[k][f"{lab[k]}->{pred[k]}"] += 1
                    ok &= good
                dec_by_kind[lab['decision']][1] += 1
                dec_by_kind[lab['decision']][0] += pred['decision'] == lab['decision']
                nb = '10-15' if len(ex['elements']) <= 15 else '16-22' if len(ex['elements']) <= 22 else '23-32'
                dec_by_nelem[nb][1] += 1; dec_by_nelem[nb][0] += pred['decision'] == lab['decision']
                scores = []
                for idx, (eid, pos) in enumerate(ordered):
                    end = ordered[idx+1][1] if idx+1 < len(ordered) else len(ids)
                    scores.append(float(out['pointer'][i, pos:end].mean()))
                if scores:
                    pp = softmax(np.array(scores)); chosen = ordered[int(pp.argmax())][0]
                    conf.append(float(pp.max()))
                else:
                    chosen = None
                if lab.get('target_id') is not None:
                    good = chosen == lab['target_id']
                    counts['pointer'][1] += 1; counts['pointer'][0] += good
                    per_locale[loc]['pointer'][1] += 1; per_locale[loc]['pointer'][0] += good
                    role = next((e['role'] for e in ex['elements'] if e['id'] == lab['target_id']), '?')
                    per_role[role][1] += 1; per_role[role][0] += good
                    ok &= good
                if span:
                    good = (int(out['span_start'][i].argmax()) == span[0]
                            and int(out['span_end'][i].argmax()) == span[1])
                    counts['span'][1] += 1; counts['span'][0] += good
                    per_locale[loc]['span'][1] += 1; per_locale[loc]['span'][0] += good
                    ok &= good
                exact[1] += 1; exact[0] += ok
                c = min(conf)
                for bi, (lo, hi) in enumerate(bins):
                    if lo <= c < hi:
                        binstat[bi][1] += 1; binstat[bi][0] += ok; binstat[bi][2] += c; break
                rec = {'locale': loc, 'ui_locale': ex['ui_locale'], 'command': ex['command'],
                       'label': lab, 'pred': pred, 'chosen': chosen, 'conf': round(c, 4),
                       'n_elements': len(ex['elements']),
                       'target_label': next((e['label'] for e in ex['elements'] if e['id'] == lab.get('target_id')), None)}
                if not ok and len(fails) < 10: fails.append(rec)
                if pred['decision'] != lab['decision'] and len(dec_fails) < 30: dec_fails.append(rec)
                if not ok and c >= 0.99: wrong_high.append(rec)
            print(total_rows - len(chunk) + s + len(batch), flush=True)
    ece = sum(abs(b[0]/b[1] - b[2]/b[1]) * b[1] for b in binstat if b[1]) / max(1, sum(b[1] for b in binstat))
    res = {
        'model': a.model, 'dataset': a.dataset, 'n': total_rows,
        'elapsed_s': round(time.time() - t0, 1),
        'counts': counts,
        'acc': {k: (v[0]/v[1] if v[1] else None) for k, v in counts.items()},
        'exact_all_heads': exact + [exact[0]/exact[1]],
        'per_locale': {loc: {k: v + [(v[0]/v[1] if v[1] else None)] for k, v in d.items()}
                       for loc, d in sorted(per_locale.items())},
        'per_role_pointer': dict(per_role),
        'confusion': {k: dict(v.most_common()) for k, v in confusion.items()},
        'decision_acc_by_true': {k: v + [v[0]/v[1]] for k, v in sorted(dec_by_kind.items())},
        'decision_acc_by_n_elements': {k: v + [v[0]/v[1]] for k, v in sorted(dec_by_nelem.items())},
        'calibration_bins': [{'range': bins[i], 'correct': binstat[i][0], 'total': binstat[i][1],
                              'acc': (binstat[i][0]/binstat[i][1] if binstat[i][1] else None),
                              'mean_conf': (binstat[i][2]/binstat[i][1] if binstat[i][1] else None)}
                             for i in range(len(bins))],
        'ece_weakest_head': ece,
        'wrong_conf_ge_099': len(wrong_high),
        'wrong_high_examples': wrong_high[:10],
        'decision_fail_examples': dec_fails,
        'fail_examples': fails,
    }
    json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ('n', 'elapsed_s', 'counts', 'acc', 'exact_all_heads',
          'confusion', 'decision_acc_by_true', 'decision_acc_by_n_elements',
          'calibration_bins', 'ece_weakest_head', 'wrong_conf_ge_099')}, ensure_ascii=False))

if __name__ == '__main__':
    main()
