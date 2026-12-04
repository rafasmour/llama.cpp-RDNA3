#!/usr/bin/env python3
"""ab-stats.py <runs.jsonl> <cmd> [args]   statistics for ab.sh (pure python, no GPU).

runs.jsonl: one JSON object per llama-bench run, in execution order:
  {"seq": n, "phase": "screen|confirm|combo", "model": "nem|gem|q38|q4", "label": "base" or "K=V[ K2=V2]", "rc": 0,
   "median": t/s, "mean": t/s, "stdev": t/s, "samples": [..]}
A knob run is compared to the mean of the nearest base run before it and the nearest base run after it (same phase and model),
i.e. the thermal / clock drift is cancelled by the bracket.
  delta_pct  = 100 * (knob - ref) / ref
  spread_pct = max(100 * |base_before - base_after| / ref, 2 * 100 * stdev_knob / sqrt(n) / ref)   (run-to-run noise estimate)
  WIN  : delta_pct > max(MIN_PCT, spread_pct)     LOSS: delta_pct < -max(MIN_PCT, spread_pct)     (MIN_PCT default 1.0)

cmds:
  table  [phase]                  per run delta table
  screen <min_pct> [top]          knobs (labels) whose screen delta is >= min_pct (positive only), best first, at most top, one per line
  winners                         confirm phase: per knob name the best value that wins on >= 1 model and loses on none; prints
                                  'K=V K2=V2' (one line, empty if none)
  combo                           combo phase table + verdict line
"""
import json, math, os, sys

MIN_PCT = float(os.environ.get('MIN_PCT', '1.0'))


def load(path):
    rows = []
    if os.path.exists(path):
        for l in open(path):
            l = l.strip()
            if l.startswith('{'):
                rows.append(json.loads(l))
    return rows


def ok(r):
    return r.get('rc') == 0 and r.get('median') is not None


def compare(rows, phase=None):
    """-> list of dicts for every knob run with a valid reference"""
    out = []
    groups = {}
    for r in rows:
        if phase and r['phase'] != phase:
            continue
        groups.setdefault((r['phase'], r['model']), []).append(r)
    for (ph, model), g in groups.items():
        g.sort(key=lambda r: r['seq'])
        for i, r in enumerate(g):
            if r['label'] == 'base':
                continue
            before = next((b for b in reversed(g[:i]) if b['label'] == 'base' and ok(b)), None)
            after = next((b for b in g[i + 1:] if b['label'] == 'base' and ok(b)), None)
            refs = [b['median'] for b in (before, after) if b]
            if not ok(r) or not refs:
                out.append(dict(phase=ph, model=model, label=r['label'], seq=r['seq'], valid=False, rc=r.get('rc')))
                continue
            ref = sum(refs) / len(refs)
            drift = abs(before['median'] - after['median']) / ref * 100 if before and after else 0.0
            n = max(len(r.get('samples') or []), 1)
            noise = 2 * 100 * (r.get('stdev') or 0.0) / math.sqrt(n) / ref
            spread = max(drift, noise)
            delta = (r['median'] - ref) / ref * 100
            thr = max(MIN_PCT, spread)
            out.append(dict(phase=ph, model=model, label=r['label'], seq=r['seq'], valid=True, ref=ref, tps=r['median'],
                            delta=delta, spread=spread, win=delta > thr, loss=delta < -thr))
    out.sort(key=lambda d: d['seq'])
    return out


def cmd_table(rows, phase=None):
    for d in compare(rows, phase):
        if not d['valid']:
            print('%-8s %-4s %-44s FAILED/NO REFERENCE (rc=%s)' % (d['phase'], d['model'], d['label'], d.get('rc')))
        else:
            print('%-8s %-4s %-44s %8.2f vs %8.2f t/s  %+6.2f%%  spread %.2f%%  %s' % (
                d['phase'], d['model'], d['label'], d['tps'], d['ref'], d['delta'], d['spread'],
                'WIN' if d['win'] else ('LOSS' if d['loss'] else '-')))


def cmd_screen(rows, min_pct, top):
    seen = []
    for d in sorted(compare(rows, 'screen'), key=lambda d: -d.get('delta', -1e9)):
        if d['valid'] and d['delta'] >= min_pct and d['label'] not in seen:
            seen.append(d['label'])
    print('\n'.join(seen[:top]))


def cmd_winners(rows):
    by = {}   # label -> {model: d}
    bad = set()   # a failed / hung run on any model disqualifies the knob
    for d in compare(rows, 'confirm'):
        if d['valid']:
            by.setdefault(d['label'], {})[d['model']] = d
        else:
            bad.add(d['label'])
    best = {}   # knob name -> (mean delta, label)
    for label, ms in by.items():
        if label in bad or not any(d['win'] for d in ms.values()) or any(d['loss'] for d in ms.values()):
            continue
        md = sum(d['delta'] for d in ms.values()) / len(ms)
        name = label.split('=')[0]
        if name not in best or md > best[name][0]:
            best[name] = (md, label)
    ranked = sorted(best.values(), reverse=True)
    for md, label in ranked:
        print('# winner %s mean delta %+.2f%% over %d model(s)' % (label, md, len(by[label])), file=sys.stderr)
    print(' '.join(l for _, l in ranked[:5]))


def cmd_combo(rows):
    cmd_table(rows, 'combo')
    ds = [d for d in compare(rows, 'combo') if d['valid']]
    if not ds:
        print('VERDICT: no combo run'); return
    wins = [d for d in ds if d['win']]; loss = [d for d in ds if d['loss']]
    mean = sum(d['delta'] for d in ds) / len(ds)
    print('VERDICT: combination mean %+.2f%% over %d model(s); %d win, %d loss -> %s' % (
        mean, len(ds), len(wins), len(loss), 'candidate (still needs the greedy hash and the user)' if wins and not loss else 'do not use'))


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) < 2:
        raise SystemExit(__doc__)
    rows = load(a[0]); c = a[1]
    if c == 'table': cmd_table(rows, a[2] if len(a) > 2 else None)
    elif c == 'screen': cmd_screen(rows, float(a[2]), int(a[3]) if len(a) > 3 else 99)
    elif c == 'winners': cmd_winners(rows)
    elif c == 'combo': cmd_combo(rows)
    else: raise SystemExit('unknown cmd ' + c)
