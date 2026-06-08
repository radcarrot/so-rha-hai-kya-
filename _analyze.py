import json, glob, os, statistics as st

for f in sorted(glob.glob('outputs/*.jsonl')):
    rows = [json.loads(l) for l in open(f) if l.strip()]
    n = len(rows)
    det = [r for r in rows if r['detected']]
    occ = [r for r in rows if r['occluded']]
    horiz = [r for r in det if r['horizontal']]
    motions = [r['motion'] for r in rows if r['motion'] is not None]
    states = {}
    for r in rows:
        states[r['state']] = states.get(r['state'], 0) + 1
    print('==', os.path.basename(f), '==')
    pct = 100 * len(det) // max(n, 1)
    print(f'  frames={n} detected={len(det)} ({pct}%) occluded={len(occ)} horizontal={len(horiz)}')
    print('  states:', states)
    if motions:
        print(f'  motion: min={min(motions):.4f} med={st.median(motions):.4f} max={max(motions):.4f} n={len(motions)}')
    if det:
        ar = [r['aspect_ratio'] for r in det]
        sa = [r['spinal_angle'] for r in det]
        print(f'  aspect_ratio med={st.median(ar):.2f}  spinal_angle med={st.median(sa):.1f}')
        d = det[len(det) // 2]
        print('  mid detected frame:', {k: d[k] for k in
              ('t', 'aspect_ratio', 'spinal_angle', 'horizontal', 'motion', 'still', 'occluded', 'reason')})
    else:
        mid = rows[len(rows) // 2]
        print('  NO detections. sample:', {k: mid[k] for k in ('t', 'detected', 'reason')})
    # reason histogram
    reasons = {}
    for r in rows:
        reasons[r['reason']] = reasons.get(r['reason'], 0) + 1
    print('  reasons:', reasons)
