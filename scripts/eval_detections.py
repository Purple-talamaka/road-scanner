import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cvat_yolo import CANON, Export, iou

IOU_THRS = np.round(np.arange(0.5, 0.96, 0.05), 2)


def load_gt(paths, W, H):
    gt = {}
    for p in paths:
        for f, boxes in Export(p).frames.items():
            if f in gt and gt[f] != [(b.cls, b.xyxy(W, H)) for b in boxes]:
                raise ValueError(f'кадр {f} есть в нескольких выгрузках с разной разметкой')
            gt[f] = [(b.cls, b.xyxy(W, H)) for b in boxes]
    return gt


def load_preds(path):
    df = pd.read_csv(path)
    preds = {}
    for r in df.itertuples():
        stem = Path(r.frame_file).stem
        preds.setdefault(stem, []).append((r.cls, float(r.conf), (r.x1, r.y1, r.x2, r.y2)))
    return preds


def match_class(gt, preds, cls, frames, thr, conf_min=0.0):
    n_gt = sum(1 for f in frames for g in gt[f] if g[0] == cls)
    plist = [(conf, f, box) for f in frames for (c, conf, box) in preds.get(f, []) if c == cls and conf >= conf_min]
    plist.sort(key=lambda x: -x[0])
    used = {f: set() for f in frames}
    confs, flags = [], []
    for conf, f, box in plist:
        best, bj = thr, -1
        for j, (c, g) in enumerate((g for g in gt[f] if g[0] == cls)):
            if j in used[f]:
                continue
            v = iou(box, g)
            if v >= best:
                best, bj = v, j
        if bj >= 0:
            used[f].add(bj)
        confs.append(conf)
        flags.append(bj >= 0)
    return np.array(confs), np.array(flags, dtype=bool), n_gt


def average_precision(flags, n_gt):
    if n_gt == 0:
        return float('nan')
    if len(flags) == 0:
        return 0.0
    tp = np.cumsum(flags)
    fp = np.cumsum(~flags)
    rec = tp / n_gt
    prec = tp / (tp + fp)
    env = np.maximum.accumulate(prec[::-1])[::-1]
    q = np.zeros(101)
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side='left')
    ok = idx < len(rec)
    q[ok] = env[idx[ok]]
    return float(q.mean())


def evaluate(gt, preds, frames, conf_thr):
    rows = []
    for cls in CANON:
        _, fl50, n_gt = match_class(gt, preds, cls, frames, 0.5)
        ap50 = average_precision(fl50, n_gt)
        ap = np.nanmean([average_precision(match_class(gt, preds, cls, frames, t)[1], n_gt) for t in IOU_THRS]) \
            if n_gt else float('nan')
        _, fl, _ = match_class(gt, preds, cls, frames, 0.5, conf_min=conf_thr)
        tp, fp = int(fl.sum()), int((~fl).sum())
        fn = n_gt - tp
        rows.append(dict(cls=cls, n_gt=n_gt, n_pred=len(fl), TP=tp, FP=fp, FN=fn,
                         precision=tp / (tp + fp) if tp + fp else float('nan'),
                         recall=tp / n_gt if n_gt else float('nan'), AP50=ap50, AP50_95=ap))
    df = pd.DataFrame(rows)
    has = df[df.n_gt > 0]
    tp, fp, fn = df.TP.sum(), df.FP.sum(), df.FN.sum()
    total = dict(cls='ALL', n_gt=int(df.n_gt.sum()), n_pred=int(df.n_pred.sum()), TP=int(tp), FP=int(fp), FN=int(fn),
                 precision=tp / (tp + fp) if tp + fp else float('nan'),
                 recall=tp / (tp + fn) if tp + fn else float('nan'),
                 AP50=has.AP50.mean() if len(has) else float('nan'),
                 AP50_95=has.AP50_95.mean() if len(has) else float('nan'))
    return pd.concat([df, pd.DataFrame([total])], ignore_index=True)


def video_of(stem):
    m = re.match(r'^(.*)_t\d+s_f\d+$', stem)
    return m.group(1) if m else stem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', nargs='+', required=True, help='выгрузки CVAT YOLO 1.1 с разметкой (zip или папки)')
    ap.add_argument('--pred', required=True, help='detections.csv из run_model_on_frames.py')
    ap.add_argument('--out', default=None, help='папка для csv с метриками')
    ap.add_argument('--conf', type=float, default=0.25, help='порог уверенности для precision и recall')
    ap.add_argument('--width', type=int, default=1920)
    ap.add_argument('--height', type=int, default=1080)
    ap.add_argument('--frame-tags', default=None, help='csv: frame (имя кадра), tags (через запятую)')
    ap.add_argument('--videos-table', default=None, help='docs/videos.csv: теги роликов как теги кадров')
    args = ap.parse_args()

    gt = load_gt(args.gt, args.width, args.height)
    preds = load_preds(args.pred)
    frames = sorted(gt)
    print(f'кадров с эталонной разметкой: {len(frames)}, рамок в эталоне: {sum(len(v) for v in gt.values())}')
    pd.set_option('display.width', 200, 'display.float_format', lambda v: f'{v:.3f}')

    groups = {'all': frames}
    for v in sorted({video_of(f) for f in frames}):
        groups[f'video:{v}'] = [f for f in frames if video_of(f) == v]

    tags = {f: set() for f in frames}
    if args.videos_table:
        vt = pd.read_csv(args.videos_table, dtype=str, keep_default_na=False, encoding='utf-8-sig')
        vtags = {Path(r['file']).stem: {t.strip() for t in r['tags'].split(',') if t.strip()} | {f"quality:{r['road_quality']}"}
                 for _, r in vt.iterrows()}
        for f in frames:
            tags[f] |= vtags.get(video_of(f), set())
    if args.frame_tags:
        ft = pd.read_csv(args.frame_tags, dtype=str, keep_default_na=False, encoding='utf-8-sig')
        for _, r in ft.iterrows():
            f = Path(r['frame']).stem
            if f in tags:
                tags[f] |= {t.strip() for t in r['tags'].split(',') if t.strip()}
    for t in sorted(set().union(*tags.values())):
        groups[f'tag:{t}'] = [f for f in frames if t in tags[f]]

    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, fr in groups.items():
        res = evaluate(gt, preds, fr, args.conf)
        print(f'\n=== {name}: кадров {len(fr)} ===')
        print(res.to_string(index=False))
        tot = res[res.cls == 'ALL'].iloc[0]
        summary.append(dict(group=name, frames=len(fr), n_gt=tot.n_gt, precision=tot.precision, recall=tot.recall,
                            mAP50=tot.AP50, mAP50_95=tot.AP50_95))
        if out:
            res.to_csv(out / (name.replace(':', '_') + '.csv'), index=False, encoding='utf-8-sig')
    print('\n=== Сводка ===')
    sm = pd.DataFrame(summary)
    print(sm.to_string(index=False))
    if out:
        sm.to_csv(out / 'summary.csv', index=False, encoding='utf-8-sig')
        print('метрики сохранены в', out)


if __name__ == '__main__':
    main()
