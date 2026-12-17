"""Build UPMC-Food101 dataset in the same tiny-VQA jsonl format.

Produces a directory layout directly consumable by
experiment.vqav2.train_beit3_baselines via
--data_root <food101_root> --dataset_subdir tiny-p0X --num_classes 101.

Usage:
    python -m dataloader.food101_build \
        --data_root /path/to/upmc-food101 \
        --output_dir /path/to/food101data \
        --alpha 0.1 --n_clients 30 \
        --modal_missing_rates 0.1 0.2 0.3 0.4 0.5 \
        --test_size 5000

Creates (per rate r -> subdir tiny-p0X, X = r*10):
    tiny-p0X/vqa.rest_val.jsonl        (symlink, 5K test samples)
    tiny-p0X/answer2label.txt          (symlink)
    tiny-p0X/non-iid/client{i}.jsonl   (symlink, shared partition)
    tiny-p0X/modal-missing-non-iid/client{i}-{img-text,img-only,text-only}.jsonl
    tiny/ -> tiny-p01                  (symlink, matches vqav2 convention)

Also writes under output_dir:
    food.train.jsonl     full train samples (for reference / re-partition)
    food.rest_val.jsonl  sampled test set
    answer2label.txt     101 class names
    non-iid/             Dirichlet(alpha=0.1) partition over n_clients

Row schema (identical to VQAv2Dataset):
    {"image_path": <abs path>, "question": <title text>, "label": {<class_id>: 1.0}}
"""

import argparse
import csv
import json
import os
import random
from pathlib import Path

from dataloader.vqav2_build import (
    make_noniid_index,
    make_modal_missing_index,
)


def find_csv(data_root, split):
    """Locate the titles csv for a split, tolerating naming variants."""
    cands = []
    for p in Path(data_root).rglob('*.csv'):
        name = p.name.lower()
        if split in name and ('title' in name or 'cook' in name or name.endswith(f'{split}.csv')):
            cands.append(p)
    if not cands:
        # fall back: any csv whose name mentions the split
        for p in Path(data_root).rglob('*.csv'):
            if split in p.name.lower():
                cands.append(p)
    if not cands:
        raise FileNotFoundError(f'No {split} csv found under {data_root}')
    cands.sort(key=lambda p: len(str(p)))
    return cands[0]


def parse_csv(csv_path):
    """Parse a UPMC-Food101 titles csv.

    Root train.csv/test.csv format: id,text,annotation,label
    (id=filename e.g. apple_pie_851.jpg, annotation=class name).
    texts/{split}_titles.csv: id,text,annotation (no label) — also handled.
    """
    import html
    rows = []
    with open(csv_path, 'r', encoding='utf-8', errors='replace', newline='') as f:
        reader = csv.reader(f)
        header = next(reader, None)
        idx = {'class': 2, 'class_id': 3, 'img': 0, 'title': 1}
        if header:
            low = [h.strip().lstrip('\ufeff').lower() for h in header]
            for i, h in enumerate(low):
                if h in ('cook_class', 'class', 'category', 'annotation'):
                    idx['class'] = i
                elif h in ('cook_class_id', 'class_id', 'label'):
                    idx['class_id'] = i
                elif 'image' in h or h in ('img', 'file', 'filename', 'id'):
                    idx['img'] = i
                elif h in ('title', 'text', 'caption'):
                    idx['title'] = i
        for r in reader:
            if len(r) <= max(idx.values()):
                continue
            rows.append({
                'class': r[idx['class']].strip(),
                'img': r[idx['img']].strip(),
                'title': html.unescape(r[idx['title']].strip()),
            })
    return rows


def find_image(data_root, img_ref, cls, split):
    """Resolve image under images/{split}/{class}/{filename}."""
    p = Path(data_root) / 'images' / split / cls / Path(img_ref).name
    if p.exists():
        return p
    # some references carry 'class/filename' style paths
    p2 = Path(data_root) / 'images' / split / img_ref
    if p2.exists():
        return p2
    return None


def subsample_stratified(samples, total, seed=42):
    """Stratified per-class subsample down to ~total samples."""
    if total is None or total >= len(samples):
        return samples
    rng = random.Random(seed)
    by_class = {}
    for s in samples:
        cls = next(iter(s['label']))
        by_class.setdefault(cls, []).append(s)
    n_classes = len(by_class)
    per_class = max(1, total // n_classes)
    out = []
    for cls in sorted(by_class):
        group = by_class[cls]
        rng.shuffle(group)
        out.extend(group[:per_class])
    rng.shuffle(out)
    print(f'  stratified subsample: {len(samples)} -> {len(out)} '
          f'({per_class}/class x {n_classes})')
    return out


def build_jsonl(data_root, split, out_path, class2id, size_limit=None, seed=42):
    csv_path = find_csv(data_root, split)
    print(f'[{split}] csv: {csv_path}')
    rows = parse_csv(csv_path)
    print(f'[{split}] parsed rows: {len(rows)}')

    samples = []
    missing = 0
    for r in rows:
        if r['class'] not in class2id:
            continue
        img = find_image(data_root, r['img'], r['class'], split)
        if img is None:
            missing += 1
            continue
        samples.append({
            'image_path': str(img.resolve()),
            'question': r['title'] if r['title'] else 'food',
            'label': {str(class2id[r['class']]): 1.0},
        })

    print(f'[{split}] matched: {len(samples)}, image-missing: {missing}')
    if missing > len(rows) * 0.5:
        raise RuntimeError(
            f'Too many missing images ({missing}/{len(rows)}); '
            'check --data_root layout (expected images/ + texts csv).'
        )

    rng = random.Random(seed)
    rng.shuffle(samples)
    if size_limit is not None:
        samples = subsample_stratified(samples, size_limit, seed)

    with open(out_path, 'w', encoding='utf-8') as f:
        for s in samples:
            f.write(json.dumps(s) + '\n')
    print(f'[{split}] written: {out_path}')
    return samples


def main():
    ap = argparse.ArgumentParser(description='Build UPMC-Food101 federated data')
    ap.add_argument('--data_root', type=str, required=True,
                    help='Unzipped UPMC-Food101 root (contains images/ + texts csv)')
    ap.add_argument('--output_dir', type=str, required=True)
    ap.add_argument('--alpha', type=float, default=0.1)
    ap.add_argument('--n_clients', type=int, default=30)
    ap.add_argument('--num_classes', type=int, default=101)
    ap.add_argument('--modal_missing_rates', type=float, nargs='+',
                    default=[0.1, 0.2, 0.3, 0.4, 0.5])
    ap.add_argument('--test_size', type=int, default=5000)
    ap.add_argument('--train_size', type=int, default=0,
                    help='Stratified train subsample budget (0 = use all)')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- discover class names from train csv ----
    train_csv = find_csv(args.data_root, 'train')
    rows = parse_csv(train_csv)
    classes = sorted({r['class'] for r in rows if r['class']})
    if len(classes) < args.num_classes:
        raise RuntimeError(
            f'Found only {len(classes)} classes, expected {args.num_classes}')
    classes = classes[:args.num_classes]
    class2id = {c: i for i, c in enumerate(classes)}
    print(f'Classes: {len(classes)} (first: {classes[:3]})')

    with open(out / 'answer2label.txt', 'w', encoding='utf-8') as f:
        for c in classes:
            f.write(f'{c}\t{class2id[c]}\n')

    # ---- build jsonl ----
    train_path = out / 'food.train.jsonl'
    test_path = out / 'food.rest_val.jsonl'
    build_jsonl(args.data_root, 'train', train_path, class2id,
                size_limit=args.train_size or None, seed=args.seed)
    build_jsonl(args.data_root, 'test', test_path, class2id,
                size_limit=args.test_size, seed=args.seed)

    # ---- non-iid partition (shared across all rates) ----
    make_noniid_index(
        output_dir=str(out),
        data_path=str(train_path),
        alpha=args.alpha,
        n_clients=args.n_clients,
        num_classes=args.num_classes,
    )
    noniid_dir = out / 'non-iid'

    # ---- per-rate modal-missing dirs ----
    for rate in args.modal_missing_rates:
        tag = f'p{int(round(rate * 10)):02d}'
        sub = out / f'tiny-{tag}'
        sub.mkdir(exist_ok=True)
        # shared files as symlinks
        for name, target in [
            ('vqa.rest_val.jsonl', test_path),
            ('answer2label.txt', out / 'answer2label.txt'),
            ('non-iid', noniid_dir),
        ]:
            link = sub / name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(os.path.relpath(target, sub))
        # generate modal-missing index into the subdir
        make_modal_missing_index(
            output_dir=str(sub),
            noniid_dir=str(noniid_dir),
            modal_missing_rate=rate,
            n_clients=args.n_clients,
        )
        print(f'built {sub} (rho={rate})')

    # convention symlink: tiny -> tiny-p01 (first rate)
    tiny = out / 'tiny'
    if tiny.is_symlink() or tiny.exists():
        tiny.unlink()
    tiny.symlink_to('tiny-p01')
    print('Done!')


if __name__ == '__main__':
    main()
