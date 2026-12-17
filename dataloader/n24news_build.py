"""Prepare the official N24News train and test splits for federated training."""

import argparse
import json
import shutil
from pathlib import Path

from .vqav2_build import make_modal_missing_index, make_noniid_index


SECTIONS = (
    'Art & Design', 'Automobiles', 'Books', 'Dance', 'Economy', 'Education',
    'Fashion & Style', 'Food', 'Global Business', 'Health', 'Media',
    'Movies', 'Music', 'Opinion', 'Real Estate', 'Science', 'Sports',
    'Style', 'Technology', 'Television', 'Theater', 'Travel', 'Well',
    'Your Money',
)
SPLIT_SIZES = {'train': 48_988, 'test': 6_124}
MISSING_RATES = (0.1, 0.2, 0.3, 0.4, 0.5)


def load_split(data_root, split, section_ids):
    index = data_root / 'news' / f'nytimes_{split}.json'
    with index.open(encoding='utf-8') as stream:
        rows = json.load(stream)
    expected = SPLIT_SIZES[split]
    if len(rows) != expected:
        raise ValueError(f'{index} has {len(rows):,} rows, expected {expected:,}.')

    samples = []
    for row in rows:
        image = data_root / 'imgs' / f"{row['image_id']}.jpg"
        if not image.is_file():
            raise FileNotFoundError(f'N24News {split} image is missing: {image}')
        section = row.get('section')
        if section not in section_ids:
            raise ValueError(f'Unexpected N24News section {section!r} in {index}.')
        samples.append({
            'image_path': str(image),
            'question': (row.get('headline') or '').strip() or 'news',
            'label': {str(section_ids[section]): 1.0},
        })
    print(f'{split}: {len(samples):,} image–headline pairs')
    return samples


def write_jsonl(path, samples):
    with path.open('w', encoding='utf-8') as stream:
        for sample in samples:
            stream.write(json.dumps(sample) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', type=Path, required=True,
                        help='Unpacked dataset root containing news/ and imgs/.')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--alpha', type=float, default=0.2)
    parser.add_argument('--n_clients', type=int, default=30)
    parser.add_argument('--modal_missing_rates', type=float, nargs='+',
                        choices=MISSING_RATES, default=MISSING_RATES)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    output = args.output_dir.resolve()
    section_ids = {section: i for i, section in enumerate(SECTIONS)}
    train = load_split(data_root, 'train', section_ids)
    test = load_split(data_root, 'test', section_ids)

    output.mkdir(parents=True, exist_ok=True)
    train_index = output / 'vqa.train.jsonl'
    write_jsonl(train_index, train)
    write_jsonl(output / 'vqa.rest_val.jsonl', test)
    with (output / 'answer2label.txt').open('w', encoding='utf-8') as stream:
        for section, label in section_ids.items():
            stream.write(f'{section}\t{label}\n')

    make_noniid_index(output_dir=output, data_path=train_index, alpha=args.alpha,
                      n_clients=args.n_clients, num_classes=len(SECTIONS), seed=args.seed)
    partition = output / 'non-iid'
    for rate in args.modal_missing_rates:
        split_dir = output / f'tiny-p{str(rate).replace(".", "")}'
        make_modal_missing_index(output_dir=split_dir, noniid_dir=partition,
                                 modal_missing_rate=rate, n_clients=args.n_clients,
                                 seed=args.seed)
        # Copy the small indexes so the prepared layout works without symlinks.
        for name in ('vqa.train.jsonl', 'vqa.rest_val.jsonl', 'answer2label.txt'):
            target = split_dir / name
            if target.resolve() != output / name:
                shutil.copyfile(output / name, target)
        target_partition = split_dir / partition.name
        if target_partition.resolve() != partition:
            shutil.copytree(partition, target_partition, dirs_exist_ok=True)


if __name__ == '__main__':
    main()
