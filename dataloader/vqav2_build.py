"""Build Tiny VQA dataset: 310 classes, Non-IID partition, modal-missing index.

Usage:
    python -m dataloader.vqav2_build \
        --data_root /path/to/data/vqav2 \
        --output_dir /path/to/data/vqav2/tiny \
        --alpha 0.1 \
        --n_clients 30 \
        --num_classes 310 \
        --min_occurrence 180 \
        --modal_missing_rate 0.3

Creates:
    tiny/vqa.train.jsonl       - 64K training samples
    tiny/vqa.rest_val.jsonl    - 5K test samples
    tiny/answer2label.txt      - answer-to-label mapping
    tiny/non-iid/client{id}.jsonl - Non-IID client splits
    tiny/non-iid/statistic.jsonl - Per-client class distribution
    tiny/modal-missing-non-iid/client{id}-img-text.jsonl
    tiny/modal-missing-non-iid/client{id}-img-only.jsonl
    tiny/modal-missing-non-iid/client{id}-text-only.jsonl
"""

import json
import os
import random
import argparse
import collections


def process_punctuation(inText):
    outText = inText
    for punc in [';', r'\,', r'\.', '!', r'\?', r'\(', r'\)', '"', "'"]:
        outText = outText.replace(punc, '')
    return outText


def process_digit_article(inText):
    outText = []
    for token in inText.split():
        if token.isdigit():
            token = '0'
        elif token in {'a', 'an', 'the'}:
            token = ''
        outText.append(token)
    outText = ' '.join(outText).strip()
    return outText


def normalize_answer(answer):
    answer = answer.lower()
    answer = process_punctuation(answer)
    answer = process_digit_article(answer)
    answer = answer.strip()
    return answer


def make_dataset_index(
    data_root, output_dir, tokenizer_path=None,
    num_classes=310, min_occurrence=180, seed=42
):
    """Create Tiny VQA dataset index from VQAv2 annotations."""
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)

    train_ann = json.load(
        open(os.path.join(data_root, 'v2_mscoco_train2014_annotations.json'))
    )
    val_ann = json.load(
        open(os.path.join(data_root, 'v2_mscoco_val2014_annotations.json'))
    )
    train_qst = json.load(
        open(os.path.join(data_root, 'v2_OpenEnded_mscoco_train2014_questions.json'))
    )
    val_qst = json.load(
        open(os.path.join(data_root, 'v2_OpenEnded_mscoco_val2014_questions.json'))
    )

    qst_lookup = {}
    for q in train_qst['questions'] + val_qst['questions']:
        qst_lookup[q['question_id']] = q['question']

    answer_count = collections.Counter()
    all_annotations = train_ann['annotations'] + val_ann['annotations']

    qa_pairs = {}
    for ann in all_annotations:
        key = (ann['image_id'], ann['question_id'])
        answers = [normalize_answer(a['answer']) for a in ann['answers']]
        if key not in qa_pairs:
            qa_pairs[key] = {'answers': answers, 'question_id': ann['question_id']}
        else:
            qa_pairs[key]['answers'].extend(answers)

    for key, item in qa_pairs.items():
        for ans in set(item['answers']):
            answer_count[ans] += 1

    sorted_answers = answer_count.most_common()
    selected_answers = []
    for ans, count in sorted_answers:
        if count >= min_occurrence:
            selected_answers.append(ans)
        if len(selected_answers) >= num_classes:
            break

    ans2label = {ans: idx for idx, ans in enumerate(selected_answers)}
    print(f"Selected {len(selected_answers)} answer classes "
          f"(min_occurrence={min_occurrence})")

    train_img_dir = os.path.join(data_root, 'train2014')
    val_img_dir = os.path.join(data_root, 'val2014')

    def get_image_path(image_id):
        filename = f"COCO_train2014_{str(image_id).zfill(12)}.jpg"
        path = os.path.join(train_img_dir, filename)
        if os.path.exists(path):
            return path
        filename = f"COCO_val2014_{str(image_id).zfill(12)}.jpg"
        return os.path.join(val_img_dir, filename)

    samples = []
    for key, item in qa_pairs.items():
        image_id, question_id = key
        question = qst_lookup[question_id]

        answer_scores = collections.Counter()
        for ans in item['answers']:
            if ans in ans2label:
                answer_scores[ans2label[ans]] += 1

        if len(answer_scores) == 0:
            continue

        total = sum(answer_scores.values())
        label = {str(k): v / total for k, v in answer_scores.items()}

        image_path = get_image_path(image_id)
        samples.append({
            'image_path': image_path,
            'question': question,
            'label': label,
        })

    print(f"Total valid samples: {len(samples)}")

    random.shuffle(samples)
    n_train = 64000
    n_test = 5000

    train_data = samples[:n_train]
    test_data = samples[n_train:n_train + n_test]

    print(f"Split: train={len(train_data)}, test={len(test_data)}")

    os.makedirs(output_dir, exist_ok=True)

    for name, data in [('vqa.train', train_data),
                       ('vqa.rest_val', test_data)]:
        with open(os.path.join(output_dir, f'{name}.jsonl'), 'w') as f:
            for item in data:
                f.write(json.dumps(item) + '\n')

    with open(os.path.join(output_dir, 'answer2label.txt'), 'w') as f:
        for ans, label_id in sorted(ans2label.items(), key=lambda x: x[1]):
            f.write(f"{ans}\t{label_id}\n")

    print(f"Data written to {output_dir}")
    return ans2label, samples


def make_noniid_index(
    output_dir, data_path, alpha, n_clients, num_classes=310, seed=42
):
    """Create Non-IID partition using Dirichlet distribution."""
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)

    data = []
    with open(data_path, 'r') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))

    labels = []
    for item in data:
        label_scores = item.get('label', {})
        if label_scores:
            dominant = max(label_scores, key=label_scores.get)
            labels.append(int(dominant))
        else:
            labels.append(0)

    labels = np.array(labels)

    n_classes = num_classes
    client_indices = {i: [] for i in range(n_clients)}

    for c in range(n_classes):
        class_indices = np.where(labels == c)[0]
        if len(class_indices) == 0:
            continue

        proportions = np.random.dirichlet(np.repeat(alpha, n_clients))
        proportions = (proportions * len(class_indices)).astype(int)
        remainder = len(class_indices) - proportions.sum()
        for i in range(remainder):
            proportions[i % n_clients] += 1

        np.random.shuffle(class_indices)
        start = 0
        for i in range(n_clients):
            end = start + proportions[i]
            client_indices[i].extend(class_indices[start:end].tolist())
            start = end

    noniid_dir = os.path.join(output_dir, 'non-iid')
    os.makedirs(noniid_dir, exist_ok=True)

    stats = {}
    for i in range(n_clients):
        client_data = [data[idx] for idx in client_indices[i]]
        random.shuffle(client_data)

        with open(os.path.join(noniid_dir, f'client{i}.jsonl'), 'w') as f:
            for item in client_data:
                f.write(json.dumps(item) + '\n')

        client_labels = [int(labels[idx]) for idx in client_indices[i]]
        class_dist = collections.Counter(client_labels)
        stats[f'client{i}'] = {
            'total': len(client_data),
            'class_distribution': {int(k): int(v) for k, v in sorted(class_dist.items())},
        }

    with open(os.path.join(noniid_dir, 'statistic.jsonl'), 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"Non-IID partition: {n_clients} clients, alpha={alpha}")
    for i in range(min(3, n_clients)):
        print(f"  client{i}: {stats[f'client{i}']['total']} samples")


def make_modal_missing_index(
    output_dir, noniid_dir, modal_missing_rate, n_clients, seed=42
):
    """Create modal-missing index using Bernoulli distribution."""
    random.seed(seed)

    mm_dir = os.path.join(output_dir, 'modal-missing-non-iid')
    os.makedirs(mm_dir, exist_ok=True)

    for client_id in range(n_clients):
        client_path = os.path.join(noniid_dir, f'client{client_id}.jsonl')
        if not os.path.exists(client_path):
            continue

        data = []
        with open(client_path, 'r') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))

        img_text_data = []
        img_only_data = []
        text_only_data = []

        for item in data:
            # Independent Bernoulli per modality (matches paper definition:
            # "equal missing rate q for each modality"). At q=0.5 this gives
            # 25% complete pairs, 25% img-only, 25% text-only, 25% both-missing
            # (discarded). The previous single-variable approach gave 0%
            # complete pairs at q=0.5, breaking prototype computation.
            r_img = random.random()
            r_text = random.random()
            if r_img >= modal_missing_rate and r_text >= modal_missing_rate:
                img_text_data.append(item)
            elif r_img < modal_missing_rate and r_text >= modal_missing_rate:
                text_only_data.append(item)   # image missing, text present
            elif r_img >= modal_missing_rate and r_text < modal_missing_rate:
                img_only_data.append(item)    # text missing, image present
            # else: both missing → discard

        for name, split_data in [('img-text', img_text_data),
                                 ('img-only', img_only_data),
                                 ('text-only', text_only_data)]:
            with open(os.path.join(
                mm_dir, f'client{client_id}-{name}.jsonl'
            ), 'w') as f:
                for item in split_data:
                    f.write(json.dumps(item) + '\n')

    print(f"Modal-missing index: rate={modal_missing_rate}")


def parse_args():
    parser = argparse.ArgumentParser(description='Build Tiny VQA dataset')
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--n_clients', type=int, default=30)
    parser.add_argument('--num_classes', type=int, default=310)
    parser.add_argument('--min_occurrence', type=int, default=180)
    parser.add_argument('--modal_missing_rate', type=float, default=0.3)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    output_dir = args.output_dir or os.path.join(args.data_root, 'tiny')

    make_dataset_index(
        data_root=args.data_root,
        output_dir=output_dir,
        num_classes=args.num_classes,
        min_occurrence=args.min_occurrence,
    )

    train_path = os.path.join(output_dir, 'vqa.train.jsonl')
    make_noniid_index(
        output_dir=output_dir,
        data_path=train_path,
        alpha=args.alpha,
        n_clients=args.n_clients,
        num_classes=args.num_classes,
    )

    noniid_dir = os.path.join(output_dir, 'non-iid')
    make_modal_missing_index(
        output_dir=output_dir,
        noniid_dir=noniid_dir,
        modal_missing_rate=args.modal_missing_rate,
        n_clients=args.n_clients,
    )

    print("Done!")
