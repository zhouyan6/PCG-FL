"""VQAv2 dataset loader for BEiT3 end-to-end training.

Provides:
- VQAv2Dataset: loads images + tokenized questions + soft labels
- build_transform: train/val image transforms
- get_beit3_tokenizer: XLMRobertaTokenizer wrapper
- vqa_collate_fn: custom collate for variable-length inputs
"""

import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from PIL import Image
from transformers import XLMRobertaTokenizer


class PILToTensor:
    """Convert PIL Image to tensor, compatible with numpy 2.x."""
    def __call__(self, pic):
        arr = np.array(pic, np.uint8, copy=True)
        img = torch.tensor(arr, dtype=torch.float32)
        img = img.permute(2, 0, 1) / 255.0
        return img

# ImageNet normalization
INCEPTION_MEAN = (0.485, 0.456, 0.406)
INCEPTION_STD = (0.229, 0.224, 0.225)


class VQAv2Dataset(Dataset):
    """VQAv2 dataset with raw images and tokenized questions.

    Args:
        data_path: Path to JSONL file with entries:
            {"image_path": str, "question": str, "label": {answer_id: score, ...}}
        tokenizer: XLMRobertaTokenizer instance.
        transform: Image transforms.
        max_length: Maximum token sequence length.
        num_classes: Number of answer classes.
    """

    def __init__(self, data_path, tokenizer, transform=None,
                 max_length=64, num_classes=310):
        self.data = self._load_jsonl(data_path)
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_length = max_length
        self.num_classes = num_classes

    def _load_jsonl(self, path):
        data = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Load image
        image_path = item['image_path']
        image = Image.open(image_path).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)

        # Tokenize question
        encoded = self.tokenizer(
            item['question'],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )
        language_tokens = encoded['input_ids'].squeeze(0)
        padding_mask = encoded['attention_mask'].squeeze(0)
        # BEiT3 padding_mask: True = pad token
        padding_mask = (padding_mask == 0)

        # Soft label
        label = torch.zeros(self.num_classes)
        if 'label' in item:
            for ans_id_str, score in item['label'].items():
                ans_id = int(ans_id_str)
                if 0 <= ans_id < self.num_classes:
                    label[ans_id] = score

        return image, language_tokens, padding_mask, label


def build_transform(is_train, input_size=480):
    """Build image transforms for VQAv2.

    Args:
        is_train: Whether to use training augmentations.
        input_size: Resize/crop target size.

    Returns:
        torchvision Compose transform.
    """
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(
                input_size,
                scale=(0.5, 1.0),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(2, 7),
            PILToTensor(),
            transforms.Normalize(mean=INCEPTION_MEAN, std=INCEPTION_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(
                (input_size, input_size),
                interpolation=InterpolationMode.BICUBIC,
            ),
            PILToTensor(),
            transforms.Normalize(mean=INCEPTION_MEAN, std=INCEPTION_STD),
        ])


def get_beit3_tokenizer(sentencepiece_model_path):
    """Load XLMRobertaTokenizer with sentencepiece model.

    Args:
        sentencepiece_model_path: Path to beit3.spm file.

    Returns:
        XLMRobertaTokenizer instance.
    """
    return XLMRobertaTokenizer(sentencepiece_model_path)


def vqa_collate_fn(batch):
    """Collate function for VQAv2 DataLoader.

    Args:
        batch: List of (image, language_tokens, padding_mask, label) tuples.

    Returns:
        Tuple of batched tensors.
    """
    images = torch.stack([b[0] for b in batch], dim=0)
    lang_tokens = torch.stack([b[1] for b in batch], dim=0)
    pad_masks = torch.stack([b[2] for b in batch], dim=0)
    labels = torch.stack([b[3] for b in batch], dim=0)
    return images, lang_tokens, pad_masks, labels
