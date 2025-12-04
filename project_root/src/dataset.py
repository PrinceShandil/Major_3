import json
from typing import List, Dict, Any

import torch
from torch.utils.data import Dataset


# ============================================================
#                    HELPER: load jsonl
# ============================================================

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


# ============================================================
#                    TRANSLATION DATASET
# ============================================================

class TranslationDataset(Dataset):
    """
    Dataset for NMT:
      expects each item like:
        {
          "hi": "...",
          "en": "...",
          "hi_tagged": "...",   # Hindi with <sense_*> tags
          ...
        }

    We train on (hi_tagged -> en).
    """

    def __init__(
        self,
        data: List[Dict[str, Any]],
        tokenizer,
        max_source_len: int = 128,
        max_target_len: int = 128,
    ):
        self.data = data
        self.tokenizer = tokenizer
        self.max_source_len = max_source_len
        self.max_target_len = max_target_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ex = self.data[idx]
        # Prefer tagged Hindi if present; fallback to plain hi
        src = ex.get("hi_tagged", ex.get("hi", ""))
        tgt = ex.get("en", "")
        return {"src": src, "tgt": tgt}

    def collate_fn(self, batch: List[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        src_texts = [b["src"] for b in batch]
        tgt_texts = [b["tgt"] for b in batch]

        # Tokenize source
        model_inputs = self.tokenizer(
            src_texts,
            max_length=self.max_source_len,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )

        # Tokenize target as labels
        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                tgt_texts,
                max_length=self.max_target_len,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )["input_ids"]

        # Replace PAD with -100 so they are ignored in loss
        labels[labels == self.tokenizer.pad_token_id] = -100
        model_inputs["labels"] = labels

        return model_inputs


# ============================================================
#                WSD CLASSIFIER DATASET
# ============================================================

class WSDClassifierDataset(Dataset):
    """
    Dataset for WSD classifier (Hindi → sense label).

    Expects each item in processed WSD files to look like:
      {
        "hi": "...",
        "sense": "sense_fruit"
      }
    OR you might have:
      {
        "hi": "...",
        "labels": [{"index": 3, "sense": "sense_fruit"}, ...]
      }
    In that case, preprocessing code should flatten it into one example
    per sense. Here we assume a simple {"hi": ..., "sense": ...} format.
    """

    def __init__(
        self,
        data: List[Dict[str, Any]],
        tokenizer,
        max_length: int,
        label2id: Dict[str, int],
    ):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label2id = label2id

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ex = self.data[idx]
        text = ex["hi"]  # raw Hindi sentence
        sense = ex["sense"]  # e.g. "sense_fruit"
        label_id = self.label2id[sense]
        return {"text": text, "label": label_id}

    def collate_fn(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        texts = [b["text"] for b in batch]
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)

        enc = self.tokenizer(
            texts,
            max_length=self.max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )

        enc["labels"] = labels
        return enc
