import json
from typing import List, Dict, Any

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


class TranslationDataset(Dataset):
    """
    For fine-tuning mBART on tagged Hindi -> English.
    Expects jsonl with:
      {"hi_tagged": "...", "en": "..."}
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizerBase,
        max_source_length: int,
        max_target_length: int,
    ):
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length

        self.samples: List[Dict[str, Any]] = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                self.samples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.samples[idx]
        src_text = item["hi_tagged"]
        tgt_text = item["en"]

        model_inputs = self.tokenizer(
            src_text,
            truncation=True,
            max_length=self.max_source_length,
            padding="max_length",
        )

        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                tgt_text,
                truncation=True,
                max_length=self.max_target_length,
                padding="max_length",
            )["input_ids"]

        model_inputs["labels"] = labels
        return {k: torch.tensor(v) for k, v in model_inputs.items()}


class WSDClassifierDataset(Dataset):
    """
    For training a sense classifier: raw Hindi -> one sense label.
    Expects jsonl with:
      {"hi": "...", "sense": "sense_fruit"}
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int,
        label2id: Dict[str, int],
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label2id = label2id
        self.samples: List[Dict[str, Any]] = []

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                if "hi" not in obj or "sense" not in obj:
                    continue
                self.samples.append(obj)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        text = sample["hi"]
        sense = sample["sense"]
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
        )
        enc["labels"] = self.label2id[sense]
        return {k: torch.tensor(v) for k, v in enc.items()}
