import os
import re
import json
import random
import unicodedata
from typing import List, Dict, Any, Tuple

from tqdm import tqdm

from config import paths


def load_parallel_from_txt(
    hi_path: str,
    en_path: str,
) -> List[Dict[str, str]]:
    """Load line-aligned Hindi & English into list of dicts."""
    with open(hi_path, "r", encoding="utf-8") as f_hi, open(
        en_path, "r", encoding="utf-8"
    ) as f_en:
        hi_lines = [line.strip() for line in f_hi if line.strip()]
        en_lines = [line.strip() for line in f_en if line.strip()]

    if len(hi_lines) != len(en_lines):
        print(
            f"WARNING: Hindi lines ({len(hi_lines)}) != English lines ({len(en_lines)})"
        )
        n = min(len(hi_lines), len(en_lines))
        hi_lines = hi_lines[:n]
        en_lines = en_lines[:n]

    return [{"hi": hi, "en": en} for hi, en in zip(hi_lines, en_lines)]


def save_jsonl(data: List[Dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for obj in data:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def clean_text_hi(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("**", "")
    text = re.sub(r"[^\u0900-\u097F\s।.,!?ःँं़-]", "", text)
    text = text.replace("।।", "।")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_text_en(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("**", "")
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s.,!?'-]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_parallel_data(
    data: List[Dict[str, str]],
    min_len: int = 3,
    max_len: int = 80,
) -> List[Dict[str, str]]:
    cleaned = []
    seen = set()
    for ex in tqdm(data, desc="Cleaning parallel data"):
        hi_raw = ex.get("hi", "").strip()
        en_raw = ex.get("en", "").strip()
        if not hi_raw or not en_raw:
            continue

        hi = clean_text_hi(hi_raw)
        en = clean_text_en(en_raw)
        if not hi or not en:
            continue

        hi_tokens = hi.split()
        if len(hi_tokens) < min_len or len(hi_tokens) > max_len:
            continue

        key = (hi, en)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({"hi": hi, "en": en})
    return cleaned


def train_val_test_split(
    data: List[Dict[str, Any]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    random.seed(seed)
    random.shuffle(data)
    n = len(data)
    n_train = int(train_ratio * n)
    n_val = int(val_ratio * n)
    train = data[:n_train]
    val = data[n_train : n_train + n_val]
    test = data[n_train + n_val :]
    return train, val, test


def main():
    # Step 0: build cleaned parallel_5000.jsonl
    if not os.path.exists(paths.raw_parallel_path):
        print("Building cleaned parallel_5000.jsonl from txt files...")
        data = load_parallel_from_txt(paths.raw_hindi_txt, paths.raw_english_txt)
        print(f"Loaded {len(data)} raw pairs.")
        data = clean_parallel_data(data)
        print(f"After cleaning: {len(data)} pairs.")
        save_jsonl(data, paths.raw_parallel_path)
        print(f"Saved cleaned parallel data to {paths.raw_parallel_path}")
    else:
        print(f"Using existing {paths.raw_parallel_path}")
        data = load_jsonl(paths.raw_parallel_path)
        print(f"Loaded {len(data)} cleaned pairs.")

    # Step 1: split into train/val/test
    print("Splitting into train/val/test...")
    train_data, val_data, test_data = train_val_test_split(data)
    print(
        f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}"
    )

    save_jsonl(train_data, paths.raw_train_path)
    save_jsonl(val_data, paths.raw_val_path)
    save_jsonl(test_data, paths.raw_test_path)
    print("Raw splits saved.")


if __name__ == "__main__":
    main()
