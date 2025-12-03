from typing import List, Dict, Any
import os
import json

from config import paths
from .aligner import LexiconAligner
from .preprocess import load_jsonl, save_jsonl


def auto_label_split(
    raw_split_data: List[Dict[str, Any]],
    nmt_out_path: str,
    clf_out_path: str,
    aligner: LexiconAligner,
) -> None:
    hi_sentences = [ex["hi"] for ex in raw_split_data]
    en_sentences = [ex["en"] for ex in raw_split_data]

    labeled = aligner.process_corpus(hi_sentences, en_sentences)
    print(f"Labeled {len(labeled)} sentences for {nmt_out_path}")

    # NMT data
    save_jsonl(labeled, nmt_out_path)

    # WSD classifier data (one main sense per sentence)
    clf_data: List[Dict[str, Any]] = []
    for item in labeled:
        labels = item.get("labels", [])
        if not labels:
            continue
        main_sense = labels[0]["sense"]
        clf_data.append({"hi": item["hi"], "sense": main_sense})

    save_jsonl(clf_data, clf_out_path)
    print(f"WSD data written to {clf_out_path}")


def main():
    # load raw splits
    train_data = load_jsonl(paths.raw_train_path)
    val_data = load_jsonl(paths.raw_val_path)
    test_data = load_jsonl(paths.raw_test_path)

    # optionally add synthetic pairs to train
    if os.path.exists(paths.synthetic_raw_path):
        print(f"Loading synthetic pairs from {paths.synthetic_raw_path}...")
        synthetic_data = load_jsonl(paths.synthetic_raw_path)
        # we expect keys "hi" and "en" already; if not, adapt
        train_data = train_data + synthetic_data
        print(f"Train size after adding synthetic: {len(train_data)}")
    else:
        print("No synthetic_aug.jsonl found. Training will use gold train only.")

    # init aligner with lexicon
    aligner = LexiconAligner(paths.lexicon_path)

    print("Auto-labeling train split...")
    auto_label_split(
        train_data,
        paths.processed_nmt_train,
        paths.processed_clf_train,
        aligner,
    )

    print("Auto-labeling val split...")
    auto_label_split(
        val_data,
        paths.processed_nmt_val,
        paths.processed_clf_val,
        aligner,
    )

    print("Auto-labeling test split...")
    auto_label_split(
        test_data,
        paths.processed_nmt_test,
        paths.processed_clf_test,
        aligner,
    )

    print("✅ Auto-labeling complete.")


if __name__ == "__main__":
    main()
