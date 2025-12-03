from dataclasses import dataclass


@dataclass
class Paths:
    # raw original txt files
    raw_english_txt: str = "data/raw/english_data.txt"
    raw_hindi_txt: str = "data/raw/hindi_data.txt"

    # cleaned full parallel data
    raw_parallel_path: str = "data/raw/parallel_5000.jsonl"

    # raw splits
    raw_train_path: str = "data/raw/train.jsonl"
    raw_val_path: str = "data/raw/val.jsonl"
    raw_test_path: str = "data/raw/test.jsonl"

    # synthetic backtranslated pairs (optional)
    synthetic_raw_path: str = "data/raw/synthetic_aug.jsonl"

    # lexicon (Hindi homographs → senses)
    lexicon_path: str = "data/lexicon.json"

    # processed data for NMT
    processed_nmt_train: str = "data/processed/nmt_train.jsonl"
    processed_nmt_val: str = "data/processed/nmt_val.jsonl"
    processed_nmt_test: str = "data/processed/nmt_test.jsonl"

    # processed data for WSD classifier
    processed_clf_train: str = "data/processed/wsd_train.jsonl"
    processed_clf_val: str = "data/processed/wsd_val.jsonl"
    processed_clf_test: str = "data/processed/wsd_test.jsonl"


@dataclass
class ModelConfig:
    nmt_model_name: str = "facebook/mbart-large-50"
    clf_model_name: str = "xlm-roberta-base"
    max_source_length: int = 128
    max_target_length: int = 128


@dataclass
class TrainingConfig:
    nmt_batch_size: int = 4
    nmt_num_epochs: int = 3
    nmt_learning_rate: float = 5e-5

    clf_batch_size: int = 8
    clf_num_epochs: int = 5
    clf_learning_rate: float = 2e-5

    gradient_accumulation_steps: int = 1
    warmup_steps: int = 500
    weight_decay: float = 0.01
    logging_steps: int = 100
    save_every_epochs: int = 1


paths = Paths()
model_cfg = ModelConfig()
train_cfg = TrainingConfig()
