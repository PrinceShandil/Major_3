import json
from typing import List, Dict, Tuple

from config import paths


def load_special_sense_tokens_from_lexicon(lexicon_path: str):
    """Extract all <sense_*> tags from lexicon.json."""
    with open(lexicon_path, "r", encoding="utf-8") as f:
        lexicon = json.load(f)

    sense_tokens = set()
    for hi_word, senses in lexicon.items():
        for sense_name in senses.keys():
            sense_tokens.add(f"<{sense_name}>")
    return sense_tokens


def build_label_space_from_lexicon() -> Tuple[List[str], Dict[str, int]]:
    with open(paths.lexicon_path, "r", encoding="utf-8") as f:
        lex = json.load(f)

    sense_names = set()
    for senses in lex.values():
        for s in senses.keys():
            sense_names.add(s)

    label_names = sorted(sense_names)
    label2id = {name: i for i, name in enumerate(label_names)}
    return label_names, label2id
