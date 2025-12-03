import json
from typing import List, Dict, Tuple

from config import paths


def load_special_sense_tokens_from_lexicon() -> List[str]:
    with open(paths.lexicon_path, "r", encoding="utf-8") as f:
        lex = json.load(f)

    sense_names = set()
    for senses in lex.values():
        for s in senses.keys():
            sense_names.add(s)
    return [f"<{name}>" for name in sorted(sense_names)]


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
