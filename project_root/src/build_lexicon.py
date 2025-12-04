import os
import json
from collections import defaultdict, Counter
from typing import Dict, List

from tqdm import tqdm
from simalign import SentenceAligner   # use SentenceAligner

import spacy

from config import paths

# load spaCy English model once
# make sure to run: python -m spacy download en_core_web_sm
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])


def load_parallel(path: str) -> List[Dict[str, str]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def simple_en_lemma(token: str) -> str:
    """Proper lemmatization via spaCy (ran -> run, etc.)."""
    clean_token = token.lower().strip()
    if not clean_token:
        return clean_token
    doc = nlp(clean_token)
    if len(doc) > 0:
        return doc[0].lemma_
    return clean_token


def build_hi_to_en_counts(
    parallel_data: List[Dict[str, str]],
    alignment_model: str = "bert",
    token_type: str = "bpe",
) -> Dict[str, Counter]:
    """
    Build Hindi→English lemma counts using word alignment on train data.
    hi2en_counts[hi_token][en_lemma] = count
    """
    # ❗ Do NOT pass matching_methods → use defaults to avoid KeyError
    aligner = SentenceAligner(
        model=alignment_model,
        token_type=token_type,
    )

    hi2en_counts: Dict[str, Counter] = defaultdict(Counter)

    for ex in tqdm(parallel_data, desc="Building hi→en counts (train only)"):
        hi_tokens = ex["hi"].split()
        en_tokens = ex["en"].split()

        aligns = aligner.get_word_aligns(hi_tokens, en_tokens)
        # Prefer "itermax" if available, otherwise use any available method
        if isinstance(aligns, dict):
            if "itermax" in aligns:
                itmax = aligns["itermax"]
            else:
                # take first method's alignments
                first_key = next(iter(aligns.keys()))
                itmax = aligns[first_key]
        else:
            # some old versions may return list directly
            itmax = aligns

        for hi_idx, en_idx in itmax:
            if hi_idx < 0 or hi_idx >= len(hi_tokens):
                continue
            if en_idx < 0 or en_idx >= len(en_tokens):
                continue
            hi_tok = hi_tokens[hi_idx].strip()
            en_tok = en_tokens[en_idx].strip().lower()
            if not hi_tok or not en_tok:
                continue
            en_lemma = simple_en_lemma(en_tok)
            if not en_lemma:
                continue
            hi2en_counts[hi_tok][en_lemma] += 1

    return hi2en_counts


def filter_homograph_candidates(
    hi2en_counts: Dict[str, Counter],
    min_total: int = 5,
    min_distinct: int = 2,
) -> Dict[str, Counter]:
    """
    Keep only Hindi words that:
      - appear at least min_total times in alignments
      - align to at least min_distinct different English lemmas
    """
    result = {}
    for hi_tok, counter in hi2en_counts.items():
        total = sum(counter.values())
        if total < min_total:
            continue
        if len(counter) < min_distinct:
            continue
        result[hi_tok] = counter
    return result


def build_lexicon_from_counts(
    hi2en_counts: Dict[str, Counter],
    max_senses_per_word: int = 4,
    min_count_per_sense: int = 3,
) -> Dict[str, Dict[str, List[str]]]:
    """
    Build lexicon:
      {
        "फल": {
          "sense_fruit": ["fruit"],
          "sense_result": ["result"]
        },
        ...
      }
    """
    lexicon: Dict[str, Dict[str, List[str]]] = {}

    for hi_tok, counter in hi2en_counts.items():
        most_common = counter.most_common()
        senses_for_word: Dict[str, List[str]] = {}
        used = set()

        for en_lemma, count in most_common:
            if count < min_count_per_sense:
                continue
            if len(senses_for_word) >= max_senses_per_word:
                break
            if en_lemma in used:
                continue

            sense_name = f"sense_{en_lemma}"
            senses_for_word[sense_name] = [en_lemma]
            used.add(en_lemma)

        if senses_for_word:
            lexicon[hi_tok] = senses_for_word

    return lexicon


def main():
    if not os.path.exists(paths.raw_train_path):
        raise FileNotFoundError(
            f"{paths.raw_train_path} not found. Run preprocess.py first to create train.jsonl."
        )

    print(f"Loading train data from {paths.raw_train_path} for lexicon building...")
    train_data = load_parallel(paths.raw_train_path)
    print(f"Loaded {len(train_data)} train pairs.")

    hi2en_counts = build_hi_to_en_counts(train_data)
    candidates = filter_homograph_candidates(hi2en_counts)
    print(f"Found {len(candidates)} candidate Hindi homograph words.")

    lexicon = build_lexicon_from_counts(hi2en_counts=candidates)

    os.makedirs(os.path.dirname(paths.lexicon_path), exist_ok=True)
    with open(paths.lexicon_path, "w", encoding="utf-8") as f:
        json.dump(lexicon, f, ensure_ascii=False, indent=2)
    print(f"✅ Saved lexicon with {len(lexicon)} entries to {paths.lexicon_path}")


if __name__ == "__main__":
    main()
