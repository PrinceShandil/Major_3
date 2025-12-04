import json
from typing import List, Dict, Tuple, Optional

from simalign import SentenceAligner
from tqdm import tqdm


class LexiconAligner:
    """
    Uses word alignments + lexicon to insert sense tags into Hindi sentences.
    """

    def __init__(
        self,
        lexicon_path: str,
        alignment_model: str = "bert",
        token_type: str = "bpe",
    ):
        self.lexicon = self._load_lexicon(lexicon_path)
        # Do NOT pass matching_methods (avoid version-specific issues)
        self.aligner = SentenceAligner(
            model=alignment_model,
            token_type=token_type,
        )

    @staticmethod
    def _load_lexicon(path: str) -> Dict:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _normalize(token: str) -> str:
        return token.strip().lower()

    def _get_sense_for_alignment(
        self,
        hi_word: str,
        aligned_en_tokens: List[str],
    ) -> Optional[str]:
        hi_norm = self._normalize(hi_word)
        if hi_norm not in self.lexicon:
            return None

        senses = self.lexicon[hi_norm]  # sense_name -> [en_lemmas]
        aligned_norms = [self._normalize(t) for t in aligned_en_tokens]

        for sense_name, en_list in senses.items():
            for en_l in en_list:
                if self._normalize(en_l) in aligned_norms:
                    return sense_name
        return None

    def tag_sentence(
        self,
        hi_tokens: List[str],
        en_tokens: List[str],
        alignment: Dict[int, List[int]],
    ) -> Tuple[List[str], Dict[int, str]]:
        tagged_hi: List[str] = []
        label_dict: Dict[int, str] = {}

        for i, hi_tok in enumerate(hi_tokens):
            tagged_hi.append(hi_tok)
            hi_norm = self._normalize(hi_tok)
            if hi_norm not in self.lexicon:
                continue

            aligned_en_idxs = alignment.get(i, [])
            aligned_en_tokens = [en_tokens[j] for j in aligned_en_idxs]
            sense = self._get_sense_for_alignment(hi_tok, aligned_en_tokens)
            if sense is not None:
                tagged_hi.append(f"<{sense}>")
                label_dict[i] = sense

        return tagged_hi, label_dict

    def process_corpus(
        self,
        hi_sentences: List[str],
        en_sentences: List[str],
    ) -> List[Dict]:
        assert len(hi_sentences) == len(en_sentences)
        results = []

        for hi, en in tqdm(
            list(zip(hi_sentences, en_sentences)),
            desc="Auto-labeling corpus",
        ):
            hi_tokens = hi.split()
            en_tokens = en.split()
            aligns = self.aligner.get_word_aligns(hi_tokens, en_tokens)

            # Prefer "itermax" if present, otherwise fallback to any method
            if isinstance(aligns, dict):
                if "itermax" in aligns:
                    itmax = aligns["itermax"]
                else:
                    first_key = next(iter(aligns.keys()))
                    itmax = aligns[first_key]
            else:
                itmax = aligns

            align_dict: Dict[int, List[int]] = {}
            for hi_idx, en_idx in itmax:
                align_dict.setdefault(hi_idx, []).append(en_idx)

            tagged_hi, label_dict = self.tag_sentence(hi_tokens, en_tokens, align_dict)
            if not label_dict:
                continue

            results.append(
                {
                    "hi": hi,
                    "en": en,
                    "hi_tagged": " ".join(tagged_hi),
                    "labels": [{"index": i, "sense": s} for i, s in label_dict.items()],
                }
            )

        return results
