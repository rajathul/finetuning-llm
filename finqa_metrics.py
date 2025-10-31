import string
import re
from collections import Counter

class _FinQANormalizationMixin:
    """A helper to provide normalization logic."""
    @staticmethod
    def _normalize_answer(s: str) -> str:
        number_words = {'thousand': 1e3, 'million': 1e6, 'billion': 1e9}
        s = str(s).lower().strip().replace('$', '').replace(',', '')
        for word, value in number_words.items():
            s = re.sub(f'(\\d+\\.?\\d*)\\s*{word}', lambda m: str(float(m.group(1)) * value), s)
        if s.endswith('%'):
            try:
                s = str(float(s[:-1]) / 100.0)
            except ValueError:
                pass
        try:
            s = f"{float(s):.4f}"
        except ValueError:
            s = ' '.join(s.split())
        return s

class ExactMatch(_FinQANormalizationMixin):
    name = "ExactMatch"

    @staticmethod
    def evaluate(answer: list[str], correct_answer: list[str]) -> float:
        if len(answer) != len(correct_answer):
            raise ValueError("Generated Answer and Ground Truth list must have the same length.")
        if not answer:
            return 0.0

        exact_match_total = 0
        for pred, ref in zip(answer, correct_answer):
            if ExactMatch._normalize_answer(pred) == ExactMatch._normalize_answer(ref):
                exact_match_total += 1
        
        return exact_match_total / len(answer)

class F1Score(_FinQANormalizationMixin):
    name = "F1Score"

    @staticmethod
    def evaluate(answer: list[str], correct_answer: list[str]) -> float:
        if len(answer) != len(correct_answer):
            raise ValueError("Generated Answer and Ground Truth must have the same length.")
        if not answer:
            return 0.0
            
        f1_total = 0.0
        for pred, ref in zip(answer, correct_answer):
            normalized_pred = F1Score._normalize_answer(pred)
            normalized_ref = F1Score._normalize_answer(ref)
            
            pred_tokens = normalized_pred.split()
            ref_tokens = normalized_ref.split()

            common = Counter(pred_tokens) & Counter(ref_tokens)
            num_same = sum(common.values())

            if num_same == 0:
                continue

            precision = 1.0 * num_same / len(pred_tokens)
            recall = 1.0 * num_same / len(ref_tokens)
            f1 = (2 * precision * recall) / (precision + recall)
            f1_total += f1

        return f1_total / len(answer)