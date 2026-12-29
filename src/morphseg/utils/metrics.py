import unicodedata

import numpy as np


class MorphemeMetrics:
    def __init__(self, allowed_types: set[str] | None = None):
        self.allowed_types = allowed_types or {
            "ROOT",
            "PREF",
            "SUFF",
            "END",
            "LINK",
            "POST",
            "HYPN",
        }

    @staticmethod
    def _parse_to_spans(segmentation: str) -> tuple[list[tuple[int, int, str]], str, bool]:
        spans = []
        current_idx = 0
        morphemes = []
        valid_format = True

        for part in segmentation.split("/"):
            morpheme, separator, tag = part.rpartition(":")
            if not separator:
                valid_format = False
                continue

            if not morpheme or not tag.strip():
                valid_format = False
            start = current_idx
            end = current_idx + len(morpheme)
            spans.append((start, end, tag))
            current_idx = end
            morphemes.append(morpheme)

        return spans, "".join(morphemes), valid_format

    @classmethod
    def is_valid_segmentation(cls, segmentation: str, word: str) -> bool:
        """Check the output format and whether its spans index the NFC word."""
        _, reconstructed, valid_format = cls._parse_to_spans(
            unicodedata.normalize("NFC", segmentation)
        )
        return valid_format and reconstructed == unicodedata.normalize("NFC", word)

    def compute(
        self, preds: list[str], targets: list[str], words: list[str]
    ) -> dict[str, float]:
        preds = [unicodedata.normalize("NFC", pred) for pred in preds]
        targets = [unicodedata.normalize("NFC", target) for target in targets]
        words = [unicodedata.normalize("NFC", word) for word in words]

        stats = {m_type: [0, 0, 0] for m_type in self.allowed_types}
        stats["_all_"] = [0, 0, 0]
        stats["_unlabeled_"] = [0, 0, 0]

        total_word_acc = 0
        total_unlabeled_word_acc = 0
        total_char_acc = 0.0
        format_error_count = 0
        hallucinations_count = 0

        for pred, target, word in zip(preds, targets, words, strict=True):
            p_spans, reconstructed, valid_format = self._parse_to_spans(pred)
            t_spans, _, _ = self._parse_to_spans(target)

            # Offsets must index the NFC word. Normalizing across predicted
            # morpheme boundaries here could change those offsets.
            reconstructs = reconstructed == word
            format_error_count += not valid_format
            hallucinations_count += not reconstructs
            valid_prediction = valid_format and reconstructs

            if valid_prediction:
                total_word_acc += pred == target
                p_bounds = [(start, end) for start, end, _ in p_spans]
                t_bounds = [(start, end) for start, end, _ in t_spans]
                total_unlabeled_word_acc += p_bounds == t_bounds
                if word:
                    total_char_acc += self._calculate_char_accuracy(
                        p_spans, t_spans, len(word)
                    )

            self._update_span_stats(p_spans, t_spans, stats, match=valid_prediction)

        results: dict[str, float] = {}
        for m_type, (tp, fp, fn) in stats.items():
            p, r, f1 = self._calculate_f1_from_counts(tp, fp, fn)
            if m_type == "_all_":
                results["morpheme_f1_full"] = f1
                results["morpheme_precision_full"] = p
                results["morpheme_recall_full"] = r
            elif m_type == "_unlabeled_":
                results["unlabeled_f1"] = f1
                results["unlabeled_precision"] = p
                results["unlabeled_recall"] = r
            else:
                results[f"morpheme_f1_{m_type.lower()}"] = f1

        n = len(words) if words else 1
        results.update(
            {
                "word_accuracy": total_word_acc / n,
                "unlabeled_word_accuracy": total_unlabeled_word_acc / n,
                "char_level_accuracy": total_char_acc / n,
                "format_error_rate": format_error_count / n,
                "hallucination_rate": hallucinations_count / n,
            }
        )

        return results

    def _update_span_stats(self, p_spans, t_spans, stats, *, match: bool):
        p_set = set(p_spans)
        t_set = set(t_spans)
        # Keep predicted and gold spans in the denominators for invalid answers.
        matched = p_set & t_set if match else set()

        stats["_all_"][0] += len(matched)
        stats["_all_"][1] += len(p_set) - len(matched)
        stats["_all_"][2] += len(t_set) - len(matched)

        p_unlab = {(s, e) for s, e, _ in p_spans}
        t_unlab = {(s, e) for s, e, _ in t_spans}
        matched_unlab = len(p_unlab & t_unlab) if match else 0
        stats["_unlabeled_"][0] += matched_unlab
        stats["_unlabeled_"][1] += len(p_unlab) - matched_unlab
        stats["_unlabeled_"][2] += len(t_unlab) - matched_unlab

        for m_type in self.allowed_types:
            matched_tag = sum(tag == m_type for _, _, tag in matched)
            stats[m_type][0] += matched_tag
            stats[m_type][1] += sum(tag == m_type for _, _, tag in p_set) - matched_tag
            stats[m_type][2] += sum(tag == m_type for _, _, tag in t_set) - matched_tag

    def _calculate_char_accuracy(self, p_spans, t_spans, length):
        p_mask = np.full(length, -1, dtype=int)
        t_mask = np.full(length, -2, dtype=int)

        tag_to_id = {tag: i for i, tag in enumerate(sorted(self.allowed_types))}

        for s, e, t in p_spans:
            if t in tag_to_id:
                p_mask[max(0, s) : min(length, e)] = tag_to_id[t]
        for s, e, t in t_spans:
            if t in tag_to_id:
                t_mask[max(0, s) : min(length, e)] = tag_to_id[t]

        return float(np.mean(p_mask == t_mask))

    def _calculate_f1_from_counts(self, tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        return p, r, f1
