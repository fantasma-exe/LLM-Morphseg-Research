from __future__ import annotations

import logging
from collections import Counter

import torch
from torch.utils.data import WeightedRandomSampler

logger = logging.getLogger(__name__)


class TemperatureLanguageSampler(WeightedRandomSampler):
    """Температурный сэмплер по языкам: P(lang_i) proportional to N_i^alpha."""

    def __init__(
        self,
        langs: list[str],
        alpha: float = 0.5,
        num_samples: int | None = None,
        replacement: bool = True,
        seed: int | None = None,
    ) -> None:
        if not langs:
            raise ValueError("TemperatureLanguageSampler: langs list is empty.")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")

        counts = Counter(langs)
        lang_weights = {lang: float(n) ** (alpha - 1.0) for lang, n in counts.items()}
        sample_weights = torch.tensor(
            [lang_weights[lang] for lang in langs],
            dtype=torch.double,
        )

        effective_num_samples = (
            int(num_samples) if num_samples is not None else len(langs)
        )

        generator = None
        if seed is not None:
            generator = torch.Generator()
            generator.manual_seed(int(seed))

        total_lang_mass = sum(float(n) ** alpha for n in counts.values())
        dist_str = ", ".join(
            f"{lang}: {100.0 * (float(n) ** alpha) / total_lang_mass:.1f}%"
            for lang, n in sorted(counts.items())
        )
        logger.info(
            "[SAMPLER] TemperatureLanguageSampler(alpha=%.2f, num_samples=%d, langs=%d): %s",
            alpha,
            effective_num_samples,
            len(counts),
            dist_str,
        )

        super().__init__(
            weights=sample_weights,  # type: ignore
            num_samples=effective_num_samples,
            replacement=replacement,
            generator=generator,
        )
