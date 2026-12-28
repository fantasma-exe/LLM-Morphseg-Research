# Qwen3-4B baseline on 18 languages

Status: results verified against the copied run artifacts on 2026-12-27. Claims about why a language improves or degrades remain hypotheses.

## Question and setup

Can one LoRA-tuned Qwen3-4B produce tagged morphological segmentations across 18 languages on a root-disjoint OOV split? The prompt includes a language code and the word with characters spaced out. Qwen3-4B was used for this multi18 baseline because, according to the project owner, Qwen3-32B did not fit the available cluster memory for this setup. This is distinct from earlier quantitative work with Qwen3-32B.

The two relevant runs use the configured `data/private/multi18-roots/1/{train_sub,val,test}.txt` paths, LoRA `r=16`, `alpha=32`, and learning rate `1e-4`. Their exact parameters are in `train/.hydra/config.yaml` and `test/.hydra/config.yaml`. Both test outputs contain 95,309 examples across 18 languages. Paths below are relative to `cluster_results/LLM-Morphseg-Research/outputs/`, which is not tracked by Git.

| Run ID | Configured epochs / logic | Test Macro Word Accuracy | Test Macro Morpheme F1 | Test Macro Hallucination Rate |
| --- | --- | ---: | ---: | ---: |
| `2026-12-16/19-28-38_multilang-18-root` | 3 / `v1_chatml` | 72.83% | 78.23% | 0.49% |
| `2026-12-21/21-42-31_multilang-18-root` | 6 / `v2_nfc` | 71.60% | 77.20% | 0.34% |

Source: each run's `run_info.json`, `train/.hydra/config.yaml`, `test/.hydra/config.yaml`, and per-language `test/test_*_full.json`. The three-epoch run is the primary baseline; the six-epoch run probes training duration. The [six-epoch validation curves](../../../plots/train_6ep_nfc/05_per_lang_curves.png) are supplementary evidence for per-language trajectories.

## Observations

- The three-epoch run reaches 96.38% Word Accuracy on `hin`, 82.60% on `hrv`, 82.15% on `eng`, and 80.68% on `rus`; `slv` (55.52%), `pol` (61.75%), and `ces` (63.06%) are substantially lower. Macro averaging gives each language equal weight even though test sizes range from 91 examples for `dan` to 14,906 for `pol`.
- The six-epoch run has a 1.23 percentage point lower observed Macro Word Accuracy than the three-epoch run. Its validation curves peak at different epochs: `hin` and `eng` peak early, while `swe`, `sah`, and `slv` continue improving late. The runs also changed `logic_version`; the test-metric difference is not an isolated estimate of the effect of extra epochs.
- **Runtime sampler finding:** both train logs say `[SAMPLER] None`. The Hydra override `+datamodule/train_sampler_cfg=temperature` appears as a top-level key in the saved config, while `MorphologyDataModule` consumes `datamodule.train_sampler`. Therefore `TemperatureLanguageSampler` was not active in these runs. The distribution inside `train_sub.txt` has not been audited locally.

## Interpretation and limits

The run demonstrates usable multilingual performance with a language code, but it does not measure the code's net benefit: no otherwise matched no-code training baseline is available. Different language learning curves make a uniform epoch count a questionable optimization target. Unequal dataset sizes or exposure may contribute, but the available runs do not isolate that cause. The sampler finding also means these scores must not be attributed to temperature sampling.

For follow-up, first repair and verify the Hydra sampler override if temperature sampling is part of the intended protocol. Then compare schedules and per-language exposure with the same code, normalization, evaluation settings, and data snapshot.
