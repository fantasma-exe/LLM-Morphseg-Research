# Language-code effect on Qwen3-4B multi18

**Status** — The owner reports that the job was submitted to Slurm. Artifact collection and analysis are pending.

## Research question

Does an explicit language code in the inference prompt improve root-disjoint morphological segmentation? Does that effect change after supervised fine-tuning (SFT) with or without an explicit code? Measure exact segmentation and boundaries without tags to see where any change occurs. The earlier [multi18 baseline](qwen3-4b-multi18-baseline.md) and [language-code mechanism study](qwen3-4b-language-code-mechanism.md) provide historical context.

## Protocol

The [Slurm launcher](../../../scripts/run/multi18_language_code.sh) runs two Qwen3-4B LoRA trainings and six evaluations in one job. The prompts differ only by the `Language: {lang}` line. Both SFT runs use the same model and root-disjoint `multi18-roots/1` split, three epochs, and temperature sampling with alpha 0.5, replacement, and seed 42. Each epoch draws as many samples as there are rows in the training split. Validation and test score the first greedy generation with Unicode NFC normalization and the current scorer.

| Weights | Test prompt with code | Test prompt without code |
| --- | --- | --- |
| Base Qwen3-4B | `test/base/with_code/` | `test/base/without_code/` |
| SFT with code | `test/sft_with_code/with_code/` | `test/sft_with_code/without_code/` |
| SFT without code | `test/sft_without_code/with_code/` | `test/sft_without_code/without_code/` |

Each SFT row uses one checkpoint selected by greedy validation macro word accuracy. Training directories are `train/with_code/` and `train/without_code/`. The two prompts in each test row evaluate the same weights on the same examples.

## Implementation and artifacts

The launcher and scorer are in `main` at commits `9279833` and `efaf7de`. Local checks covered composition of all eight Hydra configurations, checkpoint routing with dummy checkpoints, and matched sampler draws on synthetic labels.

| Run reference | Value |
| --- | --- |
| Slurm job ID | Capture from the submission record or job log. |
| Cluster run directory | Capture the path printed by the launcher. It follows `outputs/<date>/<time>_multi18-language-code_<job_id>/` under the project root. |
| Local artifact directory | Record the path under `cluster_results/` after pulling the run. |

## Analysis after pulling the run

1. Verify both training stages and all six evaluations in their `run_info.json` files. Use each stage's `.hydra/config.yaml` and the train logs to check the prompt, split, sampler, and decoding settings. Verify that each SFT test pair used the same selected checkpoint and that the base pair used base weights.
2. Verify that all six evaluations cover the same test examples across all 18 languages. Compare language, word, and reference while preserving duplicate rows. Use the prediction files and per-language counts to identify partial or mismatched outputs.
3. Report macro and per-language exact word accuracy (`word_accuracy`), unlabeled word accuracy, labeled and unlabeled morpheme F1, format errors, and reconstruction failures. For each set of weights, compute the percentage-point difference between the prompts with and without code. Then compare the two SFT differences and check how much the exact and unlabeled metrics move together.
4. Record the six-cell results, run references, main observations, and limitations here. The matrix estimates code effects with one training seed and a fixed sampler. The historical baselines used retry generation and the earlier scorer. A controlled sampler comparison and held-out code swaps are separate scenarios.
