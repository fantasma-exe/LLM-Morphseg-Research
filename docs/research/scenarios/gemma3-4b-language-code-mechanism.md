# Language-code mechanism in Gemma3-4B

Status: numerical findings verified against the corrected run's copied JSON artifacts on 2026-12-27. The earlier Gemma run is excluded.

## Question, run, and method

Does the corrected Gemma3-4B model use the language code to select tags and boundaries, and does the Qwen pattern recur in a different model family? This analysis uses `2026-12-25/14-09-29_multilang-18-root`, whose full-test Macro Word Accuracy is 71.13% (see [model comparison](qwen3-4b-vs-gemma3-4b.md)). All paths below are under `cluster_results/LLM-Morphseg-Research/outputs/<run-id>/interp/`.

`behavioral_audit.json` covers 23 directed language-code swaps. `counterfactual_pairs.json` contains 1,858 aligned pairs. `patching_results.json` analyzes 64 `tag_switch` and 58 `boundary_same` examples; `ablation_results.json` tests 100 selected pairs per counterfactual condition and 100 native examples for each of ten languages. `base_vs_lora.json` compares code-token attention and LoRA weight summaries before and after fine-tuning. The pipeline is implemented in `analyzers/run_interp_pipeline.py` and `analyzers/interp_utils.py`.

## Observations

- The highest `tag_switch` patching scores are L24H00 (0.370), L17H07 (0.263), and L24H01 (0.204). The highest `boundary_same` scores are L00H05 (0.288), L24H00 (0.274), L01H03 (0.242), and L17H07 (0.217). Thus L24H00 and L17H07 contribute to both rankings. On the selected patching examples, the top three tag heads recover a reported 0.850 normalized score with 98.4% flips; the top five boundary heads recover 0.880 with 98.3% flips.
- The automatic selector chose `tag_core` = {L24H00, L17H07, L24H01} and `bnd_core` = {L00H05, L01H03}. The selector **explicitly excludes** tag heads from the boundary set, so disjoint selected sets do not show natural functional disjointness.

| Mean-ablation condition | ROOT/STEM switch on tag pairs | Boundary change on same-tagset pairs | Native Word Accuracy, ten-language sample |
| --- | ---: | ---: | ---: |
| Baseline | 100% | 97% | 71.50% |
| `tag_core` | 13% | 51% | 39.20% |
| `bnd_core` | 98% | 58% | 68.30% |
| `full_circuit` | 14% | 29% | 40.10% |
| Layer-matched random five-head control, three-seed mean | 100% | 93.33% | 71.27% |

- On the native 100-word samples, `full_circuit` ablation yields incorrect ROOT/STEM tagging in 96% of `pol`, 90% of `ces`, 100% of `hrv`, and 99% of `slv`; it remains 0% for `sah`, `xal`, and `evn`. Unlike Qwen, `slv` follows the other Latin-STEM languages here. This is evidence of model-specific variation, not proof of an orthographic mechanism.
- Code-token attention increases after fine-tuning for selected heads: for example, `tag_switch` L24H00 `last_to_lang` rises from 0.024 to 0.357 and L17H07 from 0.017 to 0.529. Attention is supporting evidence, not a causal test by itself.

## Interpretation and limits

The language-code intervention has a strong effect on the selected examples, and the targeted ablations matter substantially more than layer-matched random heads. The ablation is only partly task-selective: `tag_core` also reduces boundary changes from 97% to 51%, while `bnd_core` has little effect on ROOT/STEM switching. Do not describe the selected groups as exclusively "tag heads" and "boundary heads".

The counterfactual audit includes highly uneven valid-reconstruction rates: only 4.5% for `rus→ces`, versus 97.5% for `eng→ces`. Patching and ablation condition on selected aligned examples, so their percentages do not estimate behavior across all words or code swaps. The reported native Word Accuracy is on 1,000 sampled words, not the full 95,309-example test set. Head selection and intervention are not documented as independent held-out stages. Generalization to other examples, code lengths, and language pairs remains open.
