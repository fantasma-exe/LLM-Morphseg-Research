# Language-code mechanism in Qwen3-4B

Status: numerical findings verified against copied JSON artifacts on 2026-12-27. The interpretation is limited to the selected counterfactuals and native-language samples.

## Question, run, and method

Does changing only the language code alter the segmentation, and which model components mediate that change? This analysis uses the three-epoch Qwen3-4B multi18 run `2026-12-16/19-28-38_multilang-18-root` (see [baseline](qwen3-4b-multi18-baseline.md)). All paths below are under `cluster_results/LLM-Morphseg-Research/outputs/<run-id>/interp/`.

`counterfactual_pairs_4b.json` contains 1,343 aligned code-swap pairs. `patching_4b/patching_results_4b.json` reports activation patching on 63 `tag_switch` and 62 `boundary_same` examples. `tag_switch` selects a change in ROOT/STEM tags without a boundary change; `boundary_same` selects a boundary change within the same tagset. `ablation_4b/ablation_results_4b.json` tests generation on 100 selected pairs for each condition and a separate native sample from seven languages. `closeout_4b/mech_closeout_4b.json` adds Base-versus-LoRA attention/weight summaries and native ablation samples from seven STEM languages plus three ROOT controls. The analysis scripts are `analyzers/run_patching.py`, `analyzers/run_ablation.py`, and `analyzers/run_mech_closeout.py`.

## Observations

- Patching ranks L24H25 and L24H26 highest for `tag_switch` (`score_all` 0.423 and 0.419). For `boundary_same`, L24H27, L04H01, and L23H08 rank highest (0.231, 0.217, 0.175). Patching the top three heads recovers a reported 0.889 normalized score and 95.2% output flips on the selected tag examples; the corresponding boundary figures are 0.581 and 64.5%.
- The ablation script tests a fixed `tag_core_2` = {L24H25, L24H26}, `bnd_core_4` = {L24H27, L04H01, L23H08, L01H03}, and their union. Values below are rates on the **selected counterfactual samples**, not full-test metrics.

| Mean-ablation condition | ROOT/STEM switch on tag pairs | Boundary change on same-tagset pairs | Native Word Accuracy, seven-language sample |
| --- | ---: | ---: | ---: |
| Baseline | 100% | 99% | 72.57% |
| `tag_core_2` | 28% | 85% | 64.57% |
| `bnd_core_4` | 99% | 46% | 73.43% |
| `full_circuit_6` | 0% | 42% | 53.14% |
| Layer-matched random six-head control, three-seed mean | 99.67% | 93.33% | 72.95% |

- In the separate closeout native sample (100 words per language), ablating all six heads drives incorrect ROOT/STEM tagging to 96% for `pol`, 95% for `ces`, and 96% for `hrv`, while unlabeled Word Accuracy remains 67%, 66%, and 63%. `slv` is an exception: 0% incorrect ROOT/STEM tagging, but Word Accuracy falls from 55% to 49%. `sah`, `xal`, and `evn` also retain 0% incorrect ROOT/STEM tagging. These differences suggest that code dependence varies by language and other available cues.
- Base-versus-LoRA measurements show increased attention to the language-code token after fine-tuning. For example, L24H25 and L24H26 `last_to_lang` on `tag_switch` rise from 0.034/0.054 to 0.516/0.621; L24H27 on `boundary_same` rises from 0.144 to 0.395. These attention changes support the intervention results but do not by themselves establish a head's causal role or origin.

## Interpretation and limits

The selected heads have a substantial intervention effect beyond the layer-matched random controls. `bnd_core_4` is relatively selective for boundary changes, but `tag_core_2` also reduces boundary changes from 99% to 85%; the split is not a perfect double dissociation. The Latin/Cyrillic contrast and the Slovenian exception rule out a universal claim that these heads alone determine the tagset for every language. An orthographic or lexical fallback is a plausible explanation, not established by this experiment.

Heads were chosen from the same analysis program, and no independent held-out head-selection test is recorded. Patching scores are normalized logit-gap interventions on dozens of selected pairs; ablation rates come from selected 100-pair samples. The closeout's Base-versus-LoRA attention and LoRA-norm data cannot prove that a head was "created" or "recruited" from the pretrained model. A future report should test generalization to new counterfactual words and languages before making a circuit-wide claim.
