"""Collect the full held-out code-swap audit and its patching candidates."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from functools import cache
from os.path import commonprefix
from pathlib import Path
from random import Random
from typing import Any

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from transformers import AutoTokenizer, PreTrainedTokenizerBase, set_seed

from morphseg.stage import require_finished_stage
from morphseg.utils import MorphemeMetrics, parse_txt_line


RUN_DIR = Path("outputs/2026-12-31/18-21-42_multi18-language-code_140809")
LANGUAGE_PAIRS = (("rus", "bel"), ("ces", "pol"), ("eng", "fra"), ("hin", "mar"))
VARIANTS = ("native", "swap", "neutral", "omitted")
NEUTRAL_VALUES = ("unknown", "unspecified", "neutral", "other", "n/a")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


@dataclass(frozen=True)
class Segmentation:
    text: str
    spans: list[tuple[int, int, str]]
    valid_format: bool
    reconstructs: bool

    @classmethod
    def parse(cls, text: str, word: str) -> Segmentation:
        text = nfc(text)
        spans, reconstructed, valid_format = MorphemeMetrics._parse_to_spans(text)
        return cls(text, spans, valid_format, reconstructed == word)

    @property
    def valid(self) -> bool:
        return self.valid_format and self.reconstructs

    @property
    def bounds(self) -> list[tuple[int, int]]:
        return [(start, end) for start, end, _ in self.spans]

    @property
    def tags(self) -> dict[tuple[int, int], str]:
        return {(start, end): tag for start, end, tag in self.spans}


def load_protocol(run_dir: Path) -> tuple[DictConfig, DictConfig, dict[str, str | None]]:
    base_dir = run_dir / "test" / "base"
    native = OmegaConf.load(base_dir / "with_code" / ".hydra" / "config.yaml")
    omitted = OmegaConf.load(base_dir / "without_code" / ".hydra" / "config.yaml")
    native_prompt = native.datamodule.prompt
    if (
        native_prompt.user.count("{lang}") != 1
        or native_prompt.user.removeprefix("Language: {lang}\n") != omitted.datamodule.prompt.user
        or native_prompt.system != omitted.datamodule.prompt.system
        or native_prompt.get("few_shot")
        or omitted.datamodule.prompt.get("few_shot")
    ):
        raise ValueError("Expected the stored zero-shot prompts to differ only by the language line.")
    if (
        native.model.generation.base.do_sample
        or native.model.generation.base.num_beams != 1
        or native.model.generation.max_retries != 0
    ):
        raise ValueError("Expected single-pass greedy decoding in the saved test config.")

    checkpoints = {"base": None}
    for condition in ("with_code", "without_code"):
        training = read_json(run_dir / "train" / condition / "run_info.json")
        stage = require_finished_stage(training, "sft")
        if not stage.get("best_ckpt"):
            raise ValueError(f"No best SFT checkpoint recorded for {condition}")
        checkpoints[f"sft_{condition}"] = stage["best_ckpt"]
    for weights, checkpoint in checkpoints.items():
        for prompt in ("with_code", "without_code"):
            path = run_dir / "test" / weights / prompt / "run_info.json"
            info = read_json(path)
            test = info["test"]
            if (
                str(info["experiment_id"]) != str(native.experiment.id)
                or test["status"] != "finished"
                or test["ckpt_path"] != checkpoint
            ):
                raise ValueError(f"Run ID, test status, or checkpoint mismatch in {path}")
    return native, omitted, checkpoints


def load_references(test_path: Path, saved_test_dir: Path) -> tuple[dict, dict, dict, dict]:
    """Recover literal codes and row numbers, and verify the saved test snapshot."""
    languages = {language for pair in LANGUAGE_PAIRS for language in pair}
    rows = {language: defaultdict(lambda: defaultdict(list)) for language in languages}
    codes = defaultdict(set)
    with test_path.open(encoding="utf-8") as test_file:
        for line_number, raw in enumerate(test_file, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            raw_code, word, reference = parse_txt_line(line)
            language = raw_code.split("[")[-1].rstrip("]")
            if language in languages:
                codes[language].add(raw_code)
                rows[language][nfc(word.strip())][nfc(reference.strip())].append(line_number)

    references, literal_codes, inventories, coverage = {}, {}, {}, {}
    for language in sorted(languages):
        if len(codes[language]) != 1:
            raise ValueError(
                f"Expected one literal test code for {language}, got {sorted(codes[language])}"
            )
        literal_codes[language] = next(iter(codes[language]))
        saved_path = saved_test_dir / f"test_{language}_ep000_full.json"
        saved = read_json(saved_path)
        original_rows = Counter(
            {
                (word, target): len(line_numbers)
                for word, targets in rows[language].items()
                for target, line_numbers in targets.items()
            }
        )
        saved_rows = Counter((nfc(row["word"]), nfc(row["target"])) for row in saved["examples"])
        if original_rows != saved_rows or saved["n_total"] != saved_rows.total():
            raise ValueError(f"{test_path} and {saved_path} differ for {language}")

        eligible, excluded, tags = {}, Counter(), set()
        for word, targets in rows[language].items():
            if len(targets) != 1:
                excluded["ambiguous_reference"] += 1
                continue
            target, line_numbers = next(iter(targets.items()))
            parsed = Segmentation.parse(target, word)
            if not parsed.valid:
                excluded["invalid_reference"] += 1
                continue
            eligible[word] = {"target": target, "test_lines": line_numbers}
            tags.update(parsed.tags.values())
        references[language] = eligible
        inventories[language] = sorted(tags)
        coverage[language] = {
            "test_rows": saved_rows.total(),
            "distinct_spellings": len(rows[language]),
            "eligible_spellings": len(eligible),
            "exclusions": dict(excluded),
        }
    return references, literal_codes, inventories, coverage


def sample_words(references: dict, limit: int, rng: Random) -> list[str]:
    # Proportional quotas preserve the test mix while making the draw reproducible.
    strata = defaultdict(list)
    for word, reference in sorted(references.items()):
        length_band = 0 if len(word) <= 5 else 1 if len(word) <= 10 else 2
        strata[(length_band, "/" in reference["target"])].append(word)
    population = len(references)
    count = min(population, limit)
    if count == 0:
        return []
    quotas = {}
    remainders = []
    for stratum, words in strata.items():
        quota, remainder = divmod(count * len(words), population)
        quotas[stratum] = quota
        remainders.append((-remainder, stratum))
    for _, stratum in sorted(remainders)[: count - sum(quotas.values())]:
        quotas[stratum] += 1
    return sorted(
        word for stratum, words in strata.items() for word in rng.sample(words, quotas[stratum])
    )


def build_manifest(references: dict, limit: int, seed: int) -> list[dict]:
    rng = Random(seed)
    examples = []
    for first, second in LANGUAGE_PAIRS:
        shared = sorted(references[first].keys() & references[second].keys())
        for source, other in ((first, second), (second, first)):
            ordinary = sample_words(references[source], limit, rng)
            for sample_set, words in (("ordinary", ordinary), ("two_references", shared)):
                for word in words:
                    examples.append(
                        {
                            "id": len(examples),
                            "sample_set": sample_set,
                            "pair": f"{source}->{other}",
                            "src_lang": source,
                            "dst_lang": other,
                            "word": word,
                            "source_reference": references[source][word],
                            "other_reference": (
                                references[other][word] if sample_set == "two_references" else None
                            ),
                        }
                    )

    # The text split has line numbers and references, but no root identifiers.
    words = sorted({example["word"] for example in examples})
    Random(seed).shuffle(words)
    discovery = set(words[: (len(words) + 1) // 2])
    for example in examples:
        example["split"] = "discovery" if example["word"] in discovery else "confirmation"
    return examples


@dataclass(frozen=True)
class Prompt:
    value: str | None
    text: str
    ids: list[int]
    code_positions: list[int]


def prepare_prompts(
    tokenizer: PreTrainedTokenizerBase,
    native_cfg: DictConfig,
    omitted_cfg: DictConfig,
    examples: list[dict],
    literal_codes: dict[str, str],
) -> list[dict[str, Prompt]]:
    marker = "__MORPHSEG_LANGUAGE_VALUE__"

    def render(cfg: DictConfig, word: str, value: str) -> str:
        messages = [{"role": "system", "content": cfg.system}] if cfg.system else []
        messages.append({
            "role": "user",
            "content": cfg.user.format(word=word, spaced_word=" ".join(word), lang=value),
        })
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    @cache
    def code_context(word: str) -> tuple[str, str]:
        rendered = render(native_cfg, word, marker)
        if rendered.count(marker) != 1:
            raise ValueError(f"Expected one code slot in the rendered prompt for {word!r}")
        left, right = rendered.split(marker)
        return left, right

    @cache
    def encode(word: str, value: str | None) -> Prompt:
        if value is None:
            text = render(omitted_cfg, word, "")
            encoded = tokenizer(text, add_special_tokens=False)
            return Prompt(value, text, encoded.input_ids, [])
        left, right = code_context(word)
        text = render(native_cfg, word, value)
        if text != left + value + right:
            raise ValueError(
                f"Language substitution changed the prompt outside the code slot for {word!r}"
            )
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        start, end = len(left), len(left) + len(value)
        positions = [
            index
            for index, (begin, finish) in enumerate(encoded.offset_mapping)
            if begin < end and finish > start and finish > begin
        ]
        return Prompt(value, text, encoded.input_ids, positions)

    cases = []
    for example in examples:
        word = example["word"]
        native = encode(word, literal_codes[example["src_lang"]])
        swap = encode(word, literal_codes[example["dst_lang"]])
        neutral_values = (
            [f"[{value}]" for value in NEUTRAL_VALUES]
            if native.value.startswith("[") and native.value.endswith("]")
            else NEUTRAL_VALUES
        )
        neutral = min(
            (encode(word, value) for value in neutral_values),
            key=lambda prompt: (
                abs(len(prompt.ids) - len(native.ids)),
                abs(len(prompt.ids) - len(swap.ids)),
            ),
        )
        cases.append({"native": native, "swap": swap, "neutral": neutral, "omitted": encode(word, None)})
    return cases


def first_line(text: str) -> str:
    return nfc(text.split("\n", 1)[0].strip())


@torch.inference_mode()
def generate_answers(
    module, tokenizer: PreTrainedTokenizerBase, cases: list[dict], batch_size: int
) -> dict:
    prompts = dict.fromkeys(tuple(prompt.ids) for case in cases for prompt in case.values())
    keys = sorted(prompts, key=len)
    tokenizer.padding_side = "left"
    generation_kwargs = module._build_gen_kwargs("base")
    eos = generation_kwargs["eos_token_id"]
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [])
    stop_ids.add(tokenizer.pad_token_id)
    answers = {}
    for start in range(0, len(keys), batch_size):
        batch_keys = keys[start : start + batch_size]
        batch = tokenizer.pad(
            {"input_ids": [list(ids) for ids in batch_keys]}, padding=True, return_tensors="pt"
        ).to(module.device)
        outputs = module._generate_forward(
            batch.input_ids, batch.attention_mask, generation_kwargs
        ).cpu()
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        for key, raw, tokens in zip(batch_keys, decoded, outputs.tolist(), strict=True):
            end = next((i for i, token in enumerate(tokens) if token in stop_ids), len(tokens))
            answers[key] = {"raw": raw, "generated_ids": tokens[:end]}
    return answers


def compare(native: Segmentation, other: Segmentation) -> dict:
    if not native.valid or not other.valid:
        return {"outcome": "invalid"}
    native_tags, other_tags = native.tags, other.tags
    tag_changes = [
        (start, end, native_tags[start, end], other_tags[start, end])
        for start, end in sorted(native_tags.keys() & other_tags.keys())
        if native_tags[start, end] != other_tags[start, end]
    ]
    if native.bounds != other.bounds:
        outcome = "boundary_change"
    elif tag_changes:
        outcome = "tag_only"
    else:
        outcome = "identical"
    return {"outcome": outcome, "tag_changes_on_shared_spans": tag_changes}


def match_reference(answer: Segmentation, target: Segmentation) -> dict[str, bool]:
    return {
        "exact": answer.valid and answer.text == target.text,
        "unlabeled": answer.valid and answer.bounds == target.bounds,
    }


def directional_match(answer: Any, own: Any, other: Any) -> str:
    if answer == own:
        return "both" if own == other else "own"
    return "other" if answer == other else "neither"


def shared_spellings_result(predictions: dict, source: Segmentation, other: Segmentation) -> dict:
    result = {
        "distinct": {"exact": source.text != other.text, "unlabeled": source.bounds != other.bounds}
    }
    for variant, own, alternative in (("native", source, other), ("swap", other, source)):
        answer = predictions[variant]
        result[variant] = {
            "exact": directional_match(
                answer.text if answer.valid else None, own.text, alternative.text
            ),
            "unlabeled": directional_match(
                answer.bounds if answer.valid else None, own.bounds, alternative.bounds
            ),
        }
    source_tags, other_tags = source.tags, other.tags
    shared_spans = [
        span for span in sorted(source_tags.keys() & other_tags.keys())
        if source_tags[span] != other_tags[span]
    ]
    native_tags = predictions["native"].tags if predictions["native"].valid else {}
    swap_tags = predictions["swap"].tags if predictions["swap"].valid else {}
    result["tag_contrasts"] = [
        {
            "span": span,
            "native": directional_match(native_tags.get(span), source_tags[span], other_tags[span]),
            "swap": directional_match(swap_tags.get(span), other_tags[span], source_tags[span]),
        }
        for span in shared_spans
    ]
    return result


def patching_candidate(
    tokenizer: PreTrainedTokenizerBase, row: dict, cases: dict[str, Prompt]
) -> tuple[str, dict | None]:
    outcome = row["contrasts"]["swap"]["outcome"]
    if outcome not in ("boundary_change", "tag_only"):
        return outcome, None
    native, swap = cases["native"], cases["swap"]
    if len(native.ids) != len(swap.ids) or native.code_positions != swap.code_positions:
        return "unaligned_prompts", None
    differences = [
        i for i, (left, right) in enumerate(zip(native.ids, swap.ids, strict=True)) if left != right
    ]
    if not differences or not set(differences).issubset(native.code_positions):
        return "no_isolated_code_tokens", None

    clean, corrupt = row["answers"]["native"], row["answers"]["swap"]
    clean_parts = clean["segmentation"]["text"].split("/")
    corrupt_parts = corrupt["segmentation"]["text"].split("/")
    left, right = next((left, right) for left, right in zip(clean_parts, corrupt_parts) if left != right)
    if outcome == "boundary_change" and left.rpartition(":")[0] == right.rpartition(":")[0]:
        return "tag_precedes_boundary_change", None

    clean_ids, corrupt_ids = clean["generated_ids"], corrupt["generated_ids"]
    first_diff = next((i for i, (x, y) in enumerate(zip(clean_ids, corrupt_ids)) if x != y), None)
    if first_diff is None:
        return "no_divergent_content_token", None

    # A BPE difference can precede the first visible difference in segmentation.
    # Both candidate tokens must reach that difference in their respective answers.
    clean_text, corrupt_text = clean["segmentation"]["text"], corrupt["segmentation"]["text"]
    char_difference = len(commonprefix([clean_text, corrupt_text]))
    for token_ids, text in ((clean_ids, clean_text), (corrupt_ids, corrupt_text)):
        partial = first_line(tokenizer.decode(token_ids[: first_diff + 1], skip_special_tokens=True))
        if len(partial) <= char_difference or not text.startswith(partial):
            return "token_does_not_expose_decision", None

    benchmark = "tag" if outcome == "tag_only" else "boundary"
    direction = row.get("directional_match", {})
    target_metric = "unlabeled" if benchmark == "boundary" else "exact"
    follows_references = all(
        direction.get(variant, {}).get(target_metric) == "own" for variant in ("native", "swap")
    )
    return "eligible", {
        "example_id": row["id"],
        "sample_set": row["sample_set"],
        "split": row["split"],
        "pair": row["pair"],
        "src_lang": row["src_lang"],
        "dst_lang": row["dst_lang"],
        "word": row["word"],
        "benchmark": benchmark,
        "divergence_type": "tag_only" if benchmark == "tag" else "boundary_at_diff",
        "same_tag_inventory": row["same_tag_inventory"],
        "follows_references": follows_references,
        "tag_changes_on_shared_spans": row["contrasts"]["swap"]["tag_changes_on_shared_spans"],
        "clean_pred": clean_text,
        "corrupt_pred": corrupt_text,
        "clean_prompt_ids": native.ids,
        "corrupt_prompt_ids": swap.ids,
        "lang_diff_positions": differences,
        "prefix_ids": clean_ids[:first_diff],
        "clean_tok_id": clean_ids[first_diff],
        "corrupt_tok_id": corrupt_ids[first_diff],
        "clean_tok_str": tokenizer.decode([clean_ids[first_diff]]),
        "corrupt_tok_str": tokenizer.decode([corrupt_ids[first_diff]]),
    }


def audit_example(example: dict, cases: dict, generated: dict, inventories: dict) -> dict:
    word = example["word"]
    answers, predictions = {}, {}
    source = Segmentation.parse(example["source_reference"]["target"], word)
    for variant, prompt in cases.items():
        generated_answer = generated[tuple(prompt.ids)]
        prediction = Segmentation.parse(first_line(generated_answer["raw"]), word)
        answers[variant] = {
            "prompt": asdict(prompt),
            **generated_answer,
            "segmentation": asdict(prediction),
            "source_accuracy": match_reference(prediction, source),
        }
        predictions[variant] = prediction
    row = {
        **example,
        "same_tag_inventory": inventories[example["src_lang"]] == inventories[example["dst_lang"]],
        "answers": answers,
        "contrasts": {
            variant: compare(predictions["native"], predictions[variant]) for variant in VARIANTS[1:]
        },
    }
    if example["other_reference"] is not None:
        other = Segmentation.parse(example["other_reference"]["target"], word)
        row["directional_match"] = shared_spellings_result(predictions, source, other)
    return row


def rates(counts: dict, denominator: int) -> dict:
    return {
        "n": denominator,
        "counts": dict(counts),
        "rates": {key: value / denominator if denominator else None for key, value in counts.items()},
    }


def summarize(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["sample_set"], row["pair"]].append(row)

    summary = defaultdict(dict)
    for (sample_set, pair), group in groups.items():
        per_prompt, contrasts = {}, {}
        for variant in VARIANTS:
            answers = [row["answers"][variant] for row in group]
            counts = {
                "format_failure": sum(not answer["segmentation"]["valid_format"] for answer in answers),
                "reconstruction_failure": sum(
                    not answer["segmentation"]["reconstructs"] for answer in answers
                ),
                "exact_accuracy": sum(answer["source_accuracy"]["exact"] for answer in answers),
                "unlabeled_accuracy": sum(answer["source_accuracy"]["unlabeled"] for answer in answers),
            }
            per_prompt[variant] = rates(counts, len(group))
        for variant in VARIANTS[1:]:
            comparisons = [row["contrasts"][variant] for row in group]
            outcomes = Counter(comparison["outcome"] for comparison in comparisons)
            valid_outcomes = {key: outcomes[key] for key in ("identical", "tag_only", "boundary_change")}
            valid_outcomes["boundary_and_shared_tag_change"] = sum(
                comparison["outcome"] == "boundary_change"
                and bool(comparison["tag_changes_on_shared_spans"])
                for comparison in comparisons
            )
            transitions = {}
            for metric in ("exact", "unlabeled"):
                matches = [
                    (
                        row["answers"]["native"]["source_accuracy"][metric],
                        row["answers"][variant]["source_accuracy"][metric],
                    )
                    for row in group
                ]
                transitions[metric] = {
                    "correct_to_incorrect": matches.count((True, False)),
                    "incorrect_to_correct": matches.count((False, True)),
                }
            contrasts[variant] = {
                "all_pairs": rates({**valid_outcomes, "invalid": outcomes["invalid"]}, len(group)),
                "both_valid": rates(valid_outcomes, len(group) - outcomes["invalid"]),
                "accuracy_transitions": transitions,
            }
        result = {"per_prompt": per_prompt, "contrasts": contrasts}
        if sample_set == "two_references":
            directional = [row["directional_match"] for row in group]
            result["directional_match"] = {}
            for metric in ("exact", "unlabeled"):
                distinct = [item for item in directional if item["distinct"][metric]]
                same = [item for item in directional if not item["distinct"][metric]]
                result["directional_match"][metric] = {
                    "distinct_reference_pairs": len(distinct),
                    **{
                        variant: rates({
                            label: sum(item[variant][metric] == label for item in distinct)
                            for label in ("own", "other", "neither")
                        }, len(distinct))
                        for variant in ("native", "swap")
                    },
                    "joint_switch": rates({
                        "both_own": sum(
                            item["native"][metric] == item["swap"][metric] == "own"
                            for item in distinct
                        )
                    }, len(distinct)),
                    "same_reference_controls": rates({
                        variant: sum(item[variant][metric] == "both" for item in same)
                        for variant in ("native", "swap")
                    }, len(same)),
                }
            tag_contrasts = [span for item in directional for span in item["tag_contrasts"]]
            result["directional_match"]["tags_on_shared_spans"] = {
                variant: rates({
                    label: sum(span[variant] == label for span in tag_contrasts)
                    for label in ("own", "other", "neither")
                }, len(tag_contrasts))
                for variant in ("native", "swap")
            }
        summary[sample_set][pair] = result
    return dict(summary)


def order_candidates(candidates: list[dict]) -> list[dict]:
    # A spelling can belong to both samples. Keep its richer record in the patch pool.
    prioritized = sorted(candidates, key=lambda row: (
        row["benchmark"],
        not row["follows_references"],
        row["benchmark"] == "boundary" and not row["same_tag_inventory"],
        row["sample_set"] != "two_references",
        row["example_id"],
    ))
    by_direction = defaultdict(deque)
    seen = set()
    for candidate in prioritized:
        key = (candidate["pair"], candidate["word"])
        if key not in seen:
            by_direction[candidate["benchmark"], candidate["pair"]].append(candidate)
            seen.add(key)

    ordered = []
    queues = deque(by_direction[key] for key in sorted(by_direction))
    while queues:
        group = queues.popleft()
        ordered.append(group.popleft())
        if group:
            queues.append(group)
    return ordered


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="New output directory for this collection"
    )
    parser.add_argument(
        "--n-words", type=int, default=150, help="Ordinary OOV words per source language"
    )
    parser.add_argument("--seed", type=int, default=42, help="Word sampling and holdout seed")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--manifest-only", action="store_true", help="Write the sample and references without inference"
    )
    args = parser.parse_args(argv)
    if args.n_words < 1 or args.batch_size < 1:
        parser.error("--n-words and --batch-size must be positive")

    config, omitted, checkpoints = load_protocol(args.run_dir)
    test_path = Path(config.datamodule.data_paths.test.path)
    references, literal_codes, inventories, coverage = load_references(
        test_path, args.run_dir / "test" / "base" / "with_code"
    )
    examples = build_manifest(references, args.n_words, args.seed)
    if not examples:
        raise ValueError("The test split has no eligible counterfactual words")
    args.out_dir.mkdir(parents=True)
    write_json(args.out_dir / "manifest.json", {
        "source_run": str(args.run_dir.resolve()),
        "experiment_id": config.experiment.id,
        "test_file": str(test_path.resolve()),
        "checkpoints": checkpoints,
        "language_pairs": LANGUAGE_PAIRS,
        "literal_language_codes": literal_codes,
        "observed_tag_inventories": inventories,
        "reference_coverage": coverage,
        "n_words_per_source": args.n_words,
        "sampling_seed": args.seed,
        "examples": examples,
    })
    print(f"Saved {len(examples)} directed examples to {args.out_dir / 'manifest.json'}", flush=True)
    if args.manifest_only:
        return
    for checkpoint in checkpoints.values():
        if checkpoint and not Path(checkpoint).is_file():
            raise FileNotFoundError(checkpoint)
    if not torch.cuda.is_available():
        raise RuntimeError("This inference run requires a CUDA device")

    tokenizer = AutoTokenizer.from_pretrained(config.model.model_cfg.model_name, local_files_only=True)
    cases = prepare_prompts(
        tokenizer, config.datamodule.prompt, omitted.datamodule.prompt, examples, literal_codes
    )
    for weights, checkpoint in checkpoints.items():
        print(f"Collecting counterfactuals for {weights}", flush=True)
        weights_dir = args.out_dir / weights
        weights_dir.mkdir()
        set_seed(int(config.const.seed))
        module = hydra.utils.instantiate(
            config.model,
            tokenizer=tokenizer,
            ckpt_path=checkpoint,
            save_path=str(weights_dir),
            _recursive_=False,
        ).to("cuda").eval()
        generated = generate_answers(module, tokenizer, cases, args.batch_size)
        del module
        torch.cuda.empty_cache()

        rows = [
            audit_example(example, case, generated, inventories)
            for example, case in zip(examples, cases, strict=True)
        ]
        write_json(
            weights_dir / "behavioral_audit.json",
            {"weights": weights, "checkpoint": checkpoint, "examples": rows},
        )
        candidates = defaultdict(list)
        eligibility = defaultdict(Counter)
        for row, case in zip(rows, cases, strict=True):
            status, candidate = patching_candidate(tokenizer, row, case)
            eligibility[row["pair"]][status] += 1
            if candidate is not None:
                candidates[row["split"]].append(candidate)
        exported = {}
        for split in ("discovery", "confirmation"):
            ordered = order_candidates(candidates[split])
            write_json(weights_dir / f"patching_{split}.json", ordered)
            exported[split] = len(ordered)
        write_json(weights_dir / "behavior_summary.json", {
            "weights": weights,
            "checkpoint": checkpoint,
            "groups": summarize(rows),
            "patching_eligibility": dict(eligibility),
            "patching_candidates_exported": exported,
        })
        print(f"Saved {weights} audit and patching candidates {exported} under {weights_dir}", flush=True)
