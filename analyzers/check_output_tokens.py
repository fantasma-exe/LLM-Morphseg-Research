from transformers import AutoTokenizer


def check_target_tokenization(txt_paths: list[str], model_path: str) -> None:
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    total_targets = 0
    merged_slash = 0
    merged_colon = 0
    merged_morph_with_punct = 0
    examples = []

    for path in txt_paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "\t" not in line:
                    continue
                _, target = line.split("\t", 1)
                total_targets += 1

                ids = tok.encode(target, add_special_tokens=False)
                tokens = [tok.decode([tid]) for tid in ids]

                has_issue = False
                for t in tokens:
                    # 1. Слэш склеен с чем-то ещё (например, '/с' или 'END/')
                    if "/" in t and t != "/":
                        merged_slash += 1
                        has_issue = True
                    # 2. Двоеточие склеено с морфемой или тегом (например, 'а:' или ':ROOT')
                    if ":" in t and t != ":":
                        merged_colon += 1
                        has_issue = True
                    # 3. В одном токене одновременно и буквы морфемы, и разделитель
                    if any(c.isalpha() for c in t) and ("/" in t or ":" in t):
                        merged_morph_with_punct += 1
                        has_issue = True

                if has_issue and len(examples) < 10:
                    examples.append((target, tokens))

    print(f"Проверено эталонных разборов: {total_targets}")
    print(f"Токенов, где '/' склеен с соседними символами: {merged_slash}")
    print(f"Токенов, где ':' склеен с соседними символами: {merged_colon}")
    print(f"Случаев склейки букв морфемы с '/' или ':': {merged_morph_with_punct}")
    print("\nПримеры токенизации таргета:")
    for tgt, toks in examples[:10]:
        print(f"  {tgt}\n    -> {toks}")


if __name__ == "__main__":
    check_target_tokenization(
        txt_paths=[
            "data/morphodict/morphodict-bel/1/test.txt",
            "data/morphodict/morphodict-k/1/test.txt",
        ],
        model_path="model/Qwen/Qwen3-32B",
    )
