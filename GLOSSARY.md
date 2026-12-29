# Morphological segmentation research

This project studies how language models predict morpheme boundaries and tags across languages.

## Language

**Language code**

An explicit identifier in the prompt that indicates the requested language, for example `pol`.

**SFT with a language code**

Supervised fine-tuning in which the model receives a **language code** in each input prompt. SFT without a language code omits that identifier from the training prompts.

**Inference with a language code**

Generation in which the model receives a **language code** in the input prompt. Inference without a language code omits that identifier from the inference prompt.

**Language-code counterfactual**

A pair of inference prompts that use the same word and differ only in the **language code**, comparing the word's dataset language with another language.
