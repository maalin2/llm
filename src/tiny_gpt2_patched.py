"""Demo: tiny-gpt2 with patched custom DecoderBlocks.

Mirrors tiny_gpt2.py but calls patch_model() after loading to swap
HF's GPT2Blocks with our custom DecoderBlocks. The output will be
gibberish (fresh random weights), but the flow proves shapes/signatures
plumb through .generate() without errors.
"""

from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.patch import patch_model


def main() -> None:
    model_name = "sshleifer/tiny-gpt2"

    tokenizer: Any = AutoTokenizer.from_pretrained(model_name)  # type: ignore[attr-defined]
    model: Any = AutoModelForCausalLM.from_pretrained(model_name)  # type: ignore[attr-defined]

    # Patch the model with our custom blocks.
    patch_model(model)

    # Move to GPU if available.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    prompt = "Hello, my name is"

    inputs: Any = tokenizer(prompt, return_tensors="pt")  # type: ignore[attr-defined]
    inputs = {key: value.to(device) for key, value in inputs.items()}  # type: ignore[attr-defined]

    # Generate text (will be gibberish due to fresh random weights in patched blocks).
    outputs: Any = model.generate(**inputs, max_new_tokens=20)  # type: ignore[attr-defined]

    print(tokenizer.decode(outputs[0]))  # type: ignore[attr-defined]


if __name__ == "__main__":
    main()
