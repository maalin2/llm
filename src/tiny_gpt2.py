from typing import Any

from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    model_name = "sshleifer/tiny-gpt2"

    tokenizer: Any = AutoTokenizer.from_pretrained(model_name)  # type: ignore[attr-defined]
    model: Any = AutoModelForCausalLM.from_pretrained(model_name)  # type: ignore[attr-defined]

    model = model.to("cuda")

    prompt = "Hello, my name is"

    inputs: Any = tokenizer(prompt, return_tensors="pt")  # type: ignore[attr-defined]
    inputs = {key: value.to("cuda") for key, value in inputs.items()}  # type: ignore[attr-defined]

    outputs: Any = model.generate(**inputs, max_new_tokens=20)  # type: ignore[attr-defined]

    print(tokenizer.decode(outputs[0]))  # type: ignore[attr-defined]

main()
