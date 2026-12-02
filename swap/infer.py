"""Generate a reasoning response with the SwAP checkpoint."""

import argparse

from swap.prepare_data import MATH_SUFFIX


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Kaylee0501/SwAP-1.5B-theta0.3")
    parser.add_argument("--prompt", default="Find all real x such that x^2 - 5x + 6 = 0.")
    parser.add_argument("--max-new-tokens", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--raw-prompt", action="store_true", help="Do not append the math answer-format instruction")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.temperature <= 0 or not 0 < args.top_p <= 1:
        parser.error("Use positive max-new-tokens/temperature and 0 < top-p <= 1")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16 if args.device == "cuda" else torch.float32
        )
        .to(args.device)
        .eval()
    )
    question = args.prompt if args.raw_prompt else args.prompt + MATH_SUFFIX
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(args.device)
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=0,
            max_new_tokens=args.max_new_tokens,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    print(tokenizer.decode(outputs[0, inputs["input_ids"].shape[-1] :], skip_special_tokens=True))


if __name__ == "__main__":
    main()
