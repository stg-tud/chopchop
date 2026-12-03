import torch
from llm.run_llm import LanguageModelRunner


class CPURunner(LanguageModelRunner):
    def _tokenize_prompt(self, prompt, context, fixed_prefix=""):
        messages = [
            {"role": "system", "content": context},
            {"role": "user", "content": prompt},
        ]
        enc = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            add_special_tokens=False, return_tensors="pt", return_dict=True,
        )
        input_ids = enc if torch.is_tensor(enc) else enc["input_ids"]
        if fixed_prefix:
            prefix_ids = self.tokenizer(
                fixed_prefix, add_special_tokens=False, return_tensors="pt"
            )["input_ids"]
            input_ids = torch.cat([input_ids, prefix_ids], dim=-1)
        return input_ids.to(self.model.device)
