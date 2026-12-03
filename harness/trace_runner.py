import time, torch
from collections import Counter, defaultdict
from transformers.cache_utils import DynamicCache
from llm.run_llm import RunInfo
from harness.cpu_runner import CPURunner


class TraceRunner(CPURunner):
    stop_at_fence = False
    abort_tries = None

    def _generate_next_token(self, input_ids, config, generated_tokens,
                             forbidden_tokens, cache):
        bad_words = [[i] for i in forbidden_tokens] if forbidden_tokens else None
        inp = torch.tensor([list(input_ids[0]) + generated_tokens]).to(self.model_config.device)
        eos = None if self.tokenizer.eos_token_id in forbidden_tokens else self.tokenizer.eos_token_id
        return self.model.generate(
            inp, do_sample=True, pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=eos, max_new_tokens=1, temperature=config.temperature,
            top_p=config.top_p, top_k=config.top_k, bad_words_ids=bad_words,
            repetition_penalty=config.repetition_penalty, num_return_sequences=1,
            output_logits=True, return_dict_in_generate=True, past_key_values=cache)

    def run(self, config, prompt, context, fixed_prefix="", realizability_checker=None):
        input_ids = self._tokenize_prompt(prompt, context, fixed_prefix)
        generated = self.tokenizer(fixed_prefix, add_special_tokens=False)["input_ids"]
        n_prefix = len(generated)
        forbidden = defaultdict(set)
        cache = DynamicCache()
        eos = self.tokenizer.eos_token_id
        trace, counts = [], Counter()
        tries = guessed = 0
        rt = 0.0
        finished = aborted = False
        decoded = fixed_prefix
        start = time.time()
        while time.time() - start <= config.timeout:
            guessed += 1
            tries += 1
            out = self._generate_next_token(input_ids, config, generated,
                                            forbidden[tuple(generated)], cache)
            tok = out.sequences[0][-1].tolist()
            is_final = tok == eos
            guess_text = self.tokenizer.decode(generated + [tok], skip_special_tokens=True)
            if realizability_checker is None:
                ok = True
            else:
                t = time.time()
                ok = realizability_checker.realizable(guess_text, is_final)
                rt += time.time() - t
            logp = torch.log_softmax(out.logits[0][0].float(), -1)[tok].item()
            trace.append(dict(pos=len(generated) - n_prefix, tok=tok,
                              text=self.tokenizer.decode([tok]), final=is_final,
                              ok=ok, logp=logp))
            if ok:
                counts[tries] += 1
                tries = 0
                generated.append(tok)
                decoded = guess_text
                if is_final:
                    finished = True
                    break
                if (self.stop_at_fence and "`" in trace[-1]["text"]
                        and guess_text.count("```") >= 2):
                    if realizability_checker is None or realizability_checker.realizable(guess_text, True):
                        finished = True
                        break
            else:
                forbidden[tuple(generated)].add(tok)
                cache.crop(-1)
                if self.abort_tries and tries > self.abort_tries:
                    aborted = True
                    break
        info = RunInfo(llm_finished=finished, output=decoded,
                       total_realizability_time=rt, num_tokens_guessed=guessed,
                       num_tokens_generated=len(generated), tries_per_token=counts,
                       timed_out=(not finished and not aborted))
        info.trace = trace
        info.aborted = aborted
        return info
