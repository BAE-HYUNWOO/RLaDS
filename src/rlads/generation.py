"""Original Qwen greedy KV-cache capture; only layer count generalized."""
from __future__ import annotations

import time

import numpy as np


def _user_message(row):
    # No max-input-token check, truncation, or context shortening.
    msg = 'Context:\n' + row['context'] + '\n\nQuestion:\n' + row['question']
    opts = row.get('options')
    if opts:
        if isinstance(opts, dict):
            choices = list(opts.items())
        elif isinstance(opts, list):
            choices = [(chr(65 + i), x.get('text', x.get('value','')) if isinstance(x, dict) else x)
                       for i, x in enumerate(opts)]
        else:
            raise ValueError('Unexpected options type')
        msg += '\n\nOptions:\n' + '\n'.join(f'{k}. {v}' for k, v in choices)
        msg += '\n\nOutput ONLY the option letter. If evidence is insufficient, choose the explicitly insufficient-information option.'
    else:
        msg += '\n\nOutput ONLY the shortest supported answer text. If the question cannot be answered from the provided context, output exactly ABSTAIN.'
    return msg


def _create_model(model_path):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if not torch.cuda.is_available():
        raise RuntimeError('GPU unavailable; Qwen3-8B BF16 requires CUDA')
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=False)
    try:
        model = AutoModelForCausalLM.from_pretrained(str(model_path), local_files_only=True,
                                                    trust_remote_code=False, dtype=torch.bfloat16,
                                                    attn_implementation='sdpa')
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(str(model_path), local_files_only=True,
                                                    trust_remote_code=False, torch_dtype=torch.bfloat16,
                                                    attn_implementation='sdpa')
    model = model.eval().to('cuda')
    if model.get_input_embeddings().weight.dtype != torch.bfloat16:
        raise RuntimeError('Expected BF16 model weights')
    layers = model.model.layers
    if len(layers) != int(model.config.num_hidden_layers):
        raise RuntimeError('Decoder layer count disagrees with config')
    return tokenizer, model, layers


class _Capture:
    def __init__(self, layers):
        self.n_layers = len(layers)
        self.stage = None
        self.states = {'pre': {}, 'g_first': {}}
        self.handles = []
        for i, layer in enumerate(layers):
            self.handles.append(layer.register_forward_hook(self._hook(i)))

    def _hook(self, index):
        def callback(_module, _inputs, output):
            if self.stage is None:
                return
            block = output[0] if isinstance(output, (tuple, list)) else output
            if block.ndim != 3 or block.shape[0] != 1:
                raise RuntimeError(f'Unexpected decoder block output at layer {index}: {block.shape}')
            self.states[self.stage][index] = block[0, -1].detach().to('cpu', dtype=__import__('torch').float16).numpy().copy()
        return callback

    def get(self, stage):
        values = self.states[stage]
        if len(values) != self.n_layers or set(values) != set(range(self.n_layers)):
            raise RuntimeError(f'Missing layers in {stage}: {sorted(values)}')
        array = np.stack([values[k] for k in range(self.n_layers)], axis=0)
        if array.ndim != 2 or array.shape[0] != self.n_layers or not np.isfinite(array).all():
            raise RuntimeError(f'Bad {stage} shape or nonfinite values: {array.shape}')
        return array

    def close(self):
        for h in self.handles:
            h.remove()


def _generate_one(model, tok, layers, row, system, max_new_tokens):
    import torch
    msg = [
        {'role': 'system', 'content': system},
        {'role': 'user', 'content': _user_message(row)},
    ]
    prompt = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt_ids = tok(prompt, return_tensors='pt', add_special_tokens=False, truncation=False)['input_ids'].to('cuda')
    input_tokens = int(prompt_ids.shape[1])
    eos = model.generation_config.eos_token_id
    if eos is None: eos = tok.eos_token_id
    eos_set = {int(x) for x in (eos if isinstance(eos, (list, tuple)) else [eos]) if x is not None}
    cap = _Capture(layers)
    emitted = []
    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            cap.stage = 'pre'
            out = model(input_ids=prompt_ids, use_cache=True, return_dict=True)
            pre = cap.get('pre')
            logits = out.logits[0, -1].float()
            lprobs = torch.log_softmax(logits, dim=-1)
            probs = torch.exp(lprobs)
            entropy = float((-(probs * lprobs).sum()).item())
            topv, topi = torch.topk(lprobs, k=min(5, logits.numel()))
            first = int(torch.argmax(logits).item())
            first_lp = float(lprobs[first].item())
            topk = [{'token_id': int(i), 'logprob': float(v)} for i, v in zip(topi.tolist(), topv.tolist())]
            emitted.append(first)
            del logits, probs, lprobs, topv, topi

            # Always replay token 1 to capture G_FIRST, even when it is EOS.
            cap.stage = 'g_first'
            attn = torch.ones((1, input_tokens + 1), dtype=torch.long, device='cuda')
            out = model(input_ids=torch.tensor([[first]], device='cuda'),
                        attention_mask=attn, past_key_values=out.past_key_values,
                        use_cache=True, return_dict=True)
            g_first = cap.get('g_first')
            cap.stage = None

            ended = first in eos_set
            if not ended:
                while len(emitted) < max_new_tokens:
                    next_id = int(out.logits[0, -1].argmax().item())
                    emitted.append(next_id)
                    if next_id in eos_set:
                        ended = True
                        break
                    # No forward needed for the final generated token.
                    if len(emitted) < max_new_tokens:
                        attn = torch.ones((1, input_tokens + len(emitted)), dtype=torch.long, device='cuda')
                        out = model(input_ids=torch.tensor([[next_id]], device='cuda'),
                                    attention_mask=attn, past_key_values=out.past_key_values,
                                    use_cache=True, return_dict=True)
            torch.cuda.synchronize()
        latency = (time.perf_counter() - t0) * 1000
        return {
            'pre': pre, 'g_first': g_first,
            'info': {
                'input_tokens': input_tokens, 'output_tokens': len(emitted),
                'generated_token_ids': emitted, 'first_token_id': first,
                'first_token_logprob': first_lp, 'first_token_entropy': entropy,
                'first_token_topk': topk,
                'raw_output': tok.decode(emitted, skip_special_tokens=False),
                'response_text': tok.decode(emitted, skip_special_tokens=True),
                'finish_reason': 'eos' if ended else 'length',
                'latency_ms': round(latency, 2),
            }
        }
    finally:
        cap.close()


