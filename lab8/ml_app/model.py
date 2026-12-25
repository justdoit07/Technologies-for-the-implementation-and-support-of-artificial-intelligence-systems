"""Инференс конкретной ruGPT-8 на CPU. Формат весов GPT2LMHeadModel."""
from pathlib import Path
import json
import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer


def softmax(x):
    p = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


class PoetryModel:
    def __init__(self, path):
        path = Path(path)
        self.cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.w = {k.removeprefix("transformer."): v for k, v in
                  load_file(str(path / "model.safetensors")).items()}
        self.heads = self.cfg["n_head"]
        self.dim = self.cfg["n_embd"] // self.heads
        if sum(a.size for a in self.w.values()) != 96_880_128:
            raise ValueError("Ожидаются веса ruGPT-8 из курсовой работы")

    def norm(self, x, name):
        z = x - x.mean(-1, keepdims=True)
        s = np.sqrt((z*z).mean(-1, keepdims=True) + self.cfg["layer_norm_epsilon"])
        return z / s * self.w[name+".weight"] + self.w[name+".bias"]

    def linear(self, x, name):
        return x @ self.w[name+".weight"] + self.w[name+".bias"]

    def forward(self, ids, cache=None, all_tokens=False):
        """Сначала передаём всё начало, далее по одному новому токену."""
        n = len(ids)
        prev = 0 if not cache else cache[0][0].shape[1]
        x = self.w["wte.weight"][ids] + self.w["wpe.weight"][prev:prev+n]
        next_cache = []
        mask = np.arange(prev+n)[None, :] > (prev + np.arange(n)[:, None])
        for i in range(self.cfg["n_layer"]):
            prefix = f"h.{i}."
            y = self.norm(x, prefix+"ln_1")
            qkv = self.linear(y, prefix+"attn.c_attn")
            q, k, v = qkv.reshape(n, 3, self.heads, self.dim).transpose(1, 2, 0, 3)
            if cache:
                k = np.concatenate((cache[i][0], k), axis=1)
                v = np.concatenate((cache[i][1], v), axis=1)
            next_cache.append((k, v))
            scores = (q @ k.transpose(0, 2, 1)) / self.dim**0.5
            scores[:, mask] = -np.inf
            a = (softmax(scores) @ v).transpose(1, 0, 2).reshape(n, -1)
            x = x + self.linear(a, prefix+"attn.c_proj")
            h = self.linear(self.norm(x, prefix+"ln_2"), prefix+"mlp.c_fc")
            # Активация gelu_new, как в конфигурации исходной модели.
            h = 0.5*h*(1 + np.tanh(0.7978845608028654*(h + 0.044715*h*h*h)))
            x = x + self.linear(h, prefix+"mlp.c_proj")
        z = self.norm(x if all_tokens else x[-1], "ln_f")
        return z @ self.w["wte.weight"].T, next_cache

    def encode(self, text):
        return [self.cfg["bos_token_id"]] + self.tok.encode(text, add_special_tokens=False).ids

    def generate(self, prompt, lines=4, temperature=0.8, seed=18):
        prompt = prompt.strip()
        ids = self.encode(prompt + "\n")
        if len(ids) > 160 or any(i < 5 for i in ids[1:]):
            raise ValueError("Сократите начало до 160 токенов и исключите служебные символы.")
        rng = np.random.default_rng(seed)
        cache, output = None, []
        for _ in range(32 * lines):
            logits, cache = self.forward(ids, cache)
            logits[:5] = -np.inf
            # Выбор из 40 лидирующих токенов, затем отсечение хвоста при p=0,92.
            top = np.argpartition(-logits, 39)[:40]
            top = top[np.argsort(-logits[top])]
            p = softmax(logits[top].astype(float) / temperature)
            keep = np.cumsum(p) - p < 0.92
            token = int(rng.choice(top[keep], p=p[keep]/p[keep].sum()))
            output.append(token)
            ids = [token]
            text = self.tok.decode(output)
            complete = [s.strip() for s in text.split("\n")[:-1] if s.strip()]
            if len(complete) >= lines:
                break
        # Не выдаём за готовую строку кусок слова на границе лимита.
        return {"prompt": prompt, "continuation": "\n".join(complete[:lines]),
                "complete": len(complete) >= lines, "tokens": len(output),
                "seed": seed, "model": "ruGPT-8"}
