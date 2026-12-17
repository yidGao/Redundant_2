"""Optional fresh greedy JSON generation on a user-provided local Qwen checkpoint."""

import argparse, json, gzip
from types import SimpleNamespace
import json_policy as jp

LIMIT = 24


def encode(tok, k):
    t = tok.apply_chat_template(
        [{"role": "user", "content": jp.render(k)}],
        tokenize=False,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    ids = tok.encode(t, add_special_tokens=False)
    assert 0 < len(ids) < 512
    return ids


def predict(model, torch, mapper, batch, device):
    from transformers import GenerationConfig

    maxlen = max(map(len, batch))
    config = GenerationConfig(
        max_new_tokens=LIMIT,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        pad_token_id=mapper.pad,
        eos_token_id=mapper.tok.eos_token_id,
    )
    data = [[mapper.pad] * (maxlen - len(x)) + x for x in batch]
    mask = [[0] * (maxlen - len(x)) + [1] * len(x) for x in batch]
    with torch.inference_mode():
        effective, _ = model._prepare_generation_config(
            config, use_model_defaults=False, do_sample=False, num_beams=1
        )
        assert (
            effective.get_generation_mode().value == "greedy_search"
            and not effective.do_sample
            and effective.max_new_tokens == LIMIT
        )
        outputs = model.generate(
            input_ids=torch.tensor(data, device=device, dtype=torch.long),
            do_sample=False,
            num_beams=1,
            use_model_defaults=False,
            attention_mask=torch.tensor(mask, device=device, dtype=torch.long),
            generation_config=config,
        )
    for seq in outputs[:, maxlen:].tolist():
        ended = mapper.tok.eos_token_id in seq
        if ended:
            seq = seq[: seq.index(mapper.tok.eos_token_id) + 1]
        assert len(seq) <= LIMIT and (ended or len(seq) == LIMIT)
        text = mapper.tok.decode(
            seq[:-1] if ended else seq,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        yield dict(emitted=seq, text=text, ended=ended)


class Book:
    def __init__(self, m, torch, model, size, file):
        self.mapper = m
        self.torch = torch
        self.model = model
        self.size = size
        self.data = {}
        self.file = file

    def get(self, k):
        return self.data[k]

    def ensure(self, keys):
        pending = list(dict.fromkeys(k for k in keys if k not in self.data))
        items = [(k, encode(self.mapper.tok, k)) for k in pending]
        items.sort(key=lambda x: (len(x[1]), x[0]))
        for i in range(0, len(items), self.size):
            chunk = items[i : i + self.size]
            output = list(
                predict(self.model, self.torch, self.mapper, [x for k, x in chunk], "cuda")
            )
            assert len(output) == len(chunk)
            for (k, ids), o in zip(chunk, output):
                self.data[k] = jp.parse(k, o["text"], o["ended"])
                record = dict(
                    key=k, **o, tokens=len(ids), batch=len(chunk), pad_to=len(chunk[-1][1])
                )
                self.file.write(json.dumps(record, sort_keys=True) + "\n")
            self.file.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=["qwen8", "qwen32"])
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    m = SimpleNamespace(tok=tok, pad=tok.pad_token_id)
    assert m.pad == 151643 and tok.eos_token_id == 151645
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.checkpoint,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .eval()
        .to("cuda")
    )
    jobs = ["json8"] if args.size == "qwen8" else ["json32a", "json32b"]
    with gzip.open(args.output, "xt", encoding="utf-8") as f:
        for job in jobs:
            book = Book(m, torch, model, 48 if args.size == "qwen8" else 20, f)
            for label, names in jp.blocks(job):
                jp.walk(names, book)
                print(
                    label, len(names), "goals,", len(book.data), "cumulative prompts for this shard"
                )
