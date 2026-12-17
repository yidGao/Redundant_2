"""Optional fresh scoring from a local instruction checkpoint. Use recompute.py for exact replay."""

import argparse
import json
import gzip
from pathlib import Path
from engine import collect
from tasks import TASKS, FULL, decode_key, legal


class TokenMap:
    def __init__(self, name):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        codes = {}
        for c in FULL + "YN":
            ids = self.tok.encode(c, add_special_tokens=False)
            assert len(ids) == 1 and self.tok.decode(ids).strip() == c, (name, c, ids)
            codes[c] = ids[0]
        assert len(set(codes.values())) == len(codes)
        self.codes = codes
        self.pad = (
            self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        )
        assert type(self.pad) == int

    def encode(self, key):
        t, a, h = decode_key(key)
        msg = [{"role": "user", "content": t.prompt(a, h)}]
        prompt = self.tok.apply_chat_template(
            msg, tokenize=False, enable_thinking=False, add_generation_prompt=True
        )
        ids = self.tok.encode(
            prompt + ("Action:" if self.prefill else ""), add_special_tokens=False
        )
        assert 0 < len(ids) <= 512
        return ids


def forward(model, torch, mapper, batch, device):
    length = max(map(len, batch))
    lengths = [len(row) for row in batch]
    data = [[mapper.pad] * (length - len(row)) + row for row in batch]
    mask = [[0] * (length - n) + [1] * n for n in lengths]
    inp = torch.tensor(data, device=device, dtype=torch.long)
    am = torch.tensor(mask, device=device, dtype=torch.long)
    pos = am.cumsum(-1) - 1
    pos.masked_fill_(am == 0, 0)
    with torch.inference_mode():
        logits = (
            model(
                input_ids=inp,
                attention_mask=am,
                position_ids=pos,
                use_cache=False,
                logits_to_keep=1,
            )
            .logits[:, -1]
            .float()
        )
        scores = logits[:, list(mapper.codes.values())].cpu().tolist()
        top = logits.argmax(-1).cpu().tolist()
    assert len(top) == len(batch)
    return [(dict(zip(mapper.codes, s)), i) for s, i in zip(scores, top)]


class Book:
    def __init__(self, torch, mapper, model, size, f):
        self.torch = torch
        self.mapper = mapper
        self.model = model
        self.size = size
        self.out = f
        self.data = {}

    def get(self, key):
        return self.data[key]

    def ensure(self, keys):
        missing = list(dict.fromkeys(k for k in keys if k not in self.data))
        work = [(k, self.mapper.encode(k)) for k in missing]
        work.sort(key=lambda pair: (len(pair[1]), pair[0]))
        for i in range(0, len(work), self.size):
            chunk = work[i : i + self.size]
            result = forward(self.model, self.torch, self.mapper, [ids for _, ids in chunk], "cuda")
            for (key, ids), (score, top) in zip(chunk, result):
                t, a, h = decode_key(key)
                options = legal(t, h)
                self.data[key] = {c: score[c] for c in options}
                x = dict(
                    key=key,
                    scores=self.data[key],
                    tokens=len(ids),
                    batch=len(chunk),
                    pad_to=max(len(ids) for _, ids in chunk),
                    top_token=top,
                    top_legal=top in [self.mapper.codes[c] for c in options],
                )
                self.out.write(json.dumps(x, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    import torch
    from transformers import AutoModelForCausalLM

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["qwen8", "qwen32", "mistral"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--prefill", action="store_true", help="Use the secondary Action: response prefix"
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    tok = TokenMap(args.checkpoint)
    tok.prefill = args.prefill
    codes = json.loads((Path(__file__).resolve().parent / args.model / "codes.json").read_bytes())
    assert codes["codes"] == tok.codes and codes["pad"] == tok.pad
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
    with gzip.open(args.output, "xt", encoding="utf-8") as out:
        book = Book(torch, tok, model, 8 if args.model == "qwen32" else 24, out)
        for index in (0, 1):
            names = [t.name for t in TASKS.values() if t.scene // 3 == index]
            collect(names, book)
    print("Scored", len(book.data), "unique prompts")
