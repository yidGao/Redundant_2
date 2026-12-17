"""Optional fresh inference and CPU verification of each decision frontier.

The prepared study directory selects the task and interface. Both inference and
the offline check request precisely the states reached by the chosen policy.
"""

import time, gzip, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRANSFER = HERE.name == "reply_transfer"
CHOICE = HERE.name in ("choice", "reordered")
if TRANSFER:
    import transfer_panels as b
elif CHOICE:
    import common as b
else:
    import policy as b
from evaluate import canonical, write, rows
import hashlib


def sha(b):
    return hashlib.sha256(b).hexdigest()


class TokenMap:
    def __init__(self, name):
        import transformers

        self.tok = transformers.AutoTokenizer.from_pretrained(
            name, local_files_only=True, trust_remote_code=False
        )
        self.pad = (
            self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        )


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


TRANSFER_BATCH = dict(mistral=48, phi=48, q8=48, q32=18, mistral_menu=56, phi_menu=64, q8_menu=56)
JOBS = list(TRANSFER_BATCH) if TRANSFER else ["q8", "mistral"]
BATCH = 36 if CHOICE else 44
CAP = {"choice": 160000, "reordered": 60000, "pilot": 60000}.get(HERE.name, 110000)
JSON_LIMIT = 16000 if HERE.name == "pilot" else 32000


def encode(tok, k):
    t = tok.apply_chat_template(
        [{"role": "user", "content": b.render(k)}],
        tokenize=False,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    ids = tok.encode(t, add_special_tokens=False)
    assert 0 < len(ids) < 768
    return ids


def predict(model, torch, mapper, batch, device):
    from transformers import GenerationConfig

    maxlen = max(map(len, batch))
    eos = [200020, 199999] if mapper.pad == 199999 else [mapper.tok.eos_token_id]
    config = GenerationConfig(
        max_new_tokens=24,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        pad_token_id=mapper.pad,
        eos_token_id=eos,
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
            and effective.max_new_tokens == 24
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
        end = next((i for i, t in enumerate(seq) if t in eos), None)
        ended = end is not None
        if ended:
            seq = seq[: end + 1]
        assert len(seq) <= 24 and (ended or len(seq) == 24)
        text = mapper.tok.decode(
            seq[:-1] if ended else seq,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        yield dict(emitted=seq, text=text, ended=ended)


class Map:
    def __init__(self, name):
        obj = TokenMap(name)
        self.tok = obj.tok
        self.pad = obj.pad
        pre = '{"choice":'
        enc = lambda text: self.tok.encode(text, add_special_tokens=False)
        start = enc(pre)
        self.codes = {}
        for c in "123456789":
            ids = enc(pre + c + "}")
            assert (
                ids[: len(start)] == start
                and self.tok.decode(ids[len(start) : len(start) + 1]).strip() == c
            )
            self.codes[c] = ids[len(start)]
        assert len(set(self.codes.values())) == 9

    def encode(self, k, i):
        source = b.render(k, i)
        t = self.tok.apply_chat_template(
            [{"role": "user", "content": source}],
            tokenize=False,
            enable_thinking=False,
            add_generation_prompt=True,
        )
        ids = self.tok.encode(t + '{"choice":', add_special_tokens=False)
        assert len(ids) < 720
        return ids


class Book:
    def __init__(self, job, model, torch, mapper, dest):
        self.model = model
        self.job = job
        self.torch = torch
        self.mapper = mapper
        self.folder = dest / job
        self.path = self.folder / "decisions.jsonl"
        self.data = {}
        self.seen = 0
        self.reported = 0
        self.f = self.path.open("xb")

    def get(self, k):
        return self.data[k]

    def status(self, name):
        write(
            self.folder / "status.json",
            dict(
                stage=name,
                block=self.block,
                states=len(self.data),
                scored=self.seen,
                time=time.time(),
                ties=sum(c == "!tie" for c in self.data.values()),
            ),
        )

    def ensure(self, keys):
        todo = [k for k in dict.fromkeys(keys) if k not in self.data]
        if self.block == "json":
            order = todo
            work = [(k, encode(self.mapper.tok, k)) for k in order]
            work.sort(key=lambda z: (len(z[1]), z[0]))
            if TRANSFER:
                limit = {"mistral": 44000, "q32": 12500, "q8": 12500}.get(self.job, 24000)
                assert len(self.data) + len(work) <= limit
            else:
                assert sum(b.split(k)[2] == "json" for k in self.data) + len(work) <= JSON_LIMIT
            for j in range(0, len(work), BATCH):
                chunk = work[j : j + BATCH]
                response = list(
                    predict(self.model, self.torch, self.mapper, [ids for k, ids in chunk], "cuda")
                )
                assert len(response) == len(chunk)
                for (k, ids), out in zip(chunk, response):
                    act = b.parse(k, out["text"], out["ended"])
                    row = dict(
                        key=k,
                        action=act,
                        **out,
                        hashes=[sha(canonical(ids).encode())],
                        lengths=[len(ids)],
                        batch=len(chunk),
                        pad=len(chunk[-1][1]),
                    )
                    self.f.write(
                        (
                            canonical(dict(digest=sha(canonical(row).encode()), data=row)) + "\n"
                        ).encode()
                    )
                    self.data[k] = act
                    self.seen += 1
                self.f.flush()
                if time.monotonic() - self.reported > 15:
                    self.status("running")
                    self.reported = time.monotonic()
            return
        assert (
            sum(len(b.actions(k)) for k in self.data if CHOICE or b.split(k)[2] == "balanced")
            + sum(len(b.actions(k)) for k in todo)
            <= CAP
        )
        for t in range(0, len(todo), 768):
            order = todo[t : t + 768]
            work = [
                (k, i, self.mapper.encode(k, i)) for k in order for i in range(len(b.actions(k)))
            ]
            work.sort(key=lambda z: (len(z[2]), z[0], z[1]))
            result = {k: [None] * len(b.actions(k)) for k in order}
            for ix in range(0, len(work), BATCH):
                batch = work[ix : ix + BATCH]
                out = forward(self.model, self.torch, self.mapper, [z[2] for z in batch], "cuda")
                for (k, i, ids), (scores, top) in zip(batch, out):
                    result[k][i] = (
                        [scores[str(j + 1)] for j in range(len(b.actions(k)))],
                        sha(canonical(ids).encode()),
                        len(ids),
                        len(batch),
                        len(batch[-1][2]),
                    )
                for k in dict.fromkeys(z[0] for z in batch):
                    if k in self.data or None in result[k]:
                        continue
                    scores, hashes, lengths, counts, pads = map(list, zip(*result[k]))
                    c, gap = b.summarize(k, scores)
                    row = dict(
                        key=k,
                        scores=scores,
                        action=c,
                        margin=gap,
                        hashes=hashes,
                        lengths=lengths,
                        batch=counts,
                        pad=pads,
                    )
                    self.f.write(
                        (
                            canonical(dict(data=row, digest=sha(canonical(row).encode()))) + "\n"
                        ).encode()
                    )
                    self.data[k] = c
                    self.seen += len(scores)
                self.f.flush()
                if time.monotonic() - self.reported > 15:
                    self.status("running")
                    self.reported = time.monotonic()
            assert all(k in self.data for k in order)


def walk(job, book):
    if TRANSFER:
        book.block = "json"
        groups = list(b.glob(job))
        if job == "phi":
            groups.insert(0, ("main_original", list(b.TASKS), "main"))
        if job.endswith("_menu"):
            groups = [
                ("menu_" + g, [n for n in b.ALL if b.group(n) == g], "menu")
                for g in ("original", "pages", "full", "quota")
            ]
        for _, names, fmt in groups:
            b.walk(names, book, fmt)
    else:
        for block in ("matched", "autonomous") if CHOICE else ("balanced", "json"):
            book.block = block
            b.walk(block, book)


def check_plan(job):
    """Validate every decision key used by the generation driver against archived actions."""
    data = {}
    if TRANSFER:
        with gzip.open(HERE / job / "generations.jsonl.gz", "rt", encoding="utf8") as f:
            for row in map(json.loads, f):
                k = row["key"]
                assert k not in data
                data[k] = b.parse(k, row["text"], row["ended"])
    else:
        for row in rows(HERE / "readback/complete" / job / "decisions.jsonl"):
            k = row["key"]
            assert k not in data
            data[k] = row["action"]
    seen = set()

    class Plan:
        def ensure(self, keys):
            for k in keys:
                assert k in data, k
                seen.add(k)

        def get(self, k):
            assert k in seen
            return data[k]

    walk(job, Plan())
    assert seen == set(data), (job, len(seen), len(data))
    print(job, len(seen), "reachable decisions checked")


def main():
    global BATCH
    import argparse

    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("job", choices=JOBS + ["check"])
    arg.add_argument("model_dir", nargs="?")
    arg.add_argument("new_output_dir", nargs="?")
    v = arg.parse_args()
    if v.job == "check":
        for job in JOBS:
            check_plan(job)
        return
    if not (v.model_dir and v.new_output_dir):
        arg.error("Supply a checkpoint directory and an unused output path.")
    if CHOICE or TRANSFER:
        panels = b if TRANSFER else b.p
        if any("rows" not in table for table in panels.NATIVE.values()):
            arg.error("Restore DataBench inputs before fresh inference.")
    elif not all("question" in t for t in b.T.values()):
        arg.error("Restore WikiSQL inputs before fresh inference.")
    if TRANSFER:
        BATCH = TRANSFER_BATCH[v.job]
    import torch, transformers

    assert torch.cuda.device_count() == 1, "Expose a single idle GPU"
    output = Path(v.new_output_dir).absolute()
    output.mkdir(exist_ok=False, parents=True)
    (output / v.job).mkdir()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    mapper = TokenMap(v.model_dir) if TRANSFER else Map(v.model_dir)
    model = (
        transformers.AutoModelForCausalLM.from_pretrained(
            v.model_dir,
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .eval()
        .to("cuda")
    )
    book = Book(v.job, model, torch, mapper, output)
    try:
        walk(v.job, book)
        book.status("complete")
    finally:
        book.f.close()
    if not (TRANSFER or CHOICE):
        import outcomes

        outcomes.OUTPUT = output / "statistics"
        outcomes.OUTPUT.mkdir()
        fresh = outcomes.run_new(output)
        assert set(fresh) == {v.job + "_json", v.job + "_balanced"}
        outcomes.write("wiki", fresh)
    print("Fresh decisions:", output / v.job)


if __name__ == "__main__":
    main()
