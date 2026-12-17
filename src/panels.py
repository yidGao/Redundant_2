"""Select and balance a lookup verification study on WikiSQL test tables."""

import hashlib, json


def rank(x):
    return hashlib.sha256(("lookup-2026/" + str(x)).encode()).hexdigest()


def clean(x):
    return (
        1 <= len(x) <= 36
        and x.isascii()
        and x.isprintable()
        and x.strip() == x
        and x.lower() not in ("n/a", "na", "null", "none", "-", "?", "nan")
    )


def norm(x):
    return str(x).strip().casefold()


def collect(folder):
    tables = {
        x["id"]: x
        for x in map(json.loads, (folder / "test.tables.jsonl").read_bytes().splitlines())
    }
    res = []
    for ix, r in enumerate(map(json.loads, (folder / "test.jsonl").read_bytes().splitlines())):
        t = tables[r["table_id"]]
        q = r["question"].strip()
        s = r["sql"]
        if (
            len(t["rows"]) < 9
            or s["agg"] != 0
            or len(s["conds"]) not in (1, 2)
            or not q.isascii()
            or not q.isprintable()
            or len(q) > 122
        ):
            continue
        if any(op != 0 for k, op, v in s["conds"]):
            continue
        col = [k for k, o, v in s["conds"]] + [s["sel"]]
        if len(set(col)) != len(col):
            continue
        headers = [t["header"][c] for c in col]
        if len(set(map(norm, headers))) != len(headers) or not all(clean(x) for x in headers):
            continue
        cond = [norm(v) for k, op, v in s["conds"]]

        def val(row):
            return [str(row[c]).strip() for c in col]

        good = [i for i, row in enumerate(t["rows"]) if list(map(norm, val(row)[:-1])) == cond]
        if len(good) != 1:
            continue
        i = good[0]
        key = val(t["rows"][i])
        if (
            not all(clean(z) for z in key)
            or norm(key[-1]) in cond
            or norm(key[-1]) in norm(q).split()
        ):
            continue
        seen = set()
        other = []
        for a, row in enumerate(t["rows"]):
            record = val(row)
            if a == i or not all(clean(z) for z in record) or tuple(map(norm, record)) in seen:
                continue
            seen.add(tuple(map(norm, record)))
            other.append(a)
        if len(other) < 8:
            continue
        other.sort(key=lambda a: rank((ix, a)))
        if not any(norm(val(t["rows"][a])[-1]) != norm(key[-1]) for a in other[:8]):
            continue
        alt = next(
            val(t["rows"][a])[-1] for a in other[:8] if norm(val(t["rows"][a])[-1]) != norm(key[-1])
        )
        res.append(
            dict(
                idx=ix,
                id=t["id"],
                src=t["id"].rsplit("-", 1)[0],
                title=t.get("page_title", ""),
                question=q,
                sql=s,
                headers=headers,
                key=key,
                other=[val(t["rows"][a]) for a in other[:8]],
                foil=alt,
                row_ids=[i] + other[:8],
            )
        )
    return res


def select(candidates, initial, per_cell):
    used = {t["src"] for t in initial}
    titles = {norm(t["title"]) for t in initial if t["title"]}
    questions = {t["question"] for t in initial}
    result = []
    for size in [2, 1]:
        plan = sorted(
            [(k, label, i) for k in range(5) for label in "YN" for i in range(per_cell)], key=rank
        )
        for item in sorted(candidates, key=lambda r: rank(r["idx"])):
            r = dict(item)
            if (
                len(r["headers"]) != size + 1
                or r["question"] in questions
                or r["src"] in used
                or (r["title"] and norm(r["title"]) in titles)
            ):
                continue
            questions.add(r["question"])
            used.add(r["src"])
            titles.add(norm(r["title"]))
            k, y, _ = plan.pop()
            other = r.pop("other")
            pool = [[other[a], other[a + 1]] for a in range(0, 8, 2)]
            pool.insert(k, [r["key"]])
            result.append(
                dict(
                    r,
                    n="w%05d" % r["idx"],
                    family=size,
                    match="ABCDE"[k],
                    gold=y,
                    claim=r["key"][-1] if y == "Y" else r.pop("foil"),
                    cards=pool,
                )
            )
            if not plan:
                break
        print(size, "short", len(plan))
    assert len(result) == 20 * per_cell
    return sorted(result, key=lambda t: t["idx"])


def signature(t):
    # Preserve all equalities within columns, including matches to the proposed answer.
    labels = [{} for _ in t["headers"]]

    def token(i, v):
        return str(labels[i].setdefault(v.casefold(), len(labels[i])))

    def row(v):
        return [token(i, s) for i, s in enumerate(v)]

    return dict(
        n=t["n"],
        family=t["family"],
        gold=t["gold"],
        match=t["match"],
        src=t["src"],
        id=t["id"],
        idx=t["idx"],
        row_ids=t["row_ids"],
        key=row(t["key"]),
        claim=token(len(labels) - 1, t["claim"]),
        cards=[[row(v) for v in page] for page in t["cards"]],
    )
