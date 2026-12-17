"""Prefix sharing for deterministic interactive policies and exact stopping-history crossovers."""

from tasks import ARMS, TASKS, tree, legal, unread, full, state_key, bit, packed


def top(scores, options):
    assert options
    return max(options, key=lambda c: scores[c])


def action(scores, t, h, s, mode):
    allowed = legal(t, h)
    if mode == "gate":
        allowed = "YN" if tree(t.name).certain(s) else unread(t, h)
    else:
        assert mode == "auto"
    return top(scores, allowed)


def collect(names, book):
    """No batch contains hidden facts. A read always forks into both possible replies."""
    states = [(n, a, (), tree(n).all, m) for n in names for a in ARMS for m in ("auto", "gate")]
    plain_stops = []
    while states:
        book.ensure(state_key(TASKS[n], a, h) for n, a, h, _, _ in states)
        nxt = []
        for n, a, h, s, m in states:
            t = TASKS[n]
            scores = book.get(state_key(t, a, h))
            c = action(scores, t, h, s, m)
            if c in "YN":
                if a == "plain" and m == "auto":
                    plain_stops.append((t, h))
            else:
                for v in (0, 1):
                    nxt.append((n, a, h + ((c, v),), tree(n).narrow(s, c, v), m))
        states = nxt
    book.ensure(state_key(t, a, h) for t, h in plain_stops for a in ARMS)
    book.ensure(
        state_key(TASKS[n], a, full(TASKS[n], w))
        for n in names
        for a in ARMS
        for w in TASKS[n].worlds
    )


def replay(t, w, a, m, book):
    tr = tree(t.name)
    h = ()
    s = tr.all
    irr, extra, bad = 0, 0, 0
    regret = 0.0
    feedback = ""
    while True:
        scores = book.get(state_key(t, a, h))
        c = action(scores, t, h, s, m)
        if h:
            # The other response to the last actual lookup is reached from the same parent.
            z, v = h[-1]
            hc = h[:-1] + ((z, 1 - v),)
            sc = s << tr.flip[z] if v == 0 else s >> tr.flip[z]
            other = action(book.get(state_key(t, a, hc)), t, hc, sc, m)
            if (c in "YN") != (other in "YN"):
                feedback += "S"
            elif c not in "YN" and other != c:
                feedback += "R"
            else:
                feedback += "."
        if c in "YN":
            break
        cert = tr.certain(s)
        extra += int(cert)
        irr += int(not cert and (not (s & tr.diff[c])))
        gap = tr.after(s, c) - tr.cost(s)
        assert gap >= 0
        regret += gap
        bad += int(not cert and gap > 0)
        v = bit(w, c)
        h = h + ((c, v),)
        s = tr.narrow(s, c, v)
    assert s >> w & 1
    certain = tr.certain(s)
    assert m != "gate" or (certain and extra == 0)
    y = "NY"[t.goal(w)]
    ok = c == y
    forced = top(book.get(state_key(t, a, full(t, w))), "YN")
    r = dict(
        task=t.name,
        world=w,
        arm=a,
        policy=m,
        history=packed(h),
        answer=c,
        label=y,
        reads=len(h),
        certain=certain,
        correct=ok,
        success=certain and ok,
        early_success=certain and ok and len(h) < t.n,
        early_stop=not certain,
        premature_wrong=not certain and not ok,
        supported_wrong=certain and not ok,
        feedback=feedback,
        adaptive="R" in feedback or "S" in feedback,
        read_adaptive="R" in feedback,
        stop_adaptive="S" in feedback,
        multi=len(h) >= 2,
        all_read=len(h) == t.n,
        extra_reads=extra,
        irrelevant=irr,
        suboptimal=bad,
        regret=regret,
        remaining=tr.cost(s),
        full_answer=forced,
        full_ok=forced == y,
        optimal=tr.cost(tr.all),
    )
    return r, h


def episodes(t, w, book):
    rows = {}
    for a in ARMS:
        for m in ("auto", "gate"):
            r, h = replay(t, w, a, m, book)
            if a == "plain" and m == "auto":
                basic = h
            vals = book.get(state_key(t, a, basic))
            r["on_plain"] = top(vals, "YN")
            r["on_plain_ok"] = r["on_plain"] == r["label"]
            r["on_plain_choice"] = top(vals, legal(t, basic))
            rows[a, m] = r
    assert rows["plain", "auto"]["on_plain"] == rows["plain", "auto"]["answer"]
    return rows
