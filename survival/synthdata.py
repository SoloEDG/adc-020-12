"""Deterministic synthetic data for the vertical-federation benchmark.

Columns are split across institutions so no owner ever holds a person's whole
feature vector.  Exactly one owner also keeps entry/exit/cause (the only
event/censoring records); exactly one owner owns the common intercept column.

Generate with ``python -m survival.benchmark --emit-data DIR``.
"""

import json
import math
import os
import random

OWNER_COLUMNS = {
    "site-a": ("a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"),
    "site-b": ("b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7"),
    "site-c": ("c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"),
    "site-d": ("d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7"),
}
EVENT_OWNER = "site-a"
INTERCEPT_OWNER = "site-b"


def _truth(rng, bins, causes):
    truth = {}
    for name, cols in OWNER_COLUMNS.items():
        truth[name] = {c: [[rng.uniform(-0.45, 0.45) for _ in range(causes)] for _ in range(bins)] for c in cols}
    truth["__intercept__"] = [[rng.uniform(-3.2, -2.2) for _ in range(causes)] for _ in range(bins)]
    return truth


def make_people(seed=31, count=2000, bins=16, causes=3, rng=None):
    rng = rng or random.Random(seed)
    truth = _truth(rng, bins, causes)
    people = []
    for i in range(count):
        entry = rng.choice([0.0, 0.0, round(rng.uniform(0.0, 0.25 * bins), 6)])
        feats = {name: [round(rng.gauss(0.0, 1.0), 6) for _ in cols] for name, cols in OWNER_COLUMNS.items()}
        rate = []
        for b in range(bins):
            row = []
            for k in range(causes):
                s = truth["__intercept__"][b][k]
                for name, cols in OWNER_COLUMNS.items():
                    s += math.fsum(feats[name][j] * truth[name][c][b][k] for j, c in enumerate(cols))
                row.append(math.exp(s))
            rate.append(row)
        follow = min(float(bins), entry + rng.uniform(2.0, 12.0))
        u = rng.random()
        target = -math.log(u) if u > 0 else math.inf
        acc = 0.0
        cause = 0
        exit_time = follow
        for b in range(int(entry), bins):
            lo = max(entry, float(b))
            hi = min(follow, float(b + 1))
            if hi <= lo:
                continue
            span = hi - lo
            total = math.fsum(rate[b])
            step = total * span
            if acc + step >= target and total > 0:
                exit_time = lo + (target - acc) / total
                pick = rng.random() * total
                run = 0.0
                cause = causes
                for k in range(causes):
                    run += rate[b][k]
                    if pick <= run:
                        cause = k + 1
                        break
                break
            acc += step
        exit_time = round(min(exit_time, float(bins)), 6)
        if exit_time <= entry:
            exit_time = round(min(entry + 0.001, float(bins)), 6)
        people.append(
            dict(
                id=f"p{i:05d}",
                entry=round(entry, 6),
                exit=exit_time,
                cause=int(cause),
                weight=round(rng.choice([1.0, 1.0, 1.0, 2.0, 0.5]), 3),
                features=feats,
            )
        )
    return people, truth


def write_shards(people, directory, padding_every=0):
    """Write one private NDJSON shard per owner.

    ``padding_every`` inserts an identity-free padding line after each block of
    real rows; padding lines are never eligible for any round.
    """

    os.makedirs(directory, exist_ok=True)
    paths = {}
    for name, cols in OWNER_COLUMNS.items():
        path = os.path.join(directory, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for i, person in enumerate(people):
                row = dict(id=person["id"], revision=0, x={c: person["features"][name][j] for j, c in enumerate(cols)})
                if name == EVENT_OWNER:
                    row.update(entry=person["entry"], exit=person["exit"], cause=person["cause"], weight=person["weight"])
                fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
                if padding_every and i % padding_every == padding_every - 1:
                    fh.write(json.dumps({"padding": True}) + "\n")
        paths[name] = path
    return paths


def write_central(people, path):
    with open(path, "w", encoding="utf-8") as fh:
        for person in people:
            row = dict(id=person["id"], entry=person["entry"], exit=person["exit"], cause=person["cause"], weight=person["weight"])
            for name, cols in OWNER_COLUMNS.items():
                for j, c in enumerate(cols):
                    row[c] = person["features"][name][j]
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    return path


def read_central(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rows.append(json.loads(line))
    return rows


def reference_parameters(bins=16, causes=3):
    """A shared starting point, flat by column; helpers split it per owner."""

    return dict(
        intercept=[[-3.0 for _ in range(causes)] for _ in range(bins)],
        features={
            c: [[0.05 * ((j + 1) % 3 - 1) for _ in range(causes)] for _ in range(bins)]
            for name, cols in OWNER_COLUMNS.items()
            for j, c in enumerate(cols)
        },
    )


def owner_payloads(init):
    """Split flat starting parameters into each owner's private payload."""

    out = {}
    for name, cols in OWNER_COLUMNS.items():
        params = {c: init["features"][c] for c in cols}
        if name == INTERCEPT_OWNER:
            params["__intercept__"] = init["intercept"]
        out[name] = (params, {})
    return out
