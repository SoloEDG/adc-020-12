"""CLI for vertical federated competing-risks training.

Every owner keeps its own shard; the coordinator never loads one.

Full specification (JSON) gives the input-defined ownership of every feature
column and every parameter column::

    python -m survival.federation_cli --spec spec.json --steps 5

with ``spec.json``::

    {
      "ends": [1, 2, ..., 16],
      "causes": 3,
      "owners": [
        {"name": "site-a", "path": "shards/site-a.jsonl",
         "columns": ["a0", ...], "has_events": true},
        {"name": "site-b", "path": "shards/site-b.jsonl",
         "columns": ["b0", ...], "has_intercept": true}
      ],
      "initial": {"site-b": {"__intercept__": [[...]], ...}}
    }

Quick form::

    python -m survival.federation_cli --shards DIR --owners "site-a:a0..a7=events;site-b:b0..b7=intercept;..."
"""

import argparse
import json
import os

from .federated import FederationSpec, OwnerSpec
from .federation import Federation, audit_transport


def parse_owner_arg(text):
    """``name:c0,c1[,role=...]`` entries separated by ``;``."""

    owners = []
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split("=")
        name, cols = parts[0].split(":", 1)
        roles = parts[1] if len(parts) > 1 else ""
        owners.append(
            OwnerSpec(
                name.strip(),
                tuple(c.strip() for c in cols.split(",") if c.strip()),
                has_intercept="intercept" in roles,
                has_events="events" in roles,
            )
        )
    return tuple(owners)


def load_spec(path):
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    owners = tuple(
        OwnerSpec(
            o["name"],
            tuple(o["columns"]),
            has_intercept=bool(o.get("has_intercept", False)),
            has_events=bool(o.get("has_events", False)),
        )
        for o in raw["owners"]
    )
    spec = FederationSpec(owners, tuple(raw["ends"]), int(raw["causes"]))
    shards = {o["name"]: o["path"] for o in raw["owners"]}
    initial = {}
    bins = spec.bins
    causes = spec.causes
    for od in owners:
        params = {}
        payload = raw.get("initial", {}).get(od.name, {})
        for c in od.columns:
            params[c] = payload.get(c, [[0.0] * causes for _ in range(bins)])
        if od.has_intercept:
            params["__intercept__"] = payload.get("__intercept__", [[-3.0] * causes for _ in range(bins)])
        initial[od.name] = (params, payload.get("momentum", {}))
    return spec, shards, initial


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", help="JSON federation specification")
    p.add_argument("--shards", help="directory of owner shards (quick form)")
    p.add_argument("--owners", help="quick-form owner layout")
    p.add_argument("--ends", default="1,2,4,8")
    p.add_argument("--causes", type=int, default=2)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--momentum", type=float, default=0.8)
    p.add_argument("--checkpoint", help="directory for per-owner committed state")
    p.add_argument("--start-method", default="spawn")
    p.add_argument("--predict", help="comma-separated subject ids for a cutoff prediction")
    p.add_argument("--stop", type=float)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    if a.spec:
        spec, shards, initial = load_spec(a.spec)
    else:
        if not (a.shards and a.owners):
            p.error("either --spec or both --shards and --owners are required")
        owners = parse_owner_arg(a.owners)
        spec = FederationSpec(owners, tuple(float(x) for x in a.ends.split(",")), a.causes)
        shards = {o.name: os.path.join(a.shards, f"{o.name}.jsonl") for o in owners}
        initial = {}
        for od in owners:
            params = {c: [[0.0] * spec.causes for _ in range(spec.bins)] for c in od.columns}
            if od.has_intercept:
                params["__intercept__"] = [[-3.0] * spec.causes for _ in range(spec.bins)]
            initial[od.name] = (params, {})

    fed = Federation(spec, shards, initial, lr=a.lr, momentum=a.momentum, ckpt_dir=a.checkpoint,
                     start_method=a.start_method)
    ready = fed.start()
    reports = []
    try:
        for step in range(1, a.steps + 1):
            reports.append(fed.run_round(step))
        prediction = None
        if a.predict:
            ids = [x for x in a.predict.split(",") if x]
            stop = a.stop if a.stop is not None else spec.ends[-1]
            prediction = fed.predict(ids, 0.0, stop)
        violations = audit_transport(fed.log, spec)
    finally:
        fed.shutdown(export=False)

    output = dict(
        owners={n: dict(subjects=ready[n]["subjects"], padding=ready[n]["padding"],
                        has_intercept=spec.owner(n).has_intercept, has_events=spec.owner(n).has_events) for n in ready},
        steps=[dict(step=r["step"], loss=r["loss"], version=r["version"], base_version=r["base_version"],
                    subjects=r["subjects"], mass=r["mass"], roster_digest=r["roster_digest"],
                    roster_report_digest=r["roster_report_digest"], ends=r["ends"],
                    elapsed_seconds=r["elapsed_seconds"]) for r in reports],
        prediction=prediction,
        boundary=dict(violations=violations, envelopes=len(fed.log.messages)),
        startup_seconds=fed.startup_seconds,
    )
    print(json.dumps(output, indent=2 if a.json else None, allow_nan=False))
    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
