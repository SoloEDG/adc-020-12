import json
import math
import os
import tempfile
import unittest

from survival import reference, synthdata
from survival.federated import (
    FederationSpec,
    OwnerSpec,
    ShardStore,
    audit_roster,
    compose_scores,
    eligible_roster,
    initial_state,
    roster_report_digest,
)
from survival.federation import OwnerFailure, audit_transport

BINS = 6
CAUSES = 3
ENDS = tuple(float(i) for i in range(1, BINS + 1))


def spec():
    return FederationSpec(
        tuple(
            OwnerSpec(name, cols, has_intercept=(name == synthdata.INTERCEPT_OWNER), has_events=(name == synthdata.EVENT_OWNER))
            for name, cols in synthdata.OWNER_COLUMNS.items()
        ),
        ENDS,
        CAUSES,
    )


def people(count=30, seed=31, padding_every=0):
    rows, _ = synthdata.make_people(seed=seed, count=count, bins=BINS, causes=CAUSES)
    return rows


class Boundary(unittest.TestCase):
    def setUp(self):
        self.spec = spec()
        self.init = synthdata.reference_parameters(BINS, CAUSES)
        self.dir = tempfile.mkdtemp()
        self.people = people(40)
        self.paths = synthdata.write_shards(self.people, self.dir, padding_every=9)

    def test_padding_is_never_eligible(self):
        store = ShardStore(self.spec, "site-b", self.paths["site-b"])
        self.assertGreater(store.padding_rows, 0)
        self.assertTrue(all(rid.startswith("p") for rid, _ in store.roster()))
        self.assertEqual(len(store.roster()), len(self.people))

    def test_missing_owner_excludes_subject_from_round(self):
        other = dict(self.paths)
        other_dir = tempfile.mkdtemp()
        altered = [dict(p) for p in self.people]
        removed = {p["id"] for p in altered[::5]}
        trimmed = [p for p in altered if p["id"] not in removed]
        other = synthdata.write_shards(trimmed, other_dir)
        other["site-c"] = self.paths["site-c"]
        stores = {n: ShardStore(self.spec, n, other[n]) for n in other}
        audit = audit_roster({n: stores[n].roster() for n in stores})
        ids = audit["eligible"]
        self.assertTrue(removed.isdisjoint(ids))
        self.assertEqual(len(ids), len(self.people) - len(removed))
        for rid in removed:
            row = next(r for r in audit["rows"] if r["id"] == rid)
            self.assertEqual(row["reason"], "missing_owner")
            self.assertFalse(row["eligible"])

    def test_revision_mismatch_is_rejected(self):
        dir2 = tempfile.mkdtemp()
        bumped = [dict(p) for p in self.people]
        click = bumped[3]["id"]
        paths = synthdata.write_shards(bumped, dir2)
        with open(paths["site-b"], "a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(id=click, revision=1, x={c: 0.0 for c in synthdata.OWNER_COLUMNS["site-b"]})) + "\n")
        stores = {n: ShardStore(self.spec, n, paths[n]) for n in paths}
        with self.assertRaises(ValueError):
            eligible_roster({n: stores[n].roster() for n in stores})
        audit = audit_roster({n: stores[n].roster() for n in stores})
        row = next(r for r in audit["rows"] if r["id"] == click)
        self.assertEqual(row["reason"], "revision_mismatch")
        self.assertNotIn(click, audit["eligible"])

    def test_foreign_feature_column_rejected(self):
        bad = os.path.join(tempfile.mkdtemp(), "site-a.jsonl")
        with open(bad, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(id="p1", x={"a0": 0.0, "b0": 1.0}, entry=0, exit=1, cause=0)) + "\n")
        with self.assertRaises(ValueError):
            ShardStore(self.spec, "site-a", bad)

    def test_event_owner_is_singular(self):
        with self.assertRaises(ValueError):
            FederationSpec(
                (OwnerSpec("x", ("a0",), has_events=True), OwnerSpec("y", ("b0",), has_events=True, has_intercept=True)),
                ENDS,
                CAUSES,
            )

    def test_intercept_counted_once(self):
        with self.assertRaises(ValueError):
            FederationSpec(
                (OwnerSpec("x", ("a0",), has_intercept=True, has_events=True), OwnerSpec("y", ("b0",), has_intercept=True)),
                ENDS,
                CAUSES,
            )

    def test_owner_state_rejects_foreign_columns(self):
        params, _ = synthdata.owner_payloads(self.init)["site-c"]
        params["a0"] = [[0.0] * CAUSES for _ in range(BINS)]
        with self.assertRaises(ValueError):
            initial_state(self.spec, "site-c", params)

    def test_scores_compose_to_joint_log_rates(self):
        stores = {n: ShardStore(self.spec, n, self.paths[n]) for n in self.paths}
        states = {n: initial_state(self.spec, n, *synthdata.owner_payloads(self.init)[n]) for n in self.paths}
        ids = audit_roster({n: stores[n].roster() for n in stores})["eligible"]
        scores = {n: stores[n].local_score(states[n], ids) for n in stores}
        lam = compose_scores(self.spec, scores)
        central = synthdata.write_central(self.people, os.path.join(self.dir, "central.jsonl"))
        data = reference.prepare(synthdata.read_central(central), CAUSES, ENDS)
        want = reference.joint_log_rates(data, self.init["intercept"], self.init["features"])
        for got, exp in zip(lam, want):
            for a, b in zip(got, exp):
                self.assertLessEqual(abs(a - b), 1e-14)

    def test_arrival_order_is_irrelevant(self):
        stores = {n: ShardStore(self.spec, n, self.paths[n]) for n in self.paths}
        states = {n: initial_state(self.spec, n, *synthdata.owner_payloads(self.init)[n]) for n in self.paths}
        ids = audit_roster({n: stores[n].roster() for n in stores})["eligible"]
        scores = {n: stores[n].local_score(states[n], ids) for n in stores}
        forward = compose_scores(self.spec, scores)
        backward = compose_scores(self.spec, dict(reversed(list(scores.items()))))
        self.assertEqual(forward, backward)

    def test_roster_digest_is_order_independent(self):
        stores = {n: ShardStore(self.spec, n, self.paths[n]) for n in self.paths}
        a = audit_roster({n: stores[n].roster() for n in stores})
        b = audit_roster(dict(reversed(list({n: stores[n].roster() for n in stores}.items()))))
        self.assertEqual(roster_report_digest(a), roster_report_digest(b))


if __name__ == "__main__":
    unittest.main()
