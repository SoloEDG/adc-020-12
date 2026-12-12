import json
import math
import os
import tempfile
import unittest

from survival import reference, synthdata
from survival.federated import FederationSpec, OwnerSpec, digest
from survival.federation import Federation, OwnerFailure, ProtocolError, audit_transport

BINS = 5
CAUSES = 3
ENDS = tuple(float(i) for i in range(1, BINS + 1))


def make_spec():
    return FederationSpec(
        tuple(
            OwnerSpec(name, cols, has_intercept=(name == synthdata.INTERCEPT_OWNER), has_events=(name == synthdata.EVENT_OWNER))
            for name, cols in synthdata.OWNER_COLUMNS.items()
        ),
        ENDS,
        CAUSES,
    )


def expected_owner_state(flat, owner, version):
    """Expected live rows for one owner after a whole-cohort update."""

    cols = synthdata.OWNER_COLUMNS[owner]
    out = dict(version=version)
    out["features"] = [[list(flat["features"][c][b]) for b in range(BINS)] for c in cols]
    out["momentum"] = [[list(flat["momentum"][c][b]) for b in range(BINS)] for c in cols]
    if owner == synthdata.INTERCEPT_OWNER:
        out["intercept"] = [list(r) for r in flat["intercept"]]
        out["intercept_momentum"] = [list(r) for r in flat["intercept_momentum"]]
    return out


class ProcessFederation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.people, _ = synthdata.make_people(seed=31, count=120, bins=BINS, causes=CAUSES)
        cls.paths = synthdata.write_shards(cls.people, cls.dir, padding_every=11)
        cls.central = synthdata.write_central(cls.people, os.path.join(cls.dir, "central.jsonl"))
        cls.data = reference.prepare(synthdata.read_central(cls.central), CAUSES, ENDS)
        cls.init = synthdata.reference_parameters(BINS, CAUSES)
        cls.ckpt = tempfile.mkdtemp()

    def new_federation(self):
        fed = Federation(make_spec(), self.paths, synthdata.owner_payloads(self.init), lr=0.05, momentum=0.8,
                         ckpt_dir=tempfile.mkdtemp(), start_method="spawn")
        fed.start()
        self.addCleanup(fed.shutdown, False)
        return fed

    def test_round_matches_whole_cohort(self):
        fed = self.new_federation()
        reports = [fed.run_round(step) for step in (1, 2, 3)]
        live = fed.export()
        beta, bvel, feats, fvel, hist = reference.train(self.data, self.init["intercept"], self.init["features"], 3,
                                                        lr=0.05, momentum=0.8)
        for step in range(3):
            self.assertLessEqual(abs(reports[step]["loss"] - hist[step]["loss"]), 1e-12)
        flat = dict(
            intercept=beta,
            intercept_momentum=bvel,
            features=feats,
            momentum=fvel,
        )
        version = reports[-1]["version"]
        for name in synthdata.OWNER_COLUMNS:
            want = expected_owner_state(flat, name, version)
            self.assertEqual(live[name]["version"], version)
            for j, col in enumerate(synthdata.OWNER_COLUMNS[name]):
                for b in range(BINS):
                    for c in range(CAUSES):
                        self.assertLessEqual(abs(live[name]["features"][j][b][c] - want["features"][j][b][c]), 1e-12)
                        self.assertLessEqual(abs(live[name]["momentum"][j][b][c] - want["momentum"][j][b][c]), 1e-12)
            if name == synthdata.INTERCEPT_OWNER:
                for b in range(BINS):
                    for c in range(CAUSES):
                        self.assertLessEqual(abs(live[name]["intercept"][b][c] - want["intercept"][b][c]), 1e-12)
                        self.assertLessEqual(
                            abs(live[name]["intercept_momentum"][b][c] - want["intercept_momentum"][b][c]), 1e-12
                        )

    def test_prediction_matches_whole_cohort(self):
        fed = self.new_federation()
        for step in (1, 2, 3):
            fed.run_round(step)
        ids = [p["id"] for p in self.people]
        got = fed.predict(ids, 0.0, float(BINS))
        beta, _, feats, _, _ = reference.train(self.data, self.init["intercept"], self.init["features"], 3, lr=0.05, momentum=0.8)
        lam = reference.joint_log_rates(self.data, beta, feats)
        want = reference.population_predict(self.data, lam, 0.0, float(BINS))
        self.assertLessEqual(abs(got["survival"] - want["survival"]), 1e-12)
        for a, b in zip(got["incidence"], want["incidence"]):
            self.assertLessEqual(abs(a - b), 1e-12)
        self.assertLessEqual(abs(sum(got["incidence"]) + got["survival"] - 1.0), 1e-12)

    def test_partial_window_prediction_matches_whole_cohort(self):
        fed = self.new_federation()
        for step in (1, 2):
            fed.run_round(step)
        ids = [p["id"] for p in self.people]
        got = fed.predict(ids, 2.0, float(BINS))
        beta, _, feats, _, _ = reference.train(self.data, self.init["intercept"], self.init["features"], 2, lr=0.05, momentum=0.8)
        lam = reference.joint_log_rates(self.data, beta, feats)
        want = reference.population_predict(self.data, lam, 2.0, float(BINS))
        self.assertLessEqual(abs(got["survival"] - want["survival"]), 1e-12)
        for a, b in zip(got["incidence"], want["incidence"]):
            self.assertLessEqual(abs(a - b), 1e-12)
        self.assertEqual(got["duration"][0], 0.0)
        self.assertEqual(got["duration"][1], 0.0)
        self.assertEqual(got["duration"][2], 1.0)

    def test_transport_audit_has_no_violations(self):
        fed = self.new_federation()
        fed.run_round(1)
        fed.run_round(2)
        fed.probe(states_only=True)
        self.assertEqual(audit_transport(fed.log, fed.spec), [])
        ops = set(fed.log.operations())
        for op in ("prepare", "roster", "score", "scores", "event", "event_side", "stage", "staged", "commit", "committed"):
            self.assertIn(op, ops)
        for entry in fed.log.envelopes():
            if entry["op"] == "export_reply":
                # explicit audit/checkpoint handover, never live protocol traffic
                continue
            self.assertNotIn("features", entry["keys"])
            self.assertNotIn("gradient", entry["keys"])
            self.assertNotIn("entry", entry["keys"])
            self.assertNotIn("exit", entry["keys"])
            self.assertNotIn("cause", entry["keys"])

    def test_arrival_permutation_same_result(self):
        a = self.new_federation()
        b = self.new_federation()
        ra = [a.run_round(step) for step in (1, 2)]
        rb = [b.run_round(step, arrival=["site-d", "site-c", "site-a", "site-b"]) for step in (1, 2)]
        self.assertEqual([r["version"] for r in ra], [r["version"] for r in rb])
        self.assertEqual([r["loss"] for r in ra], [r["loss"] for r in rb])
        self.assertEqual(rb[0]["stage_arrival"], ["site-d", "site-c", "site-a", "site-b"])
        la = a.export()
        lb = b.export()
        for name in la:
            self.assertEqual(la[name]["fingerprint"], lb[name]["fingerprint"])

    def test_failure_before_commit_is_not_visible(self):
        fed = self.new_federation()
        first = fed.run_round(1)
        ids = [p["id"] for p in self.people]
        before = fed.predict(ids, 0.0, float(BINS))
        with self.assertRaises(OwnerFailure):
            fed.run_round(2, abort_after_stage=True)
        self.assertEqual({v for v in fed.probe(states_only=True).values()}, {first["version"]})
        for name, reply in fed.staged_view().items():
            self.assertIsNone(reply["staged"], name)
            self.assertEqual(reply["committed"], first["version"])
        after = fed.predict(ids, 0.0, float(BINS))
        self.assertEqual(before["survival"], after["survival"])
        self.assertEqual(before["incidence"], after["incidence"])
        # retry succeeds from the same base and matches uninterrupted training
        retried = fed.run_round(2)
        self.assertEqual(retried["base_version"], first["version"])
        uninterrupted = self.new_federation()
        uninterrupted.run_round(1)
        plain = uninterrupted.run_round(2)
        self.assertEqual(retried["version"], plain["version"])
        self.assertEqual(retried["loss"], plain["loss"])

    def test_each_failure_stage_is_invisible_and_retryable(self):
        for stage in ("rosters", "score", "event", "stage"):
            with self.subTest(stage=stage):
                fed = self.new_federation()
                first = fed.run_round(1)
                ids = [p["id"] for p in self.people]
                before = fed.predict(ids, 0.0, float(BINS))
                target = "site-a" if stage == "event" else "site-b"
                with self.assertRaises(OwnerFailure):
                    fed.run_round(2, fail_at=target, fail_stage=stage)
                self.assertEqual({v for v in fed.probe(states_only=True).values()}, {first["version"]})
                self.assertEqual(fed.staged_view()["site-b"]["staged"], None)
                self.assertEqual(before, fed.predict(ids, 0.0, float(BINS)))
                retried = fed.run_round(2)
                clean = self.new_federation()
                clean.run_round(1)
                want = clean.run_round(2)
                self.assertEqual(retried["version"], want["version"])
                self.assertEqual(retried["loss"], want["loss"])

    def test_restart_owner_cannot_mix_versions(self):
        fed = self.new_federation()
        fed.run_round(1)
        with self.assertRaises(OwnerFailure):
            fed.run_round(2, fail_at="site-c")
        self.assertEqual(len({v for v in fed.probe(states_only=True).values()}), 1)
        base = next(iter(fed.probe(states_only=True).values()))
        reply = fed.restart_owner("site-c")
        self.assertEqual(reply["version"], base)
        restarted = fed.run_round(2)
        plain = self.new_federation()
        plain.run_round(1)
        want = plain.run_round(2)
        self.assertEqual(restarted["base_version"], want["base_version"])
        self.assertEqual(restarted["version"], want["version"])
        self.assertEqual(restarted["loss"], want["loss"])
        self.assertEqual(fed.probe(states_only=True), plain.probe(states_only=True))

    def test_interrupted_retry_does_not_reuse_stale_intermediate(self):
        """A failed round leaves no intermediate that the next round can reuse."""

        fed = self.new_federation()
        fed.run_round(1)
        clean = self.new_federation()
        clean.run_round(1)
        with self.assertRaises(OwnerFailure):
            fed.run_round(2, abort_after_stage=True)
        self.assertEqual(fed.staged_view.__self__ and {v["staged"] for v in fed.staged_view().values()}, {None})
        got = fed.run_round(2)
        want = clean.run_round(2)
        self.assertEqual(got["roster_digest"], want["roster_digest"])
        self.assertEqual(got["version"], want["version"])
        self.assertEqual(got["loss"], want["loss"])

    def test_identity_mismatch_detected(self):
        """An identity held by only one owner never joins the round."""

        directory = tempfile.mkdtemp()
        paths = synthdata.write_shards(self.people, directory)
        ghost_id = "ghost-0001"
        with open(paths["site-d"], "a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(id=ghost_id, revision=0, x={c: 0.0 for c in synthdata.OWNER_COLUMNS["site-d"]})) + "\n")
        fed = Federation(make_spec(), paths, synthdata.owner_payloads(self.init), lr=0.05, momentum=0.8,
                         ckpt_dir=tempfile.mkdtemp(), start_method="spawn")
        fed.start()
        self.addCleanup(fed.shutdown, False)
        report = fed.run_round(1)
        self.assertNotIn(ghost_id, report["roster"])
        ghost = report["roster_report"][ghost_id]
        self.assertEqual(ghost["reason"], "missing_owner")
        self.assertFalse(ghost["eligible"])
        self.assertEqual(ghost["holders"], ["site-d"])
        self.assertEqual(report["subjects"], len(self.people))
        # the whole-cohort result is unaffected by the stray identity
        plain = self.new_federation()
        want = plain.run_round(1)
        self.assertEqual(report["version"], want["version"])
        self.assertEqual(report["loss"], want["loss"])

    def test_stale_local_checkpoint_cannot_mix_versions(self):
        """An owner restarted from an old checkpoint blocks the round."""

        ckpt = tempfile.mkdtemp()
        fed = Federation(make_spec(), self.paths, synthdata.owner_payloads(self.init), lr=0.05, momentum=0.8,
                         ckpt_dir=ckpt, start_method="spawn")
        fed.start()
        self.addCleanup(fed.shutdown, False)
        first = fed.run_round(1)
        stale_path = os.path.join(ckpt, "site-c.state.json")
        fresh = stale_path + ".keep"
        os.replace(stale_path, fresh)

        import survival.federation as fedmod
        from survival.federated import OwnerState, initial_state

        params, momentum = synthdata.owner_payloads(self.init)["site-c"]
        fedmod._save_local(stale_path, initial_state(make_spec(), "site-c", params, momentum))
        fed.restart_owner("site-c")
        with self.assertRaises(ProtocolError):
            fed.run_round(2)
        self.assertEqual(fed.probe(states_only=True)["site-a"], first["version"])
        self.assertEqual(fed.probe(states_only=True)["site-c"], "v0")
        os.replace(fresh, stale_path)
        fed.restart_owner("site-c")
        retried = fed.run_round(2)
        self.assertEqual(retried["base_version"], first["version"])
        self.assertEqual(fed.probe(states_only=True)["site-c"], retried["version"])

    def test_real_owner_crash_mid_round_is_invisible(self):
        """A genuinely dead owner process leaves no visible update, and a
        restarted owner retries from the same committed base."""

        ckpt = tempfile.mkdtemp()
        fed = Federation(make_spec(), self.paths, synthdata.owner_payloads(self.init), lr=0.05, momentum=0.8,
                         ckpt_dir=ckpt, start_method="spawn")
        fed.start(crash_on="score")  # every owner dies on its first score request
        self.addCleanup(fed.shutdown, False)
        ids = [p["id"] for p in self.people]
        with self.assertRaises(OwnerFailure):
            fed.run_round(1)
        for owner in fed.owners.values():
            owner.process.join(timeout=5)
        self.assertFalse(fed.owners["site-b"].alive())
        # nothing was committed; any owner still running holds v0 and no stage
        surviving = 0
        for name, owner in fed.owners.items():
            if not owner.alive():
                continue
            try:
                owner.send(dict(op="staged_versions"))
                reply = json.loads(owner.conn.recv())
            except (BrokenPipeError, EOFError):
                continue
            surviving += 1
            self.assertEqual(reply["committed"], "v0")
            self.assertIsNone(reply["staged"])
        for name in list(fed.owners):
            fed.restart_owner(name)
        report = fed.run_round(1)
        clean = self.new_federation()
        want = clean.run_round(1)
        self.assertEqual(report["version"], want["version"])
        self.assertEqual(report["loss"], want["loss"])
        self.assertEqual(fed.predict(ids, 0.0, float(BINS))["survival"], clean.predict(ids, 0.0, float(BINS))["survival"])

    def test_owner_rejects_foreign_base_version(self):
        """A round proposal tagged with an old base is refused by the owner."""

        fed = self.new_federation()
        fed.run_round(1)
        base = next(iter(fed.probe(states_only=True).values()))
        ids = [p["id"] for p in self.people]
        fed._send("site-b", dict(op="score", round=99, base="stale-version", ids=ids))
        raw = fed.owners["site-b"].conn.recv()
        reply = json.loads(raw)
        self.assertEqual(reply["op"], "error")
        self.assertEqual(reply["code"], "version")
        self.assertEqual(reply["version"], base)

    def test_duplicate_identity_rejected(self):
        directory = tempfile.mkdtemp()
        paths = synthdata.write_shards(self.people, directory)
        with open(paths["site-b"], "a", encoding="utf-8") as fh:
            dup = dict(id=self.people[0]["id"], revision=0,
                       x={c: 0.0 for c in synthdata.OWNER_COLUMNS["site-b"]})
            fh.write(json.dumps(dup) + "\n")
        with self.assertRaises(ValueError):
            from survival.federated import ShardStore
            ShardStore(make_spec(), "site-b", paths["site-b"])


class TransportAuditRejects(unittest.TestCase):
    """Negative controls: the audit must catch boundary violations."""

    def entry(self, op, keys, shape=None):
        return dict(serial=0, direction="recv", sender="site-a", receiver="coordinator", op=op, seconds=0.0,
                    keys=tuple(sorted(keys)), bytes=1, shape=shape)

    def test_rejects_raw_feature_row(self):
        from survival.federation import TransportLog

        log = TransportLog()
        log.messages.append(self.entry("scores", {"op", "owner", "round", "base", "ids", "scores", "digest"},
                                       {"scores": ("list", 1, {"a0": "num", "a1": "num"})}))
        self.assertTrue(audit_transport(log))

    def test_rejects_forbidden_field(self):
        from survival.federation import TransportLog

        log = TransportLog()
        log.messages.append(self.entry("scores", {"op", "owner", "round", "base", "ids", "scores", "features"}))
        self.assertTrue(audit_transport(log))

    def test_rejects_undeclared_operation(self):
        from survival.federation import TransportLog

        log = TransportLog()
        log.messages.append(self.entry("dump_shard", {"op"}))
        self.assertTrue(audit_transport(log))

    def test_accepts_declared_shapes(self):
        from survival.federation import TransportLog

        log = TransportLog()
        log.messages.append(self.entry("scores", {"op", "owner", "round", "base", "ids", "scores", "digest"},
                                       {"scores": ("list", 3, ("list", 48, "num"))}))
        log.messages.append(self.entry("event_side", {"op", "owner", "round", "base", "loss_sum", "mass", "factors"},
                                       {"factors": ("list", 3, ("list", 48, "num"))}))
        self.assertEqual(audit_transport(log), [])


if __name__ == "__main__":
    unittest.main()
