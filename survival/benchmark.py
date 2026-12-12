"""End-to-end benchmark for vertical federated competing-risks training.

Runs 4 real owner processes on 2000 subjects / 16 intervals / 3 causes with 8
feature columns per owner, five full update rounds, and reports:

* per-round wall clock for the federated protocol and the quoted median,
* peak resident memory per node,
* the communication and start-up cost separately from the compute cost,
* the reference cost of the same work computed independently per subject and
  then merged legally (whole-cohort centralized training),
* numerical agreement between the two paths,
* transport-boundary audit, identity-report audit and the committed-visibility
  checks.

Usage::

    python -m survival.benchmark                 # full run
    python -m survival.benchmark --quick         # fewer subjects, still real procs
    python -m survival.benchmark --emit-data DIR # write the private shards only
"""

import argparse
import json
import math
import os
import shutil
import statistics
import sys
import tempfile
import time

from . import reference, synthdata
from .federated import FederationSpec, OwnerSpec, digest
from .federation import Federation, OwnerFailure, ProtocolError, audit_transport


def build_spec(ends, causes):
    return FederationSpec(
        tuple(
            OwnerSpec(name, cols, has_intercept=(name == synthdata.INTERCEPT_OWNER), has_events=(name == synthdata.EVENT_OWNER))
            for name, cols in synthdata.OWNER_COLUMNS.items()
        ),
        tuple(ends),
        causes,
    )


def _rss_kb():
    try:
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:  # pragma: no cover
        return 0


def run(args):
    ends = tuple(float(t) for t in range(1, args.bins + 1))
    causes = args.causes
    spec = build_spec(ends, causes)

    work = tempfile.mkdtemp(prefix="adc020-bench-")
    try:
        people, truth = synthdata.make_people(seed=args.seed, count=args.subjects, bins=args.bins, causes=causes)
        paths = synthdata.write_shards(people, os.path.join(work, "shards"), padding_every=args.padding_every)
        central_path = synthdata.write_central(people, os.path.join(work, "central.jsonl"))
        rows = synthdata.read_central(central_path)
        data = reference.prepare(rows, causes, ends)
        init = synthdata.reference_parameters(args.bins, causes)
        payloads = synthdata.owner_payloads(init)
        ids = [p["id"] for p in people]

        result = dict(
            config=dict(seed=args.seed, subjects=args.subjects, bins=args.bins, causes=causes, owners=len(spec.owners),
                        columns_per_owner=8, steps=args.steps, lr=args.lr, momentum=args.momentum,
                        padding_every=args.padding_every),
        )

        # --- federated run (real processes) -------------------------
        fed = Federation(spec, paths, payloads, lr=args.lr, momentum=args.momentum, ckpt_dir=os.path.join(work, "ckpt"),
                         start_method=args.start_method)
        start_begin = time.perf_counter()
        fed.start()
        startup = time.perf_counter() - start_begin
        rounds = []
        compute_seconds = []
        try:
            for step in range(1, args.steps + 1):
                t = time.perf_counter()
                report = fed.run_round(step)
                elapsed = time.perf_counter() - t
                rounds.append(dict(step=step, seconds=elapsed, loss=report["loss"], version=report["version"],
                                   base_version=report["base_version"], subjects=report["subjects"],
                                   mass=report["mass"], roster_digest=report["roster_digest"],
                                   roster_report_digest=report["roster_report_digest"],
                                   padding=report["padding"], score_arrival=report["score_arrival"],
                                   stage_arrival=report["stage_arrival"], ends=report["ends"],
                                   stage_seconds=report["elapsed_seconds_by_stage"],
                                   communication_bytes=report["communication_bytes"]))
                compute_seconds.append(elapsed)
            live = fed.export()
            federal_peak_kb = int(live[sorted(live)[0]]["peak_rss_kb"])
            peak_per_owner = {n: int(live[n]["peak_rss_kb"]) for n in live}
            predictions = {}
            for cutoff in sorted({float(args.bins), float(args.bins // 2), float(args.bins // 4) or 1.0}):
                predictions[str(cutoff)] = fed.predict(ids, 0.0, cutoff)
            violations = audit_transport(fed.log, spec)
            log = fed.log
        finally:
            fed.shutdown(export=False)

        # --- reference: independent per-object compute, legally merged -----
        t = time.perf_counter()
        beta, bvel, feats, fvel, hist = reference.train(data, init["intercept"], init["features"], args.steps,
                                                        lr=args.lr, momentum=args.momentum)
        reference_train_seconds = time.perf_counter() - t
        reference_peak_kb = _rss_kb()
        lam = reference.joint_log_rates(data, beta, feats)
        reference_predictions = {}
        for cutoff in sorted({float(args.bins), float(args.bins // 2), float(args.bins // 4) or 1.0}):
            reference_predictions[str(cutoff)] = reference.population_predict(data, lam, 0.0, cutoff)

        # --- agreement -----------------------------------------------------
        loss_errors = [abs(rounds[i]["loss"] - hist[i]["loss"]) for i in range(args.steps)]
        param_error = 0.0
        for name in synthdata.OWNER_COLUMNS:
            for j, col in enumerate(synthdata.OWNER_COLUMNS[name]):
                for b in range(args.bins):
                    for c in range(causes):
                        param_error = max(param_error, abs(live[name]["features"][j][b][c] - feats[col][b][c]))
                        param_error = max(param_error, abs(live[name]["momentum"][j][b][c] - fvel[col][b][c]))
        for b in range(args.bins):
            for c in range(causes):
                param_error = max(param_error, abs(live[synthdata.INTERCEPT_OWNER]["intercept"][b][c] - beta[b][c]))
                param_error = max(param_error, abs(live[synthdata.INTERCEPT_OWNER]["intercept_momentum"][b][c] - bvel[b][c]))
        predict_errors = {}
        for key, got in predictions.items():
            want = reference_predictions[key]
            predict_errors[key] = dict(
                survival=abs(got["survival"] - want["survival"]),
                incidence=max(abs(a - b) for a, b in zip(got["incidence"], want["incidence"])),
            )

        # --- communication vs compute -------------------------------------
        send_bytes = sum(m["bytes"] for m in log.messages if m["direction"] == "send")
        recv_bytes = sum(m["bytes"] for m in log.messages if m["direction"] == "recv")
        protocol_seconds = sum(compute_seconds)

        result.update(
            startup_seconds=startup,
            rounds=rounds,
            median_round_seconds=statistics.median(compute_seconds) if compute_seconds else None,
            protocol_total_seconds=protocol_seconds,
            communication=dict(
                bytes_sent=send_bytes,
                bytes_received=recv_bytes,
                messages=len(log.messages),
                operations=_count_ops(log),
                bytes_sent_note="coordinator->owner envelopes only",
            ),
            peak_memory_kb=dict(per_owner=peak_per_owner, coordinator=None, reference_process=reference_peak_kb),
            reference=dict(
                train_seconds=reference_train_seconds,
                per_step_seconds=reference_train_seconds / args.steps,
                total_seconds=reference_train_seconds,
                peak_kb=reference_peak_kb,
                subjects=len(people),
                model="independent per-object compute then legal merge (whole-cohort)",
            ),
            agreement=dict(loss=loss_errors, parameters=param_error, prediction=predict_errors),
            boundary=dict(violations=violations),
            visible_rounds=[r["version"] for r in rounds],
        )
        result["checks"] = _run_checks(args, work, people, paths, spec, payloads, ends, causes, rounds, result)

        # The reference is the same data boundary computed independently for
        # every object and then legally merged; the federated *compute* path is
        # compared against it.  Transport and start-up are reported separately.
        budget = reference_train_seconds
        result["cost_comparison"] = dict(
            federated_median_round_seconds=result["median_round_seconds"],
            reference_total_seconds=reference_train_seconds,
            federated_total_seconds=protocol_seconds,
            median_at_or_below_reference=bool(result["median_round_seconds"] is not None
                                              and result["median_round_seconds"] <= budget),
        )
        return result
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)


def _count_ops(log):
    counts = {}
    for m in log.messages:
        counts[m["op"]] = counts.get(m["op"], 0) + 1
    return counts


def _run_checks(args, work, people, paths, spec, payloads, ends, causes, rounds, result):
    """The three required verifications, run as part of the benchmark."""

    checks = {}
    # 1. transport content respects the boundary
    checks["transport"] = dict(passed=not result["boundary"]["violations"], violations=result["boundary"]["violations"])

    # 2. identity mismatch detectable and excluded
    import json as _json

    ghost_dir = tempfile.mkdtemp(dir=work)
    ghost_paths = synthdata.write_shards(people, ghost_dir)
    ghost = "ghost-sentinel"
    with open(ghost_paths["site-d"], "a", encoding="utf-8") as fh:
        fh.write(_json.dumps(dict(id=ghost, revision=0, x={c: 0.0 for c in synthdata.OWNER_COLUMNS["site-d"]})) + "\n")
    fed = Federation(spec, ghost_paths, payloads, lr=args.lr, momentum=args.momentum, start_method=args.start_method)
    fed.start()
    try:
        report = fed.run_round(1)
        checks["identity"] = dict(
            ghost_excluded=ghost not in report["roster"],
            reason=report["roster_report"][ghost]["reason"],
            holders=report["roster_report"][ghost]["holders"],
            subjects=report["subjects"],
            expected_subjects=len(people),
        )
        checks["identity"]["passed"] = (
            checks["identity"]["ghost_excluded"]
            and checks["identity"]["reason"] == "missing_owner"
            and checks["identity"]["subjects"] == len(people)
        )
    finally:
        fed.shutdown(False)

    # 3. visibility before/after an interruption
    fed = Federation(spec, paths, payloads, lr=args.lr, momentum=args.momentum, start_method=args.start_method)
    fed.start()
    ids = [p["id"] for p in people]
    try:
        first = fed.run_round(1)
        before = fed.predict(ids, 0.0, float(args.bins))
        observed = {}

        def peek(states):
            observed["during_stage"] = dict(states)

        try:
            fed.run_round(2, abort_after_stage=True, before_commit=peek)
        except OwnerFailure:
            pass
        # also verify the three other failure points leave nothing visible
        stage_results = {}
        for stage in ("rosters", "score", "event", "stage"):
            stage_fed = Federation(spec, paths, payloads, lr=args.lr, momentum=args.momentum,
                                   start_method=args.start_method)
            stage_fed.start()
            try:
                base_report = stage_fed.run_round(1)
                mid = stage_fed.predict(ids, 0.0, float(args.bins))
                target = "site-a" if stage == "event" else "site-b"
                try:
                    stage_fed.run_round(2, fail_at=target, fail_stage=stage)
                    raised = False
                except OwnerFailure:
                    raised = True
                held = {v for v in stage_fed.probe(states_only=True).values()}
                after_stage = stage_fed.predict(ids, 0.0, float(args.bins))
                retry = stage_fed.run_round(2)
                stage_results[stage] = dict(
                    raised=raised,
                    version_held=sorted(held) == [base_report["version"]],
                    prediction_unchanged=mid["survival"] == after_stage["survival"] and mid["incidence"] == after_stage["incidence"],
                    retry_base_ok=retry["base_version"] == base_report["version"],
                )
            finally:
                stage_fed.shutdown(False)
        after = fed.predict(ids, 0.0, float(args.bins))
        staged = fed.staged_view()
        checks["visibility"] = dict(
            pre_abort_versions=first["version"],
            during_stage_versions=observed.get("during_stage"),
            committed_versions={n: staged[n]["committed"] for n in staged},
            staged_after_abort={n: staged[n]["staged"] for n in staged},
            prediction_before=before["survival"],
            prediction_after=after["survival"],
            failure_stages=stage_results,
        )
        checks["visibility"]["passed"] = (
            before["survival"] == after["survival"]
            and before["incidence"] == after["incidence"]
            and all(staged[n]["staged"] is None for n in staged)
            and all(staged[n]["committed"] == first["version"] for n in staged)
            and observed.get("during_stage") == {n: first["version"] for n in fed.owners}
            and all(r["raised"] and r["version_held"] and r["prediction_unchanged"] and r["retry_base_ok"]
                    for r in stage_results.values())
        )
        retried = fed.run_round(2)
        checks["visibility"]["retry_version"] = retried["version"]
        checks["visibility"]["retry_loss"] = retried["loss"]
    finally:
        fed.shutdown(False)

    # retry equivalence against an uninterrupted run
    fed = Federation(spec, paths, payloads, lr=args.lr, momentum=args.momentum, start_method=args.start_method)
    fed.start()
    try:
        fed.run_round(1)
        got2 = fed.run_round(2)
        checks["visibility"]["retry_matches_uninterrupted"] = got2["version"] == checks["visibility"]["retry_version"]
    finally:
        fed.shutdown(False)
    checks["visibility"]["passed"] = checks["visibility"]["passed"] and checks["visibility"]["retry_matches_uninterrupted"]
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--subjects", type=int, default=2000)
    parser.add_argument("--bins", type=int, default=16)
    parser.add_argument("--causes", type=int, default=3)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--momentum", type=float, default=0.8)
    parser.add_argument("--padding-every", type=int, default=13)
    parser.add_argument("--start-method", default="spawn")
    parser.add_argument("--quick", action="store_true", help="smaller run for CI")
    parser.add_argument("--keep", action="store_true", help="keep generated shards")
    parser.add_argument("--emit-data", metavar="DIR", help="write private shards and central reference, then exit")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)
    if args.quick:
        args.subjects = min(args.subjects, 240)
        args.bins = min(args.bins, 8)
        args.steps = min(args.steps, 3)
    if args.emit_data:
        people, _ = synthdata.make_people(seed=args.seed, count=args.subjects, bins=args.bins, causes=args.causes)
        paths = synthdata.write_shards(people, os.path.join(args.emit_data, "shards"), padding_every=args.padding_every)
        central = synthdata.write_central(people, os.path.join(args.emit_data, "central.jsonl"))
        print(json.dumps(dict(shards=paths, central=central, owners=sorted(synthdata.OWNER_COLUMNS))))
        return 0
    result = run(args)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        _print_summary(result)
    ok = (
        all(v <= 1e-12 for v in result["agreement"]["loss"])
        and result["agreement"]["parameters"] <= 1e-12
        and all(v["survival"] <= 1e-12 and v["incidence"] <= 1e-12 for v in result["agreement"]["prediction"].values())
        and all(c.get("passed") for c in result["checks"].values())
    )
    return 0 if ok else 1


def _print_summary(result):
    c = result["config"]
    print(f"seed={c['seed']} subjects={c['subjects']} bins={c['bins']} causes={c['causes']} "
          f"owners={c['owners']} columns/owner={c['columns_per_owner']} steps={c['steps']}")
    print(f"startup (process spawn + first roster): {result['startup_seconds']*1000:.1f} ms")
    print("round  seconds      loss         version          subjects  padding")
    for r in result["rounds"]:
        print(f"{r['step']:>5}  {r['seconds']:8.4f}  {r['loss']:.10f}  {r['version']:<16} {r['subjects']:>8}  {sum(r['padding'].values())}")
    print(f"median full-update round: {result['median_round_seconds']*1000:.1f} ms")
    stages = result["rounds"][-1]["stage_seconds"]
    print("last round by stage: " + ", ".join(f"{k}={v*1000:.1f} ms" for k, v in stages.items()))
    comm = result["rounds"][-1]["communication_bytes"]
    print(f"last round traffic: {comm['sent']} B coordinator->owners, {comm['received']} B owners->coordinator")
    print(f"protocol total ({c['steps']} rounds): {result['protocol_total_seconds']:.4f} s; "
          f"communication {result['communication']['bytes_sent']} B sent / "
          f"{result['communication']['bytes_received']} B received in {result['communication']['messages']} envelopes")
    print(f"reference total (independent per-object compute then legal merge): "
          f"{result['reference']['total_seconds']:.4f} s")
    print(f"peak RSS per owner node: {result['peak_memory_kb']['per_owner']} kB; "
          f"reference process peak: {result['peak_memory_kb']['reference_process']} kB")
    print(f"max |federated-central| loss: {max(result['agreement']['loss']):.3e}; "
          f"parameters: {result['agreement']['parameters']:.3e}; "
          f"prediction: {max(max(v.values()) for v in result['agreement']['prediction'].values()):.3e}")
    for name, check in result["checks"].items():
        print(f"check {name}: {'pass' if check.get('passed') else 'FAIL'}")
        if name == "visibility":
            for stage, detail in check.get("failure_stages", {}).items():
                print(f"  failure at {stage}: {detail}")
    print(f"cost comparison: {result['cost_comparison']}")


if __name__ == "__main__":
    sys.exit(main())
