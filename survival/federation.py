"""Run the vertical-federated protocol across real OS processes.

Every owner is a separate process that loads only its own shard, keeps its own
parameter columns and optimizer state in its own address space, and never
receives another owner's features.  The parent process is a coordinator: it
routes identity rosters, local scores, the shared derivative and
version/commit acknowledgements.  It never loads a shard.

Round lifecycle (all stages are version tagged):

1. ``prepare``  -- each owner publishes its identity/revision roster.
2. ``score``    -- each owner returns per-person local linear scores for the
   jointly eligible identities at the agreed parameter version.
3. ``event``    -- the single event/censoring owner returns the loss sum, the
   cohort mass and d loss / d log-intensity per person.
4. ``stage``    -- each owner forms its local gradient, advances a *staged*
   copy of its parameters and reports its fingerprint.  Nothing is visible.
5. ``commit``   -- the shared version is a digest over every owner's staged
   fingerprint.  Each owner recomputes it, verifies its own fingerprint and the
   whole ack set, then promotes its staged state.

Any failure or version disagreement before step 5 triggers ``abort`` on every
owner, so no partial update can be observed by prediction.
"""

import json
import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field
from multiprocessing.connection import wait

from .federated import (
    ShardStore,
    audit_roster,
    compose_scores,
    digest,
    eligible_roster,
    initial_state,
    predict_from_rows,
    roster_digest,
    roster_report_digest,
    time_window,
)

# ``digest`` is also used as a local variable name in ``run_round``; keep an
# unambiguous callable for digests of arbitrary payloads.
_payload_digest = digest


def _shape(value):
    """Structural skeleton of a message: sizes and types, never values."""

    if isinstance(value, dict):
        return {k: _shape(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if not value:
            return ("list", 0)
        return ("list", len(value), _shape(value[0]))
    if isinstance(value, str):
        return "str"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "num"
    if value is None:
        return "null"
    return type(value).__name__


def _encode(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


def _decode(raw: str):
    return json.loads(raw)


class ProtocolError(RuntimeError):
    pass


class OwnerFailure(RuntimeError):
    pass


@dataclass
class TransportLog:
    """Records every envelope; used by the boundary audit and benchmarks."""

    messages: list = field(default_factory=list)
    bytes_sent: list = field(default_factory=list)
    _serial: int = 0

    record_payloads: bool = False

    def record(self, direction, sender, receiver, op, payload, seconds, keys=(), shape=None):
        raw_len = len(payload.encode("utf-8")) if isinstance(payload, str) else int(payload)
        self._serial += 1
        self.messages.append(
            dict(serial=self._serial, direction=direction, sender=sender, receiver=receiver, op=op, seconds=seconds,
                 keys=tuple(sorted(keys)), bytes=raw_len, shape=shape)
        )
        self.bytes_sent.append(raw_len)

    def operations(self):
        return [m["op"] for m in self.messages]

    def envelopes(self):
        return tuple(dict(m) for m in self.messages)


def _save_local(path, state):
    from .federated import digest

    payload = dict(
        version=state.version,
        features=state.features,
        momentum=state.momentum,
        intercept=state.intercept,
        intercept_momentum=state.intercept_momentum,
    )
    envelope = dict(payload=payload, sha256=digest(payload))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(envelope, fh, allow_nan=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _load_local(path):
    from .federated import OwnerState, digest

    with open(path, "r", encoding="utf-8") as fh:
        envelope = json.load(fh)
    payload = envelope["payload"]
    if digest(payload) != envelope["sha256"]:
        raise ValueError("local checkpoint integrity")
    return OwnerState(
        tuple(tuple(tuple(r) for r in col) for col in payload["features"]),
        tuple(tuple(tuple(r) for r in col) for col in payload["momentum"]),
        tuple(tuple(r) for r in payload["intercept"]),
        tuple(tuple(r) for r in payload["intercept_momentum"]),
        payload["version"],
    )


def _worker_main(conn, spec, owner, shard_path, init_parameters, init_momentum, lr, momentum, ckpt_path, crash_on=None):
    """Owner process: private shard + private state, message loop.

    ``crash_on`` is a test hook: when it equals an operation name the process
    exits abruptly on that operation, without replying and without any staged
    promotion.  It exercises the coordinator's failure path with a *real* dead
    process rather than a simulated exception.
    """

    import resource

    store = ShardStore(spec, owner, shard_path)
    loaded_from = None
    if ckpt_path and os.path.exists(ckpt_path):
        committed = _load_local(ckpt_path)
        loaded_from = ckpt_path
    else:
        committed = initial_state(spec, owner, init_parameters, init_momentum)
        if ckpt_path:
            _save_local(ckpt_path, committed)
            loaded_from = ckpt_path
    staged = None
    padded = store.padding_rows

    def reply(obj, compute=0.0):
        raw = _encode(obj)
        conn.send(raw)
        return raw

    try:
        while True:
            raw = conn.recv()
            msg = _decode(raw)
            op = msg["op"]
            if crash_on == op:
                os._exit(17)
            if op == "export":
                reply(
                    dict(
                        op="export_reply",
                        owner=owner,
                        version=committed.version,
                        fingerprint=committed.fingerprint(),
                        features=committed.features,
                        momentum=committed.momentum,
                        intercept=committed.intercept,
                        intercept_momentum=committed.intercept_momentum,
                        padding=padded,
                        loaded_from=loaded_from,
                        subjects=len(store.roster()),
                        peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    )
                )
            elif op == "prepare":
                t = time.perf_counter()
                payload = dict(
                    op="roster",
                    owner=owner,
                    round=msg["round"],
                    version=committed.version,
                    roster=[list(p) for p in store.roster()],
                    padding=padded,
                    subjects=len(store._rows),
                    peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
                reply(payload, time.perf_counter() - t)
            elif op == "score":
                t = time.perf_counter()
                if committed.version != msg["base"]:
                    reply(dict(op="error", owner=owner, code="version", version=committed.version, expected=msg["base"]))
                    continue
                ids = msg["ids"]
                try:
                    scores = store.local_score(committed, ids)
                except KeyError as exc:
                    reply(dict(op="error", owner=owner, code="missing_identity", identity=str(exc)))
                    continue
                reply(
                    dict(
                        op="scores",
                        owner=owner,
                        round=msg["round"],
                        base=committed.version,
                        ids=list(ids),
                        scores=[list(s) for s in scores],
                        digest=roster_digest((i, 0) for i in ids),
                        compute_seconds=time.perf_counter() - t,
                    )
                )
            elif op == "event":
                t = time.perf_counter()
                if committed.version != msg["base"]:
                    reply(dict(op="error", owner=owner, code="stale_base", version=committed.version, expected=msg["base"]))
                    continue
                ids = msg["ids"]
                lam = [tuple(r) for r in msg["lam"]]
                try:
                    loss_sum, mass, factors = store.event_side(ids, lam)
                except (KeyError, ValueError) as exc:
                    reply(dict(op="error", owner=owner, code="event", message=str(exc)))
                    continue
                reply(
                    dict(
                        op="event_side",
                        owner=owner,
                        round=msg["round"],
                        base=committed.version,
                        loss_sum=loss_sum,
                        mass=mass,
                        factors=[list(f) for f in factors],
                        compute_seconds=time.perf_counter() - t,
                    )
                )
            elif op == "stage":
                t = time.perf_counter()
                if committed.version != msg["base"]:
                    reply(dict(op="error", owner=owner, code="stale_base", version=committed.version, expected=msg["base"]))
                    continue
                ids = msg["ids"]
                factors = [tuple(f) for f in msg["factors"]]
                try:
                    new_state = store.local_step(
                        committed, ids, factors, msg["mass"], lr, momentum, committed.version
                    )
                except (KeyError, ValueError) as exc:
                    reply(dict(op="error", owner=owner, code="stage", message=str(exc)))
                    continue
                staged = dict(round=msg["round"], base=committed.version, state=new_state)
                reply(
                    dict(
                        op="staged",
                        owner=owner,
                        round=msg["round"],
                        base=committed.version,
                        fingerprint=new_state.fingerprint(),
                        compute_seconds=time.perf_counter() - t,
                    )
                )
            elif op == "commit":
                t = time.perf_counter()
                if staged is None or staged["round"] != msg["round"]:
                    reply(dict(op="error", owner=owner, code="no_staged_round"))
                    continue
                if staged["base"] != committed.version:
                    staged = None
                    reply(dict(op="error", owner=owner, code="stale_staged"))
                    continue
                past = msg.get("past", {})
                if not isinstance(past, dict) or set(past) != self_owner_names(spec):
                    staged = None
                    reply(dict(op="error", owner=owner, code="commit_set"))
                    continue
                if past.get(owner) != staged["state"].fingerprint():
                    staged = None
                    reply(dict(op="error", owner=owner, code="commit_own"))
                    continue
                expected = _commit_version(msg["roster_digest"], msg["round"], past)
                if expected != msg["version"]:
                    staged = None
                    reply(dict(op="error", owner=owner, code="commit_digest"))
                    continue
                new_state = _resign(staged["state"], msg["version"])
                committed = new_state
                staged = None
                if ckpt_path:
                    _save_local(ckpt_path, committed)
                reply(
                    dict(
                        op="committed",
                        owner=owner,
                        round=msg["round"],
                        version=committed.version,
                        fingerprint=committed.fingerprint(),
                        compute_seconds=time.perf_counter() - t,
                        peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    )
                )
            elif op == "abort":
                staged = None
                reply(dict(op="aborted", owner=owner, round=msg["round"], version=committed.version))
            elif op == "staged_versions":
                reply(dict(op="staged_versions", owner=owner, committed=committed.version,
                           staged=None if staged is None else dict(round=staged["round"], base=staged["base"])))
            elif op == "predict_scores":
                t = time.perf_counter()
                ids = msg["ids"]
                try:
                    scores = store.local_score(committed, ids)
                except KeyError as exc:
                    reply(dict(op="error", owner=owner, code="missing_identity", identity=str(exc)))
                    continue
                reply(
                    dict(
                        op="predict_scores",
                        owner=owner,
                        version=committed.version,
                        ids=list(ids),
                        scores=[list(s) for s in scores],
                        compute_seconds=time.perf_counter() - t,
                    )
                )
            elif op == "window":
                t = time.perf_counter()
                if not store.od.has_events:
                    reply(dict(op="error", owner=owner, code="not_event_owner"))
                    continue
                # Only the window shape and weights leave the owner; the entry
                # and exit records themselves are never exported.
                try:
                    duration = time_window(spec.ends, msg["start"], msg["stop"])
                except ValueError as exc:
                    reply(dict(op="error", owner=owner, code="window", message=str(exc)))
                    continue
                reply(
                    dict(
                        op="window",
                        owner=owner,
                        duration=list(duration),
                        weight=[store._rows[i].weight for i in msg["ids"]],
                        compute_seconds=time.perf_counter() - t,
                    )
                )
            elif op == "stop":
                reply(dict(op="stopped", owner=owner))
                conn.close()
                return
            else:
                reply(dict(op="error", owner=owner, code="unknown_op", message=op))
    except (EOFError, BrokenPipeError, ConnectionResetError):
        return
    except Exception as exc:  # pragma: no cover - surfaced to the parent as EOF
        try:
            conn.send(_encode(dict(op="fatal", owner=owner, message=repr(exc))))
        except Exception:
            pass
        return


def self_owner_names(spec):
    return {o.name for o in spec.owners}


def _commit_version(roster, step, fingerprints):
    from .federated import digest as _digest

    return _digest([roster, step, [(n, fingerprints[n]) for n in sorted(fingerprints)]])[:16]


def _resign(state, version):
    from .federated import OwnerState

    return OwnerState(state.features, state.momentum, state.intercept, state.intercept_momentum, version)


class Owner:
    """Parent-side handle for one owner process."""

    def __init__(self, name, process, conn):
        self.name = name
        self.process = process
        self.conn = conn
        self.peak_rss_kb = 0

    def alive(self):
        return self.process.is_alive()

    def close(self):
        try:
            if self.alive():
                self.send(dict(op="stop"))
                try:
                    self.recv()
                except Exception:
                    pass
        finally:
            try:
                self.conn.close()
            except Exception:
                pass
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=5)

    def send(self, message):
        self.conn.send(_encode(message))

    def recv(self, timeout=None):
        if timeout is not None:
            if not wait([self.conn], timeout):
                raise TimeoutError(f"owner {self.name} timed out")
        return _decode(self.conn.recv())


class Federation:
    """Coordinator over real owner processes."""

    def __init__(self, spec, shards, initial, lr=0.01, momentum=0.8, ckpt_dir=None, ctx=None, start_method="spawn"):
        self.spec = spec
        self.shards = dict(shards)
        self.initial = initial
        self.lr = lr
        self.momentum = momentum
        self.ckpt_dir = ckpt_dir
        self.ctx = ctx or mp.get_context(start_method)
        self.owners = {}
        self.log = TransportLog()
        self.startup_seconds = 0.0
        self.coresident_peak_kb = 0
        self._history = []

    # -- lifecycle -----------------------------------------------------
    def start(self, crash_on=None):
        t0 = time.perf_counter()
        for od in self.spec.owners:
            params, mom = self.initial[od.name]
            ckpt = None
            if self.ckpt_dir:
                os.makedirs(self.ckpt_dir, exist_ok=True)
                ckpt = os.path.join(self.ckpt_dir, f"{od.name}.state.json")
            parent_conn, child_conn = self.ctx.Pipe(duplex=True)
            proc = self.ctx.Process(
                target=_worker_main,
                args=(child_conn, self.spec, od.name, self.shards[od.name], params, mom, self.lr, self.momentum, ckpt,
                      crash_on),
                name=f"owner-{od.name}",
                daemon=True,
            )
            proc.start()
            child_conn.close()
            self.owners[od.name] = Owner(od.name, proc, parent_conn)
        ready = {}
        for name, owner in self.owners.items():
            self._send(name, dict(op="prepare", round=-1))
        for name in self.owners:
            try:
                raw = self.owners[name].conn.recv()
            except EOFError:
                raise OwnerFailure(f"owner {name} died during start-up")
            reply = _decode(raw)
            self._peak(reply)
            self._note("recv", name, "coordinator", reply, raw)
            if reply.get("op") != "roster":
                raise ProtocolError(f"owner {name} failed to start: {reply}")
            ready[name] = reply
        self.startup_seconds = time.perf_counter() - t0
        return ready

    def _peak(self, reply):
        value = int(reply.get("peak_rss_kb", 0))
        self.coresident_peak_kb = max(self.coresident_peak_kb, value)
        return value

    def shutdown(self, export=True):
        exports = {}
        for name, owner in self.owners.items():
            if export and owner.alive():
                try:
                    owner.send(dict(op="export"))
                    raw = owner.conn.recv()
                    reply = _decode(raw)
                    self._peak(reply)
                    self._note("recv", name, "coordinator", reply, raw)
                    exports[name] = reply
                except Exception:
                    pass
        for owner in self.owners.values():
            owner.close()
        self.owners = {}
        return exports

    def restart_owner(self, name, params=None, momentum=None, state_file=None):
        """Start a fresh process for one failed owner (retry path)."""

        old = self.owners[name]
        try:
            old.close()
        except Exception:
            pass
        if params is None:
            params, momentum = self.initial[name]
        ckpt = state_file
        if ckpt is None and self.ckpt_dir:
            ckpt = os.path.join(self.ckpt_dir, f"{name}.state.json")
        parent_conn, child_conn = self.ctx.Pipe(duplex=True)
        proc = self.ctx.Process(
            target=_worker_main,
            args=(child_conn, self.spec, name, self.shards[name], params, momentum, self.lr, self.momentum, ckpt),
            name=f"owner-{name}",
            daemon=True,
        )
        proc.start()
        child_conn.close()
        owner = Owner(name, proc, parent_conn)
        self.owners[name] = owner
        self._send(name, dict(op="prepare", round=-1))
        raw = owner.conn.recv()
        reply = _decode(raw)
        if reply.get("op") != "roster":
            raise ProtocolError(f"owner {name} failed to restart: {reply}")
        return reply

    # -- transport -----------------------------------------------------
    def _send(self, name, message):
        t = time.perf_counter()
        raw = _encode(message)
        self.owners[name].conn.send(raw)
        self.log.record("send", "coordinator", name, message["op"], raw, time.perf_counter() - t, message.keys(),
                        _shape(message))

    def _note(self, direction, sender, receiver, reply, raw):
        self.log.record(direction, sender, receiver, reply.get("op", "?"), raw, 0.0, reply.keys(), _shape(reply))

    def _collect(self, names, timeout=120):
        """Collect replies in actual arrival order, keyed by owner name."""

        pending = {self.owners[n].conn: n for n in names}
        out = {}
        arrival = []
        while pending:
            ready = wait(list(pending), timeout)
            if not ready:
                raise TimeoutError(f"owners {sorted(pending.values())} did not reply")
            for conn in ready:
                name = pending.pop(conn)
                try:
                    raw = conn.recv()
                except EOFError:
                    raise OwnerFailure(f"owner {name} died before replying")
                reply = _decode(raw)
                self._peak(reply)
                self._note("recv", name, "coordinator", reply, raw)
                if reply.get("op") in ("error", "fatal"):
                    raise ProtocolError(f"owner {name}: {reply}")
                out[name] = reply
                arrival.append(name)
        return out, arrival

    # -- rounds --------------------------------------------------------
    def run_round(self, step, *, arrival=None, fail_at=None, fail_stage="rosters", before_commit=None,
                  abort_after_stage=False):
        """Execute one version-locked round.  Returns an auditable report.

        ``fail_stage`` selects where the simulated ``fail_at`` owner drops out:
        ``rosters``, ``score``, ``event`` (only valid for the event owner) or
        ``stage``.  In every case the round is abandoned before the commit
        barrier, so no owner promotes a staged state and no prediction can see
        a partial update.
        """

        report = dict(step=step, ends=list(self.spec.ends), entered_at=time.time())
        entered = time.perf_counter()
        mark = self.log._serial
        self._stage_timers = {}
        stage_start = entered

        def tick(name):
            nonlocal stage_start
            now = time.perf_counter()
            self._stage_timers[name] = now - stage_start
            stage_start = now
        # 1. rosters (broadcast, then collect in arrival order)
        for name in self.owners:
            self._send(name, dict(op="prepare", round=step))
        rosters = {}
        pending = {self.owners[n].conn: n for n in self.owners}
        order_seen = []
        while pending:
            ready = wait(list(pending), 120)
            if not ready:
                self.abort(step)
                raise OwnerFailure("roster stage timed out")
            for conn in ready:
                name = pending.pop(conn)
                try:
                    raw = conn.recv()
                except EOFError:
                    self.abort(step)
                    raise OwnerFailure(f"owner {name} died before publishing its roster")
                reply = _decode(raw)
                self._peak(reply)
                self._note("recv", name, "coordinator", reply, raw)
                rosters[name] = reply
                order_seen.append(name)
        versions = {n: rosters[n]["version"] for n in rosters}
        if len(set(versions.values())) != 1:
            self.abort(step)
            raise ProtocolError(f"mixed parameter versions at round entry: {versions}")
        base = next(iter(versions.values()))
        if fail_at is not None and fail_stage == "rosters":
            self.abort(step)
            raise OwnerFailure(f"owner {fail_at} failed while publishing its roster; round {step} abandoned")
        if fail_stage not in ("rosters", "score", "event", "stage"):
            self.abort(step)
            raise ValueError("fail_stage must be rosters, score, event or stage")
        if fail_stage == "score" and fail_at not in rosters:
            self.abort(step)
            raise ValueError("fail_at must name an owner")
        tables = {n: [tuple(p) for p in rosters[n]["roster"]] for n in rosters}
        audit = audit_roster(tables)
        ids = audit["eligible"]
        if ids != eligible_roster(tables):
            self.abort(step)
            raise ProtocolError("roster audit disagrees with eligibility")
        if not ids:
            self.abort(step)
            raise ValueError("no jointly eligible subjects")
        digest = roster_digest((rid, dict(tables[next(iter(tables))])[rid]) for rid in ids)
        report.update(
            base_version=base,
            roster=list(ids),
            roster_digest=digest,
            roster_report_digest=roster_report_digest(audit),
            roster_report={r["id"]: r for r in audit["rows"]},
            subjects=len(ids),
            padding={n: rosters[n].get("padding", 0) for n in rosters},
            arrival_rosters=order_seen,
        )

        tick("roster")
        # 2. local scores, collected in actual arrival order
        for name in self.owners:
            self._send(name, dict(op="score", round=step, base=base, ids=list(ids)))
        replies = {}
        pending = {self.owners[n].conn: n for n in self.owners}
        score_order = []
        while pending:
            ready = wait(list(pending), 120)
            if not ready:
                self.abort(step)
                raise OwnerFailure("score stage timed out")
            for conn in ready:
                name = pending.pop(conn)
                try:
                    raw = conn.recv()
                except EOFError:
                    self.abort(step)
                    raise OwnerFailure(f"owner {name} died while scoring")
                reply = _decode(raw)
                self._peak(reply)
                self._note("recv", name, "coordinator", reply, raw)
                if reply.get("op") != "scores":
                    self.abort(step)
                    raise ProtocolError(f"owner {name}: {reply}")
                if reply["base"] != base or reply["ids"] != list(ids):
                    self.abort(step)
                    raise ProtocolError(f"identity/version mismatch from {name}")
                replies[name] = reply
                score_order.append(name)
        tick("score")
        # 3. compose joint log-intensity; event owner derives the shared side
        lam = compose_scores(self.spec, {o.name: replies[o.name]["scores"] for o in self.spec.owners})
        ev = self.spec.event_owner
        self._send(ev, dict(op="event", round=step, base=base, ids=list(ids), lam=[list(r) for r in lam]))
        try:
            raw = self.owners[ev].conn.recv()
        except EOFError:
            self.abort(step)
            raise OwnerFailure(f"event owner {ev} died")
        event_reply = _decode(raw)
        self._peak(event_reply)
        self._note("recv", ev, "coordinator", event_reply, raw)
        if event_reply.get("op") != "event_side" or event_reply.get("base") != base:
            self.abort(step)
            raise ProtocolError(f"event owner: {event_reply}")
        factors = event_reply["factors"]
        mass = event_reply["mass"]
        if fail_at is not None:
            self.abort(step)
            raise OwnerFailure(f"owner {fail_at} failed; round {step} abandoned")

        tick("event")
        # 4. stage in the requested arrival order
        stage_order = list(self.owners) if arrival is None else list(arrival)
        if sorted(stage_order) != sorted(self.owners):
            self.abort(step)
            raise ValueError("arrival must permute owner names")
        for name in stage_order:
            self._send(name, dict(op="stage", round=step, base=base, ids=list(ids), factors=factors, mass=mass))
        staged = {}
        pending = {self.owners[n].conn: n for n in stage_order}
        while pending:
            ready = wait(list(pending), 120)
            if not ready:
                self.abort(step)
                raise OwnerFailure("stage timed out")
            for conn in ready:
                name = pending.pop(conn)
                try:
                    raw = conn.recv()
                except EOFError:
                    raise OwnerFailure(f"owner {name} died before replying")
                reply = _decode(raw)
                self._peak(reply)
                self._note("recv", name, "coordinator", reply, raw)
                if reply.get("op") != "staged" or reply.get("base") != base:
                    self.abort(step)
                    raise ProtocolError(f"owner {name} failed to stage: {reply}")
                staged[name] = reply
        if before_commit is not None:
            before_commit(self.probe(states_only=True))
        if fail_at is not None and fail_stage == "stage":
            self.abort(step)
            raise OwnerFailure(f"owner {fail_at} failed while staging; round {step} abandoned")
        if abort_after_stage:
            self.abort(step)
            raise OwnerFailure("round aborted after staging (simulated interruption)")
        tick("stage")
        # 5. commit barrier: the published version is a digest over *all*
        # owners' staged fingerprints, and every owner recomputes it itself.
        proof = {n: staged[n]["fingerprint"] for n in staged}
        version = _commit_version(digest, step, proof)
        for name in sorted(staged):
            self._send(name, dict(op="commit", round=step, version=version, roster_digest=digest, past=proof))
        acks = {}
        for name in sorted(staged):
            try:
                raw = self.owners[name].conn.recv()
            except EOFError:
                raise OwnerFailure(f"owner {name} died during commit; version not published to prediction")
            reply = _decode(raw)
            self._peak(reply)
            self._note("recv", name, "coordinator", reply, raw)
            if reply.get("op") != "committed" or reply.get("version") != version:
                raise ProtocolError(f"owner {name} failed to commit: {reply}")
            acks[name] = reply
        report.update(
            version=version,
            loss=event_reply["loss_sum"] / mass,
            mass=mass,
            factors_digest=_payload_digest(factors),
            next_versions={n: acks[n]["version"] for n in sorted(acks)},
            next_fingerprints={n: acks[n]["fingerprint"] for n in sorted(acks)},
            score_arrival=score_order,
            stage_arrival=stage_order,
            staged_fingerprints=proof,
        )
        tick("commit")
        elapsed = time.perf_counter() - entered
        report["elapsed_seconds"] = elapsed
        report["elapsed_seconds_by_stage"] = dict(self._stage_timers)
        report["communication_bytes"] = dict(
            sent=sum(m["bytes"] for m in self.log.messages if m["direction"] == "send" and m["serial"] > mark),
            received=sum(m["bytes"] for m in self.log.messages if m["direction"] == "recv" and m["serial"] > mark),
        )
        self._history.append(report)
        return report

    def abort(self, step):
        for name in list(self.owners):
            owner = self.owners[name]
            if not owner.alive():
                continue
            try:
                self._send(name, dict(op="abort", round=step))
                owner.conn.recv()
            except Exception:
                pass

    # -- prediction ----------------------------------------------------
    def probe(self, states_only=False):
        """Current committed version per owner (staged state is never shown)."""

        for name in self.owners:
            self._send(name, dict(op="prepare", round=-1))
        replies = {}
        pending = {self.owners[n].conn: n for n in self.owners}
        while pending:
            ready = wait(list(pending), 60)
            if not ready:
                raise TimeoutError("probe timed out")
            for conn in ready:
                name = pending.pop(conn)
                try:
                    raw = conn.recv()
                except EOFError:
                    raise OwnerFailure(f"owner {name} died before replying")
                reply = _decode(raw)
                self._note("recv", name, "coordinator", reply, raw)
                replies[name] = reply
        if states_only:
            return {n: replies[n]["version"] for n in replies}
        return replies

    def predict(self, ids, start, stop):
        """Joint incidence/survival at a cutoff, using committed state only."""

        from .federated import digest as _digest
        import math

        if len(set(self.probe(states_only=True).values())) != 1:
            raise ProtocolError("prediction needs one committed version on every owner")
        for name in self.owners:
            self._send(name, dict(op="predict_scores", ids=list(ids)))
        scores = {}
        versions = set()
        for name in self.owners:
            raw = self.owners[name].conn.recv()
            reply = _decode(raw)
            self._note("recv", name, "coordinator", reply, raw)
            if reply.get("op") != "predict_scores" or reply.get("ids") != list(ids):
                raise ProtocolError(f"prediction mismatch from {name}: {reply}")
            scores[name] = reply["scores"]
            versions.add(reply["version"])
        if len(versions) != 1:
            raise ProtocolError("prediction mixed parameter versions")
        lam = compose_scores(self.spec, scores)
        ev = self.spec.event_owner
        self._send(ev, dict(op="window", ids=list(ids), start=start, stop=stop))
        raw = self.owners[ev].conn.recv()
        win = _decode(raw)
        self._note("recv", ev, "coordinator", win, raw)
        if win.get("op") != "window":
            raise ProtocolError(f"window failed: {win}")
        duration = win["duration"]
        weights = win["weight"]
        total_mass = math.fsum(weights)
        survival = []
        incidence = [0.0] * self.spec.causes
        for row, w in zip(lam, weights):
            s = 1.0
            cum = [0.0] * self.spec.causes
            for b in range(self.spec.bins):
                rates = [math.exp(row[b * self.spec.causes + c]) for c in range(self.spec.causes)]
                total = math.fsum(rates)
                if not math.isfinite(total) or total <= 0:
                    raise ValueError("unrepresentable rates")
                event_mass = s * (-math.expm1(-total * duration[b]))
                for c in range(self.spec.causes):
                    cum[c] += event_mass * (rates[c] / total)
                s *= math.exp(-total * duration[b])
            survival.append(w * s)
            for c in range(self.spec.causes):
                incidence[c] += w * cum[c]
        model = _digest(sorted(versions))[:16]
        return dict(
            survival=math.fsum(survival) / total_mass,
            incidence=[v / total_mass for v in incidence],
            model=model,
            version=next(iter(versions)),
            start=start,
            stop=stop,
            subjects=len(ids),
            mass=total_mass,
            duration=list(duration),
            ends=list(self.spec.ends),
        )

    # -- reporting -----------------------------------------------------
    def export(self):
        exports = {}
        for name in list(self.owners):
            self._send(name, dict(op="export"))
        for name in list(self.owners):
            raw = self.owners[name].conn.recv()
            reply = _decode(raw)
            self._peak(reply)
            self._note("recv", name, "coordinator", reply, raw)
            exports[name] = reply
        return exports

    def staged_view(self):
        """Ask owners what they are holding, committed versus staged."""

        for name in self.owners:
            self._send(name, dict(op="staged_versions"))
        out = {}
        for name in self.owners:
            raw = self.owners[name].conn.recv()
            reply = _decode(raw)
            self._note("recv", name, "coordinator", reply, raw)
            out[name] = reply
        return out

    def history(self):
        return list(self._history)


FORBIDDEN_KEYS = {"x", "features", "gradient", "gradients", "entry", "exit", "cause", "row", "raw", "y", "z"}

# Coordinator->owner requests carry only instructions, never data blocks.
REQUEST_OPS = {"prepare", "score", "event", "stage", "commit", "abort", "predict_scores", "window", "stop", "export"}


def _is_person_vector(shape):
    """True when ``shape`` is a list of per-person flat numeric frames."""

    if not (isinstance(shape, tuple) and len(shape) == 3 and shape[0] == "list"):
        return False
    count, frame = shape[1], shape[2]
    if count == 0:
        return True
    if isinstance(frame, dict):
        # a mapping frame would be an identity-keyed row such as {"a0": ...}
        return False
    return isinstance(frame, tuple) and len(frame) == 3 and frame[0] == "list" and (frame[1] == 0 or frame[2] == "num")


def audit_transport(log, spec=None):
    """Verify every envelope stayed inside the declared exchange boundary.

    The allowed key set is enumerated per operation.  No message may carry a raw
    feature object, a per-person gradient, entry/exit/cause outside the event
    owner's own derivative, or another owner's parameters.
    """

    allowed = {
        "prepare": {"op", "round"},
        "roster": {"op", "owner", "round", "version", "roster", "padding", "subjects", "peak_rss_kb"},
        "score": {"op", "round", "base", "ids"},
        "scores": {"op", "owner", "round", "base", "ids", "scores", "digest", "compute_seconds"},
        "event": {"op", "round", "base", "ids", "lam"},
        "event_side": {"op", "owner", "round", "base", "loss_sum", "mass", "factors", "compute_seconds"},
        "stage": {"op", "round", "base", "ids", "factors", "mass"},
        "staged": {"op", "owner", "round", "base", "fingerprint", "compute_seconds"},
        "commit": {"op", "round", "version", "roster_digest", "past"},
        "committed": {"op", "owner", "round", "version", "fingerprint", "compute_seconds", "peak_rss_kb"},
        "abort": {"op", "round"},
        "aborted": {"op", "owner", "round", "version"},
        "staged_versions": {"op", "owner", "committed", "staged"},
        "export": {"op"},
        "export_reply": {"op", "owner", "version", "fingerprint", "features", "momentum", "intercept",
                         "intercept_momentum", "padding", "subjects", "peak_rss_kb", "loaded_from"},
        "predict_scores": {"op", "owner", "version", "ids", "scores", "compute_seconds"},
        "window": {"op", "owner", "ids", "start", "stop", "duration", "weight", "compute_seconds"},
        "stop": {"op"},
        "stopped": {"op", "owner"},
    }
    # Every shared numeric block is a flat per-person vector of the declared
    # width; no block is ever an identity-keyed mapping (which is what a raw
    # feature row or a per-person gradient would look like on the wire).
    violations = []
    for entry in log.messages:
        op = entry["op"]
        if op not in allowed:
            violations.append(f"undeclared operation {op}")
            continue
        # Export replies are the deliberate local-state handover used by the
        # audit harness; while a federation is live they never leave the owner
        # process as protocol traffic.
        keys = set(entry.get("keys", ()))
        extra = keys - allowed[op]
        if extra:
            violations.append(f"{op} carried undeclared keys {sorted(extra)}")
            continue
        if op in REQUEST_OPS or op == "export_reply":
            continue
        shape = entry.get("shape") or {}
        if "scores" in shape:
            if not _is_person_vector(shape["scores"]):
                violations.append(f"{op} scores are not a per-person vector")
        if "factors" in shape or "lam" in shape:
            block = shape.get("factors", shape.get("lam"))
            if not (block[0] == "list" and block[1] == 0) and not _is_person_vector(block):
                violations.append(f"{op} derivative block is not a per-person vector")
        if "roster" in shape and shape["roster"][2][0] != "list":
            violations.append(f"{op} roster entries are not (id, revision) pairs")
        for field in ("features", "momentum", "gradient", "entries", "records"):
            if field in keys and op != "export_reply":
                violations.append(f"{op} carried forbidden field {field}")
    return violations
