"""Vertical federated competing-risks training (data boundary core).

Each owner holds its own feature columns, its own parameter columns and its own
optimizer state.  For a person in bin ``b`` and cause ``c`` the joint
log-intensity is the sum of every owner's local linear score plus a common
intercept counted exactly once (one owner owns that intercept).

Only these values may cross an owner boundary:

* identity/revision rosters, used to agree on the jointly eligible cohort,
* per-person local linear scores, the intermediate shared to form the joint
  log-intensity,
* the derivative of the joint predicted quantity with respect to that
  log-intensity, together with the event/censoring indicator it needs, produced
  by the one owner that holds entry/exit/cause,
* parameter-version tags and commit acknowledgements.

Raw feature rows and per-person gradients never leave the owner.  The
confidentiality boundary is raw data plus per-person gradients; the shared
intermediate numbers are not claimed to be differentially private.

This module is transport agnostic; :mod:`survival.federation` runs the same
protocol across real OS processes.
"""

import hashlib
import json
import math
from bisect import bisect_left
from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, Tuple

ZERO = 0.0


def digest(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class OwnerSpec:
    """One institution: its feature columns and which shared roles it owns."""

    name: str
    columns: Tuple[str, ...]
    has_intercept: bool = False
    has_events: bool = False

    def __post_init__(self):
        object.__setattr__(self, "columns", tuple(self.columns))
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("owner name")
        if any(not isinstance(c, str) or not c for c in self.columns):
            raise ValueError("column name")
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("duplicate column")
        if not self.columns and not (self.has_intercept or self.has_events):
            raise ValueError("owner owns no data")


@dataclass(frozen=True)
class FederationSpec:
    owners: Tuple[OwnerSpec, ...]
    ends: Tuple[float, ...]
    causes: int

    def __post_init__(self):
        object.__setattr__(self, "owners", tuple(self.owners))
        ends = tuple(float(t) for t in self.ends)
        if not ends or any(not math.isfinite(t) or t <= 0 for t in ends) or any(a >= b for a, b in zip(ends, ends[1:])):
            raise ValueError("strict positive finite grid")
        object.__setattr__(self, "ends", ends)
        if not self.owners:
            raise ValueError("no owners")
        if type(self.causes) is not int or self.causes <= 0:
            raise ValueError("causes")
        names = [o.name for o in self.owners]
        if len(set(names)) != len(names):
            raise ValueError("duplicate owner")
        columns = [c for o in self.owners for c in o.columns]
        if len(set(columns)) != len(columns):
            raise ValueError("column claimed by two owners")
        if sum(o.has_intercept for o in self.owners) != 1:
            raise ValueError("exactly one common-intercept owner")
        if sum(o.has_events for o in self.owners) != 1:
            raise ValueError("exactly one event/censoring owner")

    @property
    def bins(self) -> int:
        return len(self.ends)

    @property
    def width(self) -> int:
        return self.bins * self.causes

    @property
    def intercept_owner(self) -> str:
        return next(o.name for o in self.owners if o.has_intercept)

    @property
    def event_owner(self) -> str:
        return next(o.name for o in self.owners if o.has_events)

    def owner(self, name: str) -> OwnerSpec:
        for o in self.owners:
            if o.name == name:
                return o
        raise KeyError(name)


def _matrix(value, bins, causes, what):
    grid = tuple(tuple(float(v) for v in row) for row in value)
    if len(grid) != bins or any(len(row) != causes for row in grid):
        raise ValueError(f"{what} shape")
    if any(not math.isfinite(v) for row in grid for v in row):
        raise ValueError(f"finite {what}")
    return grid


@dataclass(frozen=True)
class OwnerState:
    """One owner's parameter columns and optimizer state (never shared)."""

    features: Tuple[Tuple[Tuple[float, ...], ...], ...]
    momentum: Tuple[Tuple[Tuple[float, ...], ...], ...]
    intercept: Tuple[Tuple[float, ...], ...]
    intercept_momentum: Tuple[Tuple[float, ...], ...]
    version: str = "v0"

    def __post_init__(self):
        object.__setattr__(self, "features", tuple(tuple(tuple(float(v) for v in row) for row in col) for col in self.features))
        object.__setattr__(self, "momentum", tuple(tuple(tuple(float(v) for v in row) for row in col) for col in self.momentum))
        if not self.intercept or not self.intercept[0]:
            raise ValueError("intercept shape")
        bins = len(self.intercept)
        causes = len(self.intercept[0])
        object.__setattr__(self, "intercept", _matrix(self.intercept, bins, causes, "intercept"))
        object.__setattr__(self, "intercept_momentum", _matrix(self.intercept_momentum, bins, causes, "intercept momentum"))
        if len(self.features) != len(self.momentum):
            raise ValueError("parameter/momentum shape")
        for f, m in zip(self.features, self.momentum):
            if len(f) != bins or len(m) != bins or any(len(row) != causes for row in f) or any(len(row) != causes for row in m):
                raise ValueError("parameter/momentum shape")
        if any(not math.isfinite(v) for col in self.features for row in col for v in row):
            raise ValueError("finite parameters")
        if any(not math.isfinite(v) for col in self.momentum for row in col for v in row):
            raise ValueError("finite momentum")
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("version")

    def fingerprint(self) -> str:
        return digest([self.features, self.momentum, self.intercept, self.intercept_momentum, self.version])


def initial_state(spec: FederationSpec, owner: str, parameters: Mapping, momentum: Mapping = None, version="v0") -> OwnerState:
    """Build one owner's state from a local payload; shapes are owner-private."""

    od = spec.owner(owner)
    momentum = momentum or {}
    allowed = set(od.columns) | ({"__intercept__"} if od.has_intercept else set())
    if set(parameters) - allowed:
        raise ValueError("foreign parameter column")
    if set(momentum) - allowed:
        raise ValueError("foreign momentum column")
    cols = []
    mcols = []
    for c in od.columns:
        if c not in parameters:
            raise ValueError(f"missing parameter column {c}")
        default = [[ZERO] * spec.causes for _ in range(spec.bins)]
        cols.append(_matrix(parameters[c], spec.bins, spec.causes, "parameter"))
        mcols.append(_matrix(momentum.get(c, default), spec.bins, spec.causes, "momentum"))
    if od.has_intercept:
        if "__intercept__" not in parameters:
            raise ValueError("missing intercept")
        default = [[ZERO] * spec.causes for _ in range(spec.bins)]
        beta = _matrix(parameters["__intercept__"], spec.bins, spec.causes, "intercept")
        beta_m = _matrix(momentum.get("__intercept__", default), spec.bins, spec.causes, "intercept momentum")
    else:
        if "__intercept__" in parameters or "__intercept__" in momentum:
            raise ValueError("intercept belongs to another owner")
        beta = tuple((ZERO,) * spec.causes for _ in range(spec.bins))
        beta_m = tuple((ZERO,) * spec.causes for _ in range(spec.bins))
    return OwnerState(tuple(cols), tuple(mcols), beta, beta_m, version)


@dataclass(frozen=True)
class ShardRecord:
    id: str
    revision: int
    features: Tuple[float, ...]
    exposure: Tuple[float, ...]
    event_bin: int
    cause: int
    weight: float


class ShardStore:
    """An owner's private shard.  Only this owner's process reads these rows.

    ``padding`` records only keep fixed per-node payload widths; they are
    counted and discarded and are never given risk eligibility.
    """

    def __init__(self, spec: FederationSpec, owner: str, path: str):
        self.spec = spec
        self.owner = owner
        self.od = spec.owner(owner)
        self.path = path
        self._rows: Dict[str, ShardRecord] = {}
        self._padding = 0
        self._load()

    def _load(self):
        with open(self.path, "r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    raise ValueError(f"empty record at line {lineno}")
                try:
                    obj = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"bad JSON at line {lineno}") from exc
                if not isinstance(obj, dict):
                    raise ValueError("record object required")
                if obj.get("padding"):
                    if set(obj) - {"padding"}:
                        raise ValueError("padding must not carry identity or data")
                    self._padding += 1
                    continue
                rid = obj.get("id")
                if not isinstance(rid, str) or not rid:
                    raise ValueError("identity")
                rev = obj.get("revision", 0)
                if type(rev) is not int or rev < 0:
                    raise ValueError("revision")
                if self.od.columns:
                    values = obj.get("x")
                    if not isinstance(values, dict):
                        raise ValueError("feature object required")
                    if set(values) != set(self.od.columns):
                        raise ValueError("foreign or missing feature column")
                    vec = tuple(float(values[c]) for c in self.od.columns)
                else:
                    vec = ()
                if any(not math.isfinite(v) for v in vec):
                    raise ValueError("finite features")
                if self.od.has_events:
                    if not {"entry", "exit", "cause"} <= set(obj):
                        raise ValueError("event owner requires entry/exit/cause")
                    cause = obj["cause"]
                    if type(cause) is not int or not 0 <= cause <= self.spec.causes:
                        raise ValueError("cause")
                    weight = float(obj.get("weight", 1.0))
                    if not math.isfinite(weight) or weight <= 0:
                        raise ValueError("weight")
                    exposure = self.duration(obj["entry"], obj["exit"])
                    event_bin = bisect_left(self.spec.ends, float(obj["exit"]))
                else:
                    if {"entry", "exit", "cause"} & set(obj):
                        raise ValueError("only one owner may hold event records")
                    weight = 1.0
                    cause = 0
                    exposure = ()
                    event_bin = -1
                old = self._rows.get(rid)
                if old is not None:
                    if rev < old.revision:
                        raise ValueError("stale revision")
                    if rev == old.revision and old.features != vec:
                        raise ValueError("revision conflict")
                self._rows[rid] = ShardRecord(rid, rev, vec, exposure, event_bin, cause, weight)

    def duration(self, entry, exit):
        entry = float(entry)
        exit = float(exit)
        if not math.isfinite(entry) or not math.isfinite(exit) or not 0 <= entry < exit <= self.spec.ends[-1]:
            raise ValueError("outside grid")
        left = 0.0
        out = []
        for right in self.spec.ends:
            out.append(max(0.0, min(exit, right) - max(entry, left)))
            left = right
        return tuple(out)

    @property
    def padding_rows(self):
        return self._padding

    def roster(self):
        return tuple((rid, self._rows[rid].revision) for rid in sorted(self._rows))

    def local_score(self, state: OwnerState, ids: Sequence[str]):
        """Per-person local linear score: the only feature-derived value shared."""

        if len(state.features) != len(self.od.columns):
            raise ValueError("owner parameter width")
        out = []
        for rid in ids:
            row = self._rows[rid]
            if len(row.features) != len(self.od.columns):
                raise ValueError("feature width")
            flat = []
            for b in range(self.spec.bins):
                for c in range(self.spec.causes):
                    terms = []
                    if self.od.has_intercept:
                        terms.append(state.intercept[b][c])
                    terms.extend(x * state.features[f][b][c] for f, x in enumerate(row.features))
                    value = math.fsum(terms)
                    if not math.isfinite(value):
                        raise ValueError("nonfinite local score")
                    flat.append(value)
            out.append(tuple(flat))
        return tuple(out)

    def local_step(self, state: OwnerState, ids, factors, mass, lr, momentum, version):
        """Form the local gradient, advance local parameters, return new state.

        ``factors`` is d loss / d lambda per person.  Multiplying by this
        owner's features happens here; no per-person gradient is produced.
        """

        if not math.isfinite(mass) or mass <= 0:
            raise ValueError("cohort mass")
        causes = self.spec.causes
        width = self.spec.width
        ncol = len(self.od.columns)
        beta_terms = [[[] for _ in range(causes)] for _ in range(self.spec.bins)]
        feat_terms = [[[[] for _ in range(causes)] for _ in range(self.spec.bins)] for _ in range(ncol)]
        for rid, frow in zip(ids, factors):
            row = self._rows[rid]
            if len(frow) != width or len(row.features) != ncol:
                raise ValueError("gradient shape")
            for b in range(self.spec.bins):
                for c in range(causes):
                    f = frow[b * causes + c]
                    beta_terms[b][c].append(f)
                    for i, x in enumerate(row.features):
                        if x:
                            feat_terms[i][b][c].append(f * x)
        feature_grad = tuple(
            tuple(tuple(math.fsum(feat_terms[i][b][c]) / mass for c in range(causes)) for b in range(self.spec.bins))
            for i in range(ncol)
        )
        beta_grad = tuple(tuple(math.fsum(beta_terms[b][c]) / mass for c in range(causes)) for b in range(self.spec.bins))
        return self.optimize(state, feature_grad, beta_grad, lr, momentum, version)

    def optimize(self, state, feature_grad, beta_grad, lr, momentum, version):
        causes = self.spec.causes
        feats = []
        mfeats = []
        for f, col in enumerate(state.features):
            newcol = []
            newm = []
            for b in range(self.spec.bins):
                nrow = []
                mrow = []
                for c in range(causes):
                    v = momentum * state.momentum[f][b][c] + feature_grad[f][b][c]
                    mrow.append(v)
                    nrow.append(state.features[f][b][c] - lr * v)
                newcol.append(tuple(nrow))
                newm.append(tuple(mrow))
            feats.append(tuple(newcol))
            mfeats.append(tuple(newm))
        ib = []
        ibm = []
        for b in range(self.spec.bins):
            nrow = []
            mrow = []
            for c in range(causes):
                v = momentum * state.intercept_momentum[b][c] + beta_grad[b][c]
                mrow.append(v)
                nrow.append(state.intercept[b][c] - lr * v)
            ib.append(tuple(nrow))
            ibm.append(tuple(mrow))
        return OwnerState(tuple(feats), tuple(mfeats), tuple(ib), tuple(ibm), version)

    def event_side(self, ids, lam):
        """Shared loss sum, cohort mass and d loss / d lambda (event owner only)."""

        if not self.od.has_events:
            raise ValueError("owner does not hold events")
        causes = self.spec.causes
        terms = []
        factors = []
        masses = []
        for rid, row in zip(ids, lam):
            if len(row) != self.spec.width:
                raise ValueError("joint score shape")
            rec = self._rows[rid]
            dt = rec.exposure
            exp_row = []
            hazard_terms = []
            for b in range(self.spec.bins):
                rate = math.fsum(math.exp(row[b * causes + c]) for c in range(causes))
                if not math.isfinite(rate) or rate <= 0:
                    raise ValueError("unrepresentable joint intensity")
                hazard_terms.append(dt[b] * rate)
                for c in range(causes):
                    exp_row.append(math.exp(row[b * causes + c]))
            hazard = math.fsum(hazard_terms)
            event_term = row[rec.event_bin * causes + rec.cause - 1] if rec.cause else ZERO
            terms.append(rec.weight * (hazard - event_term))
            masses.append(rec.weight)
            factors.append(
                tuple(
                    rec.weight * (dt[b] * exp_row[b * causes + c] - (1.0 if rec.cause == c + 1 and rec.event_bin == b else ZERO))
                    for b in range(self.spec.bins)
                    for c in range(causes)
                )
            )
        total_mass = math.fsum(masses)
        if total_mass <= 0:
            raise ValueError("empty training cohort")
        return math.fsum(terms), total_mass, tuple(factors)

    def rows(self):
        return tuple(self._rows[k] for k in sorted(self._rows))


def eligible_roster(rosters: Mapping[str, Sequence[Tuple[str, int]]]):
    """Intersect owner rosters.

    A subject joins a round only if every owner holds a real record at the same
    revision.  A subject missing at one owner never participates partially and a
    padding position is never eligible.
    """

    names = list(rosters)
    if not names:
        raise ValueError("no rosters")
    tables = {}
    sets = []
    for name in names:
        table = {}
        for rid, rev in rosters[name]:
            if rid in table:
                raise ValueError("duplicate identity")
            table[rid] = rev
        tables[name] = table
        sets.append(set(table))
    common = set.intersection(*sets)
    for rid in common:
        if len({tables[n][rid] for n in names}) != 1:
            raise ValueError(f"identity revision mismatch for {rid}")
    return tuple(sorted(common))


def compose_scores(spec: FederationSpec, per_owner: Mapping[str, Sequence[Sequence[float]]]):
    """Sum local scores (arrival-order independent) into joint log-intensities."""

    if set(per_owner) != {o.name for o in spec.owners}:
        raise ValueError("score owners incomplete")
    lengths = {len(per_owner[o.name]) for o in spec.owners}
    if len(lengths) != 1:
        raise ValueError("score roster mismatch")
    n = lengths.pop()
    total = []
    for i in range(n):
        cols = []
        for o in spec.owners:
            vec = per_owner[o.name][i]
            if len(vec) != spec.width:
                raise ValueError("score shape")
            cols.append(vec)
        total.append(tuple(math.fsum(c[j] for c in cols) for j in range(spec.width)))
    return tuple(total)


def roster_digest(pairs) -> str:
    return digest(sorted(pairs))


def time_window(ends, start, stop):
    """Exposure of each interval to the prediction window ``(start, stop]``."""

    if not 0 <= start < stop <= ends[-1]:
        raise ValueError("prediction window outside grid")
    left = 0.0
    out = []
    for right in ends:
        out.append(max(0.0, min(stop, right) - max(start, left)))
        left = right
    return tuple(out)


def predict_from_rows(spec: FederationSpec, lam, weights, duration):
    """Joint survival and cause incidence at the cutoff, weighted per person.

    ``lam`` is the composed joint log-intensity (an exchanged intermediate),
    ``weights`` and ``duration`` come from the one owner that holds entry/exit.
    Nothing else is needed, so no raw record crosses an owner boundary.
    """

    if len(weights) != len(lam):
        raise ValueError("prediction roster mismatch")
    mass = math.fsum(weights)
    if mass <= 0:
        raise ValueError("empty prediction cohort")
    if len(duration) != spec.bins:
        raise ValueError("prediction window shape")
    survivals = []
    incidences = [ZERO] * spec.causes
    for row, w in zip(lam, weights):
        if len(row) != spec.width:
            raise ValueError("joint score shape")
        s = 1.0
        cum = [ZERO] * spec.causes
        for b in range(spec.bins):
            rates = [math.exp(row[b * spec.causes + c]) for c in range(spec.causes)]
            total = math.fsum(rates)
            if not math.isfinite(total) or total <= 0:
                raise ValueError("unrepresentable joint intensity")
            event_mass = s * (-math.expm1(-total * duration[b]))
            for c in range(spec.causes):
                cum[c] += event_mass * (rates[c] / total)
            s *= math.exp(-total * duration[b])
        survivals.append(w * s)
        for c in range(spec.causes):
            incidences[c] += w * cum[c]
    return dict(survival=math.fsum(survivals) / mass, incidence=[v / mass for v in incidences], mass=mass)


def committed_versions(states: Mapping[str, OwnerState]):
    return tuple((n, states[n].version) for n in sorted(states))


def state_view(states: Mapping[str, OwnerState]):
    return {n: (st.version, st.fingerprint()) for n, st in states.items()}


def audit_roster(rosters: Mapping[str, Sequence[Tuple[str, int]]]):
    """Explain how the jointly eligible roster was formed.

    Returns a structured, item-by-item report: for every identity seen at any
    owner, which owners hold it, whether its revision agrees, and why it did or
    did not take part in the round.  Padding positions never appear here because
    they carry no identity.
    """

    names = sorted(rosters)
    tables = {}
    for name in names:
        table = {}
        for rid, rev in rosters[name]:
            if rid in table:
                raise ValueError(f"duplicate identity {rid} at {name}")
            table[rid] = rev
        tables[name] = table
    seen = sorted(set().union(*(set(t) for t in tables.values()))) if tables else []
    rows = []
    eligible = []
    for rid in seen:
        holders = [n for n in names if rid in tables[n]]
        revisions = {n: tables[n][rid] for n in holders}
        missing = [n for n in names if rid not in tables[n]]
        if len(set(revisions.values())) > 1:
            reason = "revision_mismatch"
        elif missing:
            reason = "missing_owner"
        else:
            reason = "eligible"
            eligible.append(rid)
        rows.append(
            dict(
                id=rid,
                holders=holders,
                missing=missing,
                revisions=revisions,
                reason=reason,
                eligible=reason == "eligible",
            )
        )
    return dict(owners=names, rows=tuple(rows), eligible=tuple(eligible))


def roster_report_digest(report) -> str:
    """Stable digest over the identity report (no features or outcomes)."""

    return digest([report["owners"], [(r["id"], tuple(r["holders"]), tuple(sorted(r["revisions"])), r["reason"]) for r in report["rows"]]])
