"""Pure-Python centralized reference used only for numerical comparison.

This module loads the complete record set (the "legally merged" reference the
task asks us to match).  It is *not* used by the federated runtime; the
benchmark and tests call it to check that partitioned updates agree with
whole-cohort training to 1e-12.
"""

import math


def prepare(rows, causes, ends):
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate subjects")
    columns = sorted(k for k in rows[0] if k not in ("id", "entry", "exit", "cause", "weight"))
    ends = tuple(float(e) for e in ends)
    feats = []
    weights = []
    cause = []
    exposure = []
    event_bin = []
    for r in rows:
        feats.append(tuple(float(r[c]) for c in columns))
        weights.append(float(r.get("weight", 1.0)))
        k = int(r["cause"])
        if not 0 <= k <= causes:
            raise ValueError("cause")
        cause.append(k)
        e = float(r["entry"])
        x = float(r["exit"])
        if not 0 <= e < x <= ends[-1]:
            raise ValueError("outside grid")
        left = 0.0
        dt = []
        for right in ends:
            dt.append(max(0.0, min(x, right) - max(e, left)))
            left = right
        exposure.append(tuple(dt))
        b = 0
        while b < len(ends) and ends[b] < x:
            b += 1
        if b >= len(ends):
            raise ValueError("outside grid")
        event_bin.append(b)
    return dict(
        ids=ids,
        columns=columns,
        feats=feats,
        weights=weights,
        cause=cause,
        exposure=exposure,
        event_bin=event_bin,
        ends=ends,
    )


def joint_log_rates(data, intercept, feature_parameters):
    """log lambda[b][c] = intercept[b][c] + sum_f x_f * beta[f][b][c]."""

    columns = data["columns"]
    bins = len(data["ends"])
    causes = len(intercept[0])
    out = []
    for x in data["feats"]:
        row = []
        for b in range(bins):
            for c in range(causes):
                terms = [intercept[b][c]]
                for f, name in enumerate(columns):
                    terms.append(x[f] * feature_parameters[name][b][c])
                row.append(math.fsum(terms))
        out.append(tuple(row))
    return tuple(out)


def loss_and_grad(data, lam):
    """Mean weighted loss and the derivative w.r.t. the joint log-intensity."""

    bins = len(data["ends"])
    causes = len(lam[0]) // bins
    total = 0.0
    factors = []
    for i, row in enumerate(lam):
        dt = data["exposure"][i]
        w = data["weights"][i]
        hazards = []
        exp_row = []
        for b in range(bins):
            rates = []
            for c in range(causes):
                rates.append(math.exp(row[b * causes + c]))
            hazards.append(dt[b] * math.fsum(rates))
            exp_row.extend(rates)
        eb = data["event_bin"][i]
        k = data["cause"][i]
        event_term = row[eb * causes + k - 1] if k else 0.0
        total += w * (math.fsum(hazards) - event_term)
        factors.append(
            tuple(
                w * (dt[b] * exp_row[b * causes + c] - (1.0 if (k == c + 1 and eb == b) else 0.0))
                for b in range(bins)
                for c in range(causes)
            )
        )
    mass = math.fsum(data["weights"])
    return total / mass, mass, factors


def project_gradients(data, factors, mass, intercept, feature_parameters):
    """Gradient of every parameter, via the same per-person factors."""

    bins = len(data["ends"])
    causes = len(intercept[0])
    beta_grad = [[math.fsum(factors[i][b * causes + c] for i in range(len(factors))) / mass for c in range(causes)] for b in range(bins)]
    xgrad = {}
    for f, name in enumerate(data["columns"]):
        cols = []
        for b in range(bins):
            cols.append(
                [
                    math.fsum(factors[i][b * causes + c] * data["feats"][i][f] for i in range(len(factors))) / mass
                    for c in range(causes)
                ]
            )
        xgrad[name] = cols
    return beta_grad, xgrad


def train(data, intercept, feature_parameters, steps, lr=0.01, momentum=0.8):
    bins = len(data["ends"])
    causes = len(intercept[0])
    beta = [list(r) for r in intercept]
    bvel = [[0.0] * causes for _ in range(bins)]
    feats = {k: [list(r) for r in v] for k, v in feature_parameters.items()}
    fvel = {k: [[0.0] * causes for _ in range(bins)] for k in feats}
    history = []
    for step in range(1, steps + 1):
        lam = joint_log_rates(data, beta, feats)
        loss_sum, mass, factors = loss_and_grad(data, lam)
        bg, xg = project_gradients(data, factors, mass, beta, feats)
        for b in range(bins):
            for c in range(causes):
                bvel[b][c] = momentum * bvel[b][c] + bg[b][c]
                beta[b][c] -= lr * bvel[b][c]
        for name in feats:
            for b in range(bins):
                for c in range(causes):
                    fvel[name][b][c] = momentum * fvel[name][b][c] + xg[name][b][c]
                    feats[name][b][c] -= lr * fvel[name][b][c]
        history.append(dict(step=step, loss=loss_sum, mass=mass, log_rates=[list(r) for r in beta]))
    return beta, bvel, feats, fvel, history


def predict_state(lam_row, bins, causes, duration):
    s = 1.0
    incidence = [0.0] * causes
    for b in range(bins):
        rates = [math.exp(lam_row[b * causes + c]) for c in range(causes)]
        total = math.fsum(rates)
        event_mass = s * (-math.expm1(-total * duration[b]))
        for c in range(causes):
            incidence[c] += event_mass * (rates[c] / total)
        s *= math.exp(-total * duration[b])
    return s, incidence


def population_predict(data, lam, start, stop):
    duration = []
    left = 0.0
    for right in data["ends"]:
        duration.append(max(0.0, min(stop, right) - max(start, left)))
        left = right
    mass = math.fsum(data["weights"])
    surv = []
    inc = [0.0] * (len(lam[0]) // len(data["ends"]))
    for i, row in enumerate(lam):
        s, inc_i = predict_state(row, len(data["ends"]), len(inc), duration)
        surv.append(data["weights"][i] * s)
        for c in range(len(inc)):
            inc[c] += data["weights"][i] * inc_i[c]
    return dict(survival=math.fsum(surv) / mass, incidence=[v / mass for v in inc])
