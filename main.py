"""Undervisited Radar — predict which low-visit games break out.

For every snapshot file ``<id>.in`` in the input directory, each game with
``visits < 25000`` is scored by an ensemble of a standardised logistic
regression and gradient-boosted decision stumps.  A seeded Monte-Carlo
simulation then picks how many of the top-ranked ids to emit so that the
expected value under the contest's rank-weighted scoring rule is maximal.
Results are written as ``{"ranked": [...]}`` to ``<id>.out``.

Pure standard library, fully deterministic.
"""

import json
import math
import os
import random

# Parameters fitted offline on the labelled practice weeks (data, verbatim).
MODEL = {"w":[0.484562,0.169693,-0.07602,-0.008316,0.208183,0.1668,0.554095,-0.241896,0.179131,-0.291134,-0.291939,0.055054,-0.906652,-0.2685,0.562057,-0.104698,-0.061545,0.366182],"b":-4.74032,"means":[4.727516,4.712229,8.060291,3.651685,0.524672,2.557692,0.079928,0.061672,0.41875,0.004852,0.216668,0.699724,0.515982,0.557601,-2.199176,0.095484,0.382774,4.11637],"stds":[1.571009,1.546112,1.31499,1.480906,0.29847,0.557381,0.500877,0.96962,0.345044,0.407921,0.398798,0.811264,0.626254,0.19586,1.635495,0.293882,1.133282,1.832094],"gb_base":-3.502284,"gb_lr":0.08,"trees":[[7,79717.222917,[22,350.099598,-0.75255,0.23241],[14,0.681537,-0.18494,3.51825]],[7,79717.222917,[22,350.099598,-0.73715,0.22164],[14,0.681537,-0.1808,3.09156]],[7,79717.222917,[22,350.099598,-0.72157,0.21137],[14,0.681537,-0.17677,2.70397]],[7,79717.222917,[22,350.099598,-0.70583,0.20156],[14,0.837157,0.06634,2.3289]],[7,79717.222917,[22,350.099598,-0.68994,0.19222],[14,0.837157,0.06418,2.06163]],[7,79717.222917,[22,350.099598,-0.67393,0.1833],[22,174.978124,-0.1197,1.86468]],[7,79717.222917,[1,441.5,-0.64701,0.21308],[14,0.681537,-0.21038,1.73883]],[22,349.426437,[1,616.5,-0.64662,0.31293],[18,0.498179,1.67884,-0.39869]],[7,79717.222917,[22,85.334095,-0.7303,-0.01561],[14,0.530002,-0.26159,1.42934]],[22,349.426437,[1,616.5,-0.62173,0.27305],[18,0.296418,1.47531,-0.27431]],[22,165.955587,[22,80.477844,-0.67456,-0.06488],[18,0.396455,1.20747,-0.45882]],[7,79717.222917,[14,0.226336,0.00724,-0.68358],[14,0.530002,-0.27208,1.11961]],[22,349.426437,[1,616.5,-0.5904,0.2362],[18,0.498179,1.08497,-0.36862]],[20,1.35642,[22,350.630127,-0.61509,0.03389],[22,150.031709,-0.27679,0.96275]],[22,82.817143,-0.63641,[18,0.425756,0.7911,-0.43904]],[20,1.35642,[22,350.630127,-0.5898,0.02079],[1,760.5,-0.01711,0.9867]],[22,82.817143,-0.61256,[18,0.425756,0.68235,-0.42399]],[20,1.35642,[18,0.259192,-0.03044,-0.59516],[22,150.031709,-0.26335,0.7031]],[22,82.817143,-0.58938,[18,0.425756,0.58012,-0.40578]],[12,0.089904,[20,11.216667,-0.49688,0.2963],[20,4.470328,0.83857,-0.29067]],[22,349.426437,[1,616.5,-0.51367,0.17325],[14,0.789989,-0.08598,0.7787]],[22,82.817143,-0.55896,[18,0.425756,0.49806,-0.38598]],[18,0.2808,[22,146.61287,-0.37845,0.57111],[17,0.367238,-0.07569,-0.58517]],[8,59.5,[12,-0.021149,-0.41375,0.4159],-0.60366],[22,82.817143,-0.53113,[1,718.0,-0.11309,0.57294]],[12,0.089904,[14,0.194132,0.12293,-0.5827],[20,4.470328,0.67295,-0.32606]],[8,59.5,[12,0.145693,-0.08407,0.59052],-0.58569],[22,82.817143,-0.51088,[1,718.0,-0.11357,0.5174]],[8,59.5,[10,0.047254,-0.2421,0.4116],-0.5697],[18,0.2808,[22,146.61287,-0.34662,0.41811],[17,0.367238,-0.03548,-0.5492]],[8,59.5,[12,-0.021149,-0.38587,0.30858],-0.55365],[8,59.5,[12,0.145693,-0.10393,0.48896],-0.54238],[22,82.817143,-0.47189,[1,718.0,-0.13106,0.42973]],[8,59.5,[10,0.047254,-0.24098,0.33146],-0.52738],[12,-0.011496,-0.48238,[22,385.99493,-0.17476,0.38643]],[18,0.2808,[4,525.142857,-0.1015,0.54816],[17,0.367238,-0.00151,-0.51879]],[8,59.5,[17,0.84446,-0.10649,0.43708],-0.51115],[12,-0.011496,-0.46204,[22,87.916995,-0.33437,0.26264]],[8,59.5,[14,0.206489,0.54279,-0.04946],-0.49877],[12,-0.011496,-0.45066,[12,0.16497,-0.08725,0.45152]],[8,59.5,[14,0.206489,0.52082,-0.04887],-0.48637],[12,-0.011496,-0.43966,[1,575.5,-0.16514,0.33196]],[8,59.5,[17,1.030498,-0.07485,0.45453],-0.47479],[18,0.475241,[17,0.848026,-0.11302,0.40197],-0.448],[10,0.046918,[7,174993.037388,-0.44822,0.05131],[21,1.807811,-0.21193,0.30721]],[8,59.5,[14,0.206489,0.50954,-0.06209],-0.45996],[12,-0.011496,-0.41528,[12,0.16497,-0.08448,0.3968]],[18,0.475241,[17,0.848026,-0.10542,0.36449],-0.42828],[10,0.046918,[7,174993.037388,-0.42942,0.04281],[21,1.807811,-0.19189,0.27794]],[8,59.5,[14,0.206489,0.50119,-0.06824],-0.44403],[15,0.017524,[22,66.305282,-0.37643,0.3206],[12,0.157226,-0.43163,0.28124]],[16,0.042535,[1,552.0,-0.11392,0.5754],[12,0.145936,-0.40814,0.25218]],[18,0.475241,[5,707.5,-0.33961,0.18931],-0.40845],[10,0.046918,[7,174993.037388,-0.4081,0.03292],[14,0.203052,0.43522,-0.02343]],[8,59.5,[14,0.206489,0.4729,-0.06881],-0.42228],[6,31423.0,[14,0.189661,0.26885,-0.3072],[14,0.798856,-0.25305,0.64605]],[12,-0.011496,-0.37795,[1,575.5,-0.13864,0.26325]],[10,0.046918,[12,0.174803,-0.37079,0.05623],[17,0.840303,-0.05724,0.34812]],[8,59.5,[14,0.206489,0.44999,-0.06221],-0.41108],[15,0.017524,[14,0.993962,0.31316,-0.33619],[12,0.157226,-0.40295,0.25625]],[18,0.475241,[17,0.848026,-0.09279,0.31977],-0.38782],[16,0.042535,[1,552.0,-0.10444,0.51347],[12,0.145936,-0.37792,0.22658]],[10,0.046918,[6,25152.0,-0.38651,0.02099],[14,0.203052,0.39478,-0.01642]],[8,59.5,[14,0.206489,0.42466,-0.05802],-0.3959],[11,15.45,[1,699.5,-0.43,0.1079],[15,-0.013013,0.47243,-0.11842]]]}

# Score weight of a correct pick at 1-based rank r is 1 / log2(r + 1).
WEIGHTS = [1.0 / math.log2(r + 2) for r in range(10)]

ELIGIBLE_BELOW = 25000
N_TRIALS = 1200
POOL_DEPTH = 30


def _avg(seq):
    return sum(seq) / len(seq) if seq else 0.0


def _log_trend(vals):
    """Least-squares slope / R^2 / last-point residual of log(vals + 1)."""
    ys = [math.log(v + 1.0) for v in vals]
    n = len(ys)
    if n < 2:
        return 0.0, 0.0, 0.0
    if n == 2:
        return ys[1] - ys[0], 1.0, 0.0
    xbar = (n - 1) / 2.0
    ybar = _avg(ys)
    sxx = sum((i - xbar) ** 2 for i in range(n))
    if sxx <= 0:
        return 0.0, 0.0, 0.0
    slope = sum((i - xbar) * (y - ybar) for i, y in enumerate(ys)) / sxx
    tot = sum((y - ybar) ** 2 for y in ys)
    res = sum((y - (ybar + slope * (i - xbar))) ** 2 for i, y in enumerate(ys))
    r2 = max(0.0, 1.0 - res / tot) if tot > 1e-9 else 0.0
    resid = ys[-1] - (ybar + slope * ((n - 1) - xbar))
    return slope, r2, resid


def extract_features(game):
    """Compute the (logistic, tree) feature vectors for one game dict."""
    daily = [float(x) for x in game["daily_visits"]]
    visits = float(game["visits"])
    favs = float(game["favorites"])
    sess = float(game["avg_session_min"])
    age = float(game["days_since_release"])

    live = [v for v in daily if v > 0]
    n_live = len(live)

    tail1 = daily[-1] if daily else 0.0
    tail2 = sum(daily[-2:]) / 2.0 if daily else 0.0
    tail3 = sum(daily[-3:]) / 3.0 if daily else 0.0
    prior3 = sum(daily[-6:-3]) / 3.0 if len(daily) >= 6 else 0.0
    tail7 = sum(daily[-7:]) / 7.0 if daily else 0.0
    head7 = sum(daily[:7]) / 7.0 if daily else 0.0
    total = sum(daily)
    fav_rate = favs / max(1.0, visits)

    slope, r2, resid = _log_trend(live)
    if n_live >= 5:
        recent = [math.log(v + 1.0) for v in live[-5:]]
        centre = _avg(recent)
        slope5 = sum((i - 2.0) * (y - centre) for i, y in enumerate(recent)) / 10.0
    else:
        slope5 = slope

    by_size = sorted(live, reverse=True)
    top = by_size[0] if by_size else 0.0
    runner_up = by_size[1] if len(by_size) > 1 else top
    middle = by_size[len(by_size) // 2] if len(by_size) >= 3 else runner_up
    spike_vs_second = math.log((top + 1.0) / (runner_up + 1.0))
    spike_vs_middle = math.log((top + 1.0) / (middle + 1.0))
    fall_from_peak = math.log((top + 1.0) / (tail1 + 1.0))
    if n_live > 1:
        steady = sum(
            1 for i in range(1, n_live) if live[i] >= live[i - 1] * 0.95
        ) / max(1, n_live - 1)
    else:
        steady = 0.0

    flat_30 = visits + 30.0 * tail3
    drift = max(-0.15, min(0.12, 0.5 * slope + 0.5 * slope5))
    level = tail2
    gained = 0.0
    factor = math.exp(drift)
    for _ in range(30):
        level *= factor
        gained += level
    proj_30 = visits + gained

    logistic_feats = [
        math.log(tail1 + 1.0),
        math.log(tail3 + 1.0),
        math.log(visits + 1.0),
        math.log(age + 1.0),
        fav_rate * 10.0,
        math.log(sess + 1.0),
        slope * 5.0,
        slope5 * 5.0,
        r2,
        resid,
        spike_vs_second,
        spike_vs_middle,
        fall_from_peak,
        steady,
        math.log(max(1.0, proj_30) / 100000.0),
        1.0 if age <= 3 else 0.0,
        math.log((tail3 + 10.0) / (prior3 + 10.0)),
        math.log(1.0 + fav_rate * sess * tail3),
    ]
    tree_feats = [
        visits,
        tail1,
        tail2,
        tail3,
        tail7,
        total,
        flat_30,
        proj_30,
        age,
        n_live,
        fav_rate,
        sess,
        slope,
        slope5,
        r2,
        resid,
        spike_vs_second,
        spike_vs_middle,
        fall_from_peak,
        steady,
        (tail3 + 10.0) / (prior3 + 10.0),
        (tail7 + 10.0) / (head7 + 10.0),
        fav_rate * sess * tail3,
    ]
    return logistic_feats, tree_feats


def _logistic(z):
    return 1.0 / (1.0 + math.exp(-z))


def predict(logistic_feats, tree_feats):
    """Blend the two model heads into one breakout probability."""
    w = MODEL["w"]
    mu = MODEL["means"]
    sd = MODEL["stds"]
    z = MODEL["b"] + sum(
        w[j] * (logistic_feats[j] - mu[j]) / sd[j] for j in range(len(w))
    )
    p_reg = _logistic(max(-30.0, min(30.0, z)))

    score = MODEL["gb_base"]
    step = MODEL["gb_lr"]
    for stump in MODEL["trees"]:
        node = stump
        while isinstance(node, list):
            node = node[2] if tree_feats[node[0]] <= node[1] else node[3]
        score += step * node
    p_boost = _logistic(max(-20.0, min(20.0, score)))

    return 0.7 * p_reg + 0.3 * p_boost


def rank_snapshot(games):
    """Return the chosen ordered id list for one snapshot's games."""
    candidates = [g for g in games if g.get("visits", 0) < ELIGIBLE_BELOW]
    if not candidates:
        return []

    ranked = []
    for g in candidates:
        lf, tf = extract_features(g)
        ranked.append((str(g["id"]), predict(lf, tf)))
    ranked.sort(key=lambda pair: (-pair[1], pair[0]))

    # Simulate breakouts of the leading candidates to price each list size.
    rng = random.Random(42)
    lead = [p for _, p in ranked[:POOL_DEPTH]]
    outcomes = []
    for _ in range(N_TRIALS):
        hits = [1 if rng.random() < p else 0 for p in lead]
        outcomes.append((hits, sum(hits)))

    chosen = 0
    best_value = sum(1.0 for _, t in outcomes if t == 0) / N_TRIALS
    for k in range(1, min(10, len(ranked)) + 1):
        acc = 0.0
        for hits, t in outcomes:
            if t == 0:
                continue
            got = sum(WEIGHTS[i] for i in range(k) if hits[i])
            best = sum(WEIGHTS[: max(k, min(t, 10))])
            acc += got / best
        value = acc / N_TRIALS
        if value > best_value:
            best_value = value
            chosen = k

    # Fallback: when the simulation prices every list at zero yet the whole
    # eligible pool is small, still name the single likeliest game.
    if chosen == 0 and len(candidates) <= 10 and ranked:
        chosen = 1
    return [gid for gid, _ in ranked[:chosen]]


def main():
    src = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    dst = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(dst, exist_ok=True)
    for name in sorted(os.listdir(src)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(src, name), "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        picks = rank_snapshot(payload.get("games", []))
        target = os.path.join(dst, name[:-3] + ".out")
        with open(target, "w", encoding="utf-8") as fh:
            json.dump({"ranked": picks}, fh, separators=(",", ":"))


if __name__ == "__main__":
    main()
