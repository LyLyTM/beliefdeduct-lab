"""Exact belief tracking and planning for small social-deduction games.

Model (defined by this lab, inspired by the POSG -> POMDP reduction in
arXiv:2612.36094; only the abstract was read):

- There are ``n`` other players, exactly ``k`` of them are spies.  The hidden
  state is the spy assignment (a k-subset).  The controlled agent is good and
  knows its own role.
- Each round every player emits a binary signal (1 = suspicious act).
  A spy emits 1 with probability ``p_spy``, a good player with ``p_good``
  (deception = spies pushing ``p_spy`` towards ``p_good``).
- An "LLM" supplies likelihoods ``q_spy, q_good`` to a symbolic tracker,
  which may be miscalibrated (q != p).  The tracker computes the exact
  posterior over assignments with Fraction arithmetic.
- A planner may interrogate one player per step (a noisy test) or pick a
  mission team; both are evaluated exactly by enumerating the outcome tree.

Everything is exact rational arithmetic unless a function says float
(entropy / log score / likelihood tempering).
"""
from fractions import Fraction
from itertools import combinations, product
from math import comb, log

F = Fraction


def assignments(n, k):
    return [frozenset(c) for c in combinations(range(n), k)]


def _lik(counts, total, assign, q_spy, q_good):
    """Likelihood of per-player one-counts under an assignment."""
    out = F(1)
    for i, c in enumerate(counts):
        q = q_spy if i in assign else q_good
        out *= comb(total, c) * q ** c * (1 - q) ** (total - c)
    return out


def posterior(n, k, counts, total, q_spy, q_good, prior=None):
    """Exact posterior over assignments from one-counts (sufficient stats)."""
    assigns = assignments(n, k)
    if prior is None:
        prior = {a: F(1, len(assigns)) for a in assigns}
    un = {a: prior[a] * _lik(counts, total, a, q_spy, q_good) for a in assigns}
    z = sum(un.values())
    if z == 0:
        raise ValueError("observation has zero likelihood under every assignment")
    return {a: v / z for a, v in un.items()}


def _scores(counts, total, q_spy, q_good):
    """Per-player likelihood ratio spy/good; assignment weight ~ prod scores."""
    return [(q_spy / q_good) ** c * ((1 - q_spy) / (1 - q_good)) ** (total - c)
            for c in counts]


def posterior_fast(n, k, counts, total, q_spy, q_good):
    assigns = assignments(n, k)
    s = _scores(counts, total, q_spy, q_good)
    un = {}
    for a in assigns:
        w = F(1)
        for i in a:
            w *= s[i]
        un[a] = w
    z = sum(un.values())
    return {a: v / z for a, v in un.items()}


def posterior_sequential(n, k, rounds, q_spy, q_good):
    """Independent oracle: update one signal at a time, no count statistics.

    ``rounds`` is a list of signal tuples (one 0/1 per player per round).
    """
    assigns = assignments(n, k)
    post = {a: F(1, len(assigns)) for a in assigns}
    for sig in rounds:
        un = {}
        for a in assigns:
            w = post[a]
            for i, s in enumerate(sig):
                q = q_spy if i in a else q_good
                w *= q if s else (1 - q)
            un[a] = w
        z = sum(un.values())
        post = {a: v / z for a, v in un.items()}
    return post


def marginals(post, n):
    return [sum(p for a, p in post.items() if i in a) for i in range(n)]


def map_set(post):
    best = max(post.values())
    return [a for a, p in post.items() if p == best], best


def count_vectors(n, total):
    return product(range(total + 1), repeat=n)


def evaluate_tracker(n, k, total, p_spy, p_good, q_spy, q_good):
    """Exact expected performance of the tracker over all count vectors.

    Returns dict with MAP accuracy (tie-credit 1/|MAP set| and strict-unique),
    expected posterior mass on the true assignment, expected Brier score,
    expected log score (float) and expected posterior entropy (float, bits).
    """
    assigns = assignments(n, k)
    prior = F(1, len(assigns))
    acc_tie = acc_strict = post_true = brier = F(0)
    log_score = entropy = 0.0
    cache = {}
    for true in assigns:
        for counts in count_vectors(n, total):
            w = prior * _lik(counts, total, true, p_spy, p_good)
            if w == 0:
                continue
            if counts not in cache:
                cache[counts] = posterior_fast(n, k, counts, total, q_spy, q_good)
            post = cache[counts]
            ms, _ = map_set(post)
            if true in ms:
                acc_tie += w / len(ms)
                if len(ms) == 1:
                    acc_strict += w
            post_true += w * post[true]
            brier += w * sum((post[a] - (1 if a == true else 0)) ** 2
                              for a in assigns)
            log_score += float(w) * log(float(post[true])) if post[true] else -1e18
            entropy += float(w) * (-sum(float(p) * log(float(p), 2)
                                         for p in post.values() if p))
    return {"map_acc_tie": acc_tie, "map_acc_strict": acc_strict,
            "post_true": post_true, "brier": brier,
            "log_score": log_score, "entropy_bits": entropy}


def _orbit_representatives(n, total):
    """Sorted-descending count vectors with orbit size under S_n."""
    from itertools import combinations_with_replacement
    from collections import Counter
    out = []
    for c in combinations_with_replacement(range(total + 1), n):
        c = tuple(sorted(c, reverse=True))
        mult = Counter(c)
        size = 1
        remaining = n
        for m in mult.values():
            size *= comb(remaining, m)
            remaining -= m
        out.append((c, size))
    return out


def evaluate_tracker_fast(n, k, total, p_spy, p_good, q_spy, q_good):
    """Same quantities as evaluate_tracker, aggregated over S_n orbits of
    count vectors.  For a representative c* the sum over its orbit and over
    all true assignments equals orbit_size/C(n,k) times the sum over true
    assignments at c* (relabeling argument); verified against the brute
    version in tests."""
    assigns = assignments(n, k)
    prior = F(1, len(assigns))
    acc_tie = acc_strict = post_true = brier = F(0)
    log_score = entropy = 0.0
    for counts, orbit_size in _orbit_representatives(n, total):
        post = posterior_fast(n, k, counts, total, q_spy, q_good)
        ms, _ = map_set(post)
        ent = -sum(float(p) * log(float(p), 2) for p in post.values() if p)
        scale = F(orbit_size)
        for true in assigns:
            w = prior * scale * _lik(counts, total, true, p_spy, p_good)
            if w == 0:
                continue
            if true in ms:
                acc_tie += w / len(ms)
                if len(ms) == 1:
                    acc_strict += w
            post_true += w * post[true]
            brier += w * sum((post[a] - (1 if a == true else 0)) ** 2
                              for a in assigns)
            log_score += float(w) * log(float(post[true])) if post[true] else -1e18
            entropy += float(w) * ent
    return {"map_acc_tie": acc_tie, "map_acc_strict": acc_strict,
            "post_true": post_true, "brier": brier,
            "log_score": log_score, "entropy_bits": entropy}


def calibration(n, k, total, p_spy, p_good, q_spy, q_good):
    """Exact calibration of marginals: for each distinct posterior marginal
    value v, the true frequency of being a spy among (player, outcome) pairs
    weighted by outcome probability.  Returns sorted [(v, freq, weight)]."""
    assigns = assignments(n, k)
    prior = F(1, len(assigns))
    agg = {}
    cache = {}
    for true in assigns:
        for counts in count_vectors(n, total):
            w = prior * _lik(counts, total, true, p_spy, p_good)
            if w == 0:
                continue
            if counts not in cache:
                cache[counts] = posterior_fast(n, k, counts, total, q_spy, q_good)
            post = cache[counts]
            for i, v in enumerate(marginals(post, n)):
                slot = agg.setdefault(v, [F(0), F(0)])
                slot[0] += w * (1 if i in true else 0)
                slot[1] += w
    return sorted((v, s / wt, wt) for v, (s, wt) in agg.items())


# ---------------------------------------------------------------- planner
def _test_posterior(post, i, outcome, a_spy, a_good):
    un = {}
    for a, p in post.items():
        q = a_spy if i in a else a_good
        un[a] = p * (q if outcome else 1 - q)
    z = sum(un.values())
    return {a: v / z for a, v in un.items()}, z


def optimal_interrogation_value(post, n, horizon, a_spy, a_good):
    """Exact DP: max expected terminal max-posterior (belief value).

    The planner believes its own likelihoods (a_spy, a_good); outcomes are
    weighted by the posterior predictive.  Returns (value, first_action).
    """
    if horizon == 0:
        return max(post.values()), None
    best, best_i = None, None
    for i in range(n):
        val = F(0)
        for outcome in (0, 1):
            nxt, z = _test_posterior(post, i, outcome, a_spy, a_good)
            if z == 0:
                continue
            sub, _ = optimal_interrogation_value(nxt, n, horizon - 1,
                                                 a_spy, a_good)
            val += z * sub
        if best is None or val > best:
            best, best_i = val, i
    return best, best_i


def _entropy(post):
    return -sum(float(p) * log(float(p), 2) for p in post.values() if p)


def policy_value(n, k, horizon, a_spy, a_good, policy, p_spy=None, p_good=None):
    """Exact expected terminal performance of an interrogation policy.

    ``policy(post, step) -> player index`` (or 'random').  Outcomes follow the
    true test probabilities (p_spy/p_good default to the believed a_*), the
    tracker updates with believed likelihoods.  Returns (expected terminal
    max-posterior under belief, true P(MAP tie-credit correct)).
    """
    if p_spy is None:
        p_spy, p_good = a_spy, a_good
    assigns = assignments(n, k)
    prior = {a: F(1, len(assigns)) for a in assigns}

    def rec(post, true, step):
        if step == horizon:
            ms, best = map_set(post)
            credit = F(1, len(ms)) if true in ms else F(0)
            return best, credit
        choice = policy(post, step)
        options = range(n) if choice == "random" else [choice]
        tot_belief = tot_credit = F(0)
        for i in options:
            for outcome in (0, 1):
                q_true = p_spy if i in true else p_good
                w = q_true if outcome else 1 - q_true
                if w == 0:
                    continue
                nxt, _ = _test_posterior(post, i, outcome, a_spy, a_good)
                b, c = rec(nxt, true, step + 1)
                tot_belief += w * b
                tot_credit += w * c
        m = len(list(options))
        return tot_belief / m, tot_credit / m

    belief = credit = F(0)
    for true in assigns:
        b, c = rec(prior, true, 0)
        belief += b / len(assigns)
        credit += c / len(assigns)
    return belief, credit


def greedy_entropy_policy(n, a_spy, a_good):
    def pol(post, step):
        best_i, best_gain = 0, None
        base = _entropy(post)
        for i in range(n):
            exp_h = 0.0
            for outcome in (0, 1):
                nxt, z = _test_posterior(post, i, outcome, a_spy, a_good)
                if z:
                    exp_h += float(z) * _entropy(nxt)
            gain = base - exp_h
            if best_gain is None or gain > best_gain + 1e-12:
                best_gain, best_i = gain, i
        return best_i
    return pol


def most_suspected_policy(n):
    def pol(post, step):
        m = marginals(post, n)
        return max(range(n), key=lambda i: m[i])
    return pol


def rotation_policy(n):
    return lambda post, step: step % n


# ---------------------------------------------------------------- missions
def team_fail_probability(post, team, sabotage):
    """P(mission fails): each spy on the team sabotages independently w.p. s."""
    ok = F(0)
    for a, p in post.items():
        spies_on = len(a & set(team))
        ok += p * (1 - sabotage) ** spies_on
    return 1 - ok


def best_team(post, n, size, sabotage):
    best, best_t = None, None
    for team in combinations(range(n), size):
        f = team_fail_probability(post, team, sabotage)
        if best is None or f < best:
            best, best_t = f, team
    return best_t, best


def lowest_marginal_team(post, n, size):
    m = marginals(post, n)
    return tuple(sorted(range(n), key=lambda i: m[i])[:size])


def evaluate_team_choice(n, k, total, p_spy, p_good, q_spy, q_good,
                         size, sabotage, chooser):
    """Exact expected mission success when the team is chosen from the
    posterior after ``total`` signal rounds.  chooser(post) -> team or
    'random'.  Success is computed under the true assignment."""
    assigns = assignments(n, k)
    prior = F(1, len(assigns))
    success = F(0)
    cache = {}
    for true in assigns:
        for counts in count_vectors(n, total):
            w = prior * _lik(counts, total, true, p_spy, p_good)
            if w == 0:
                continue
            if counts not in cache:
                cache[counts] = posterior_fast(n, k, counts, total, q_spy, q_good)
            post = cache[counts]
            choice = chooser(post)
            teams = list(combinations(range(n), size)) if choice == "random" \
                else [choice]
            for team in teams:
                spies_on = len(true & set(team))
                success += w * (1 - sabotage) ** spies_on / len(teams)
    return success


def best_teams(post, n, size, sabotage):
    scored = [(team_fail_probability(post, t, sabotage), t)
              for t in combinations(range(n), size)]
    best = min(s for s, _ in scored)
    return [t for s, t in scored if s == best], best


def lowest_marginal_teams(post, n, size):
    m = marginals(post, n)
    scored = [(sum(m[i] for i in t), t) for t in combinations(range(n), size)]
    best = min(s for s, _ in scored)
    return [t for s, t in scored if s == best]


def evaluate_team_choice_fast(n, k, total, p_spy, p_good, q_spy, q_good,
                              size, sabotage, teams_fn):
    """Orbit-aggregated team evaluation; teams_fn(post) returns the list of
    tied candidate teams and success averages over them (equivariant)."""
    assigns = assignments(n, k)
    prior = F(1, len(assigns))
    success = F(0)
    for counts, orbit_size in _orbit_representatives(n, total):
        post = posterior_fast(n, k, counts, total, q_spy, q_good)
        teams = teams_fn(post)
        for true in assigns:
            w = prior * orbit_size * _lik(counts, total, true, p_spy, p_good)
            if w == 0:
                continue
            for team in teams:
                spies_on = len(true & set(team))
                success += w * (1 - sabotage) ** spies_on / len(teams)
    return success


# ------------------------------------------------------- coordinated spies
def coordinated_round_distribution(n, true, p_spy, p_good, rho):
    """Distribution of one round's signal vector when spies coordinate:
    with prob. rho all spies copy one common Bernoulli(p_spy) draw,
    otherwise they act independently.  Marginals are unchanged."""
    dist = {}
    spies = sorted(true)
    goods = [i for i in range(n) if i not in true]
    for sig in product((0, 1), repeat=n):
        w_good = F(1)
        for i in goods:
            w_good *= p_good if sig[i] else 1 - p_good
        indep = F(1)
        for i in spies:
            indep *= p_spy if sig[i] else 1 - p_spy
        common = F(0)
        if len({sig[i] for i in spies}) <= 1 and spies:
            b = sig[spies[0]]
            common = p_spy if b else 1 - p_spy
        w = w_good * ((1 - rho) * indep + rho * common)
        if w:
            dist[sig] = w
    return dist


def evaluate_coordinated(n, k, rounds, p_spy, p_good, rho, temper=1.0):
    """Tracker assumes independence; truth has coordinated spies.

    Exact DP over per-player one-counts (sufficient for the tracker).
    ``temper`` < 1 raises the tracker's likelihood to that power
    (float path, labelled as such)."""
    assigns = assignments(n, k)
    prior = F(1, len(assigns))
    acc = post_true = brier = F(0)
    acc_f = post_true_f = brier_f = 0.0
    for true in assigns:
        dist = coordinated_round_distribution(n, true, p_spy, p_good, rho)
        states = {tuple([0] * n): F(1)}
        for _ in range(rounds):
            nxt = {}
            for counts, w in states.items():
                for sig, ws in dist.items():
                    nc = tuple(c + s for c, s in zip(counts, sig))
                    nxt[nc] = nxt.get(nc, F(0)) + w * ws
            states = nxt
        for counts, w in states.items():
            w *= prior
            if temper == 1.0:
                post = posterior_fast(n, k, counts, rounds, p_spy, p_good)
                ms, _ = map_set(post)
                if true in ms:
                    acc += w / len(ms)
                post_true += w * post[true]
                brier += w * sum((post[a] - (1 if a == true else 0)) ** 2
                                  for a in assigns)
            else:
                un = {}
                for a in assigns:
                    lw = 0.0
                    for i, c in enumerate(counts):
                        q = float(p_spy if i in a else p_good)
                        lw += c * log(q) + (rounds - c) * log(1 - q)
                    un[a] = temper * lw
                mx = max(un.values())
                ex = {a: 2.718281828459045 ** (v - mx) for a, v in un.items()}
                z = sum(ex.values())
                post = {a: v / z for a, v in ex.items()}
                best = max(post.values())
                ms = [a for a, p in post.items() if abs(p - best) < 1e-12]
                if true in ms:
                    acc_f += float(w) / len(ms)
                post_true_f += float(w) * post[true]
                brier_f += float(w) * sum(
                    (post[a] - (1 if a == true else 0)) ** 2 for a in assigns)
    if temper == 1.0:
        return {"map_acc_tie": acc, "post_true": post_true, "brier": brier}
    return {"map_acc_tie": acc_f, "post_true": post_true_f, "brier": brier_f}


# ------------------------------------------------------------- accusations
def accusation_likelihood(profile, true, n, alpha, beta):
    """One round of accusations: profile[i] = whom i accuses (never self).

    A good player accuses a spy with prob. alpha (uniform among spies),
    else a good other uniformly.  A spy never accuses a fellow spy with
    prob. beta (uniform among good), else accuses uniformly among others.
    """
    k = len(true)
    w = F(1)
    for i in range(n):
        t = profile[i]
        if i in true:
            if t in true:
                w *= (1 - beta) / (n - 1)
            else:
                w *= beta / (n - k) + (1 - beta) / (n - 1)
        else:
            if t in true:
                w *= alpha / k if k else 0
            else:
                others_good = n - k - 1
                w *= (1 - alpha) / others_good if others_good else 0
    return w


def evaluate_accusations(n, k, rounds, alpha, beta, coordinated=False):
    """Exact MAP accuracy from accusation profiles.  If coordinated, spies
    all accuse the same uniformly chosen good player (tracker unaware)."""
    assigns = assignments(n, k)
    prior = F(1, len(assigns))
    profiles = [p for p in product(range(n), repeat=n)
                if all(p[i] != i for i in range(n))]

    def true_weight(profile, true):
        if not coordinated:
            return accusation_likelihood(profile, true, n, alpha, beta)
        # good players as usual; spies jointly pick one good target
        w = F(1)
        goods = [i for i in range(n) if i not in true]
        for i in goods:
            t = profile[i]
            if t in true:
                w *= alpha / k
            else:
                w *= (1 - alpha) / (n - k - 1)
        targets = {profile[i] for i in true}
        if len(targets) != 1 or next(iter(targets)) in true:
            return F(0)
        return w / len(goods)

    acc = post_true = F(0)
    stack = [((), F(1), None)]  # seq, weight, true filled per assignment
    for true in assigns:
        seqs = [((), F(1))]
        for _ in range(rounds):
            seqs = [(s + (p,), w * true_weight(p, true))
                    for s, w in seqs for p in profiles
                    if true_weight(p, true)]
        for seq, w in seqs:
            w *= prior
            un = {}
            for a in assigns:
                lw = F(1)
                for p in seq:
                    lw *= accusation_likelihood(p, a, n, alpha, beta)
                un[a] = lw
            z = sum(un.values())
            post = {a: v / z for a, v in un.items()}
            ms, _ = map_set(post)
            if true in ms:
                acc += w / len(ms)
            post_true += w * post[true]
    return {"map_acc_tie": acc, "post_true": post_true}


# ---------------------------------------------------------- profile learning
def profile_posterior(grid, spy_ones, spy_total):
    """Posterior over a recurring opponent's spy-signal rate theta on a grid,
    from revealed past games where they were a spy (uniform prior)."""
    un = []
    for th in grid:
        un.append(comb(spy_total, spy_ones) * th ** spy_ones
                  * (1 - th) ** (spy_total - spy_ones))
    z = sum(un)
    return [u / z for u in un]


def profile_predictive(grid, spy_ones, spy_total):
    post = profile_posterior(grid, spy_ones, spy_total)
    return sum(p * th for p, th in zip(post, grid))


# --------------------------------------------------------- sequential accuse
def stopping_distribution(n, k, p_spy, p_good, tau, max_rounds):
    """Accuse (MAP) as soon as max posterior >= tau, else at max_rounds.

    Exact DP over canonical states: players sorted by (count, is_spy),
    which quotients out player permutations.  The posterior depends only
    on the count multiset, MAP correctness only on the spy positions in
    that canonical order."""
    assigns = assignments(n, k)
    prior = F(1, len(assigns))
    stop_prob = {}
    acc = F(0)
    # canonical state: tuple of (count, is_spy) sorted descending
    init = tuple(sorted([(0, 1)] * k + [(0, 0)] * (n - k), reverse=True))
    states = {init: F(1)}
    post_cache = {}
    for done in range(max_rounds + 1):
        nxt = {}
        for state, w in states.items():
            counts = tuple(c for c, _ in state)
            true = frozenset(i for i, (_, s) in enumerate(state) if s)
            if counts not in post_cache:
                post = posterior_fast(n, k, counts, done, p_spy, p_good) \
                    if done else {a: prior for a in assigns}
                post_cache[counts] = map_set(post)
            ms, best = post_cache[counts]
            if (done and best >= tau) or done == max_rounds:
                stop_prob[done] = stop_prob.get(done, F(0)) + w
                if true in ms:
                    acc += w / len(ms)
                continue
            for sig in product((0, 1), repeat=n):
                ws = F(1)
                for (_, is_spy), s in zip(state, sig):
                    q = p_spy if is_spy else p_good
                    ws *= q if s else 1 - q
                if ws == 0:
                    continue
                nc = tuple(sorted(
                    ((c + s, is_spy) for (c, is_spy), s in zip(state, sig)),
                    reverse=True))
                nxt[nc] = nxt.get(nc, F(0)) + w * ws
        states = nxt
        if not states:
            break
    expected_rounds = sum(F(r) * p for r, p in stop_prob.items())
    return {"stop_prob": stop_prob, "accuracy": acc,
            "expected_rounds": expected_rounds}
