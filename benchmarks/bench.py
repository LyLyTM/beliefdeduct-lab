"""Benchmark tables for beliefdeduct-lab (exact unless labelled float)."""
import time
from fractions import Fraction as F

from beliefdeduct.core import (
    assignments, evaluate_tracker_fast, calibration,
    optimal_interrogation_value, policy_value, greedy_entropy_policy,
    most_suspected_policy, rotation_policy, best_teams,
    lowest_marginal_teams, evaluate_team_choice_fast, evaluate_coordinated,
    evaluate_accusations, profile_predictive, stopping_distribution,
)

PS, PG = F(3, 5), F(1, 5)


def table(title):
    print(f"\n## {title}")


def main():
    t0 = time.time()
    table("1. Tracker accuracy vs rounds (n=5, k=2, p_spy=3/5, p_good=1/5, calibrated)")
    for t in (0, 1, 2, 3, 4, 6, 8, 10, 12):
        r = evaluate_tracker_fast(5, 2, t, PS, PG, PS, PG)
        print(f"T={t:2d} MAPacc={float(r['map_acc_tie']):.4f} "
              f"post_true={float(r['post_true']):.4f} "
              f"Brier={float(r['brier']):.4f} entropy={r['entropy_bits']:.3f} bits")

    table("2. Deception: spy mimicry p_spy -> p_good (T=6, tracker calibrated to 3/5)")
    for ps in (F(1, 5), F(3, 10), F(2, 5), F(1, 2), F(3, 5), F(4, 5)):
        r = evaluate_tracker_fast(5, 2, 6, ps, PG, PS, PG)
        print(f"p_spy={str(ps):>4} MAPacc={float(r['map_acc_tie']):.4f} "
              f"post_true={float(r['post_true']):.4f}")

    table("3. LLM likelihood miscalibration (true p=(3/5,1/5), T=6)")
    for q in [(PS, PG), (F(1, 2), PG), (F(2, 5), PG), (F(4, 5), PG),
              (F(9, 10), F(1, 10)), (PS, F(2, 5)), (PG, PS)]:
        r = evaluate_tracker_fast(5, 2, 6, PS, PG, *q)
        print(f"q=({q[0]},{q[1]}) MAPacc={float(r['map_acc_tie']):.4f} "
              f"post_true={float(r['post_true']):.4f} "
              f"Brier={float(r['brier']):.4f} log={r['log_score']:.3f}")

    table("4. Calibration of marginals (n=5,k=2,T=4): ECE exact")
    for q in [(PS, PG), (F(9, 10), F(1, 10)), (F(2, 5), PG)]:
        cal = calibration(5, 2, 4, PS, PG, *q)
        ece = sum(wt * abs(v - fr) for v, fr, wt in cal) / sum(
            wt for _, _, wt in cal)
        print(f"q=({q[0]},{q[1]}) ECE={float(ece):.4f} bins={len(cal)}")

    table("5. Interrogation planner (n=5,k=2, test 4/5 vs 1/5): expected MAP accuracy")
    prior = {a: F(1, 10) for a in assignments(5, 2)}
    for h in (1, 2, 3, 4, 5, 6):
        opt, _ = optimal_interrogation_value(prior, 5, h, F(4, 5), F(1, 5))
        greedy, _ = policy_value(5, 2, h, F(4, 5), F(1, 5),
                                 greedy_entropy_policy(5, F(4, 5), F(1, 5)))
        rot, _ = policy_value(5, 2, h, F(4, 5), F(1, 5), rotation_policy(5))
        susp, _ = policy_value(5, 2, h, F(4, 5), F(1, 5),
                               most_suspected_policy(5))
        print(f"H={h} optimal={float(opt):.4f} greedy-entropy={float(greedy):.4f} "
              f"rotation={float(rot):.4f} most-suspected={float(susp):.4f}")
    _, rand = policy_value(5, 2, 4, F(4, 5), F(1, 5), lambda p, s: "random")
    print(f"H=4 random={float(rand):.4f}")

    table("6. Mission team choice (n=5,k=2): expected success")
    for size, sab in ((3, F(1)), (2, F(1)), (3, F(1, 2))):
        for t in (0, 2, 4, 6):
            bt = evaluate_team_choice_fast(
                5, 2, t, PS, PG, PS, PG, size, sab,
                lambda post: best_teams(post, 5, size, sab)[0])
            lm = evaluate_team_choice_fast(
                5, 2, t, PS, PG, PS, PG, size, sab,
                lambda post: lowest_marginal_teams(post, 5, size))
            print(f"size={size} sabotage={sab} T={t} best-joint={float(bt):.4f} "
                  f"lowest-marginal={float(lm):.4f}")

    table("7. Coordinated spies (n=4,k=2,T=6): tracker assumes independence")
    for rho in (F(0), F(1, 2), F(1)):
        r = evaluate_coordinated(4, 2, 6, PS, PG, rho)
        print(f"rho={rho} MAPacc={float(r['map_acc_tie']):.4f} "
              f"post_true={float(r['post_true']):.4f} Brier={float(r['brier']):.4f}")
    for temp in (0.7, 0.5, 0.3):
        r = evaluate_coordinated(4, 2, 6, PS, PG, F(1), temper=temp)
        print(f"rho=1 temper={temp} (float) MAPacc={r['map_acc_tie']:.4f} "
              f"Brier={r['brier']:.4f}")
    indep = evaluate_accusations(4, 2, 2, F(3, 5), F(4, 5))
    coord = evaluate_accusations(4, 2, 2, F(3, 5), F(4, 5), coordinated=True)
    print(f"accusations n=4,2 rounds: independent MAPacc="
          f"{float(indep['map_acc_tie']):.4f} coordinated-same-target="
          f"{float(coord['map_acc_tie']):.4f}")

    table("8. Profile learning + sequential stopping")
    grid = [F(1, 10), F(3, 10), F(1, 2), F(7, 10), F(9, 10)]
    for ones, total in [(0, 0), (3, 10), (6, 10), (9, 10), (18, 30), (27, 30)]:
        print(f"past spy signals {ones}/{total}: predictive theta="
              f"{float(profile_predictive(grid, ones, total)):.4f}")
    for tau in (F(1, 2), F(7, 10), F(9, 10)):
        r = stopping_distribution(5, 2, PS, PG, tau, 12)
        print(f"stop tau={tau}: accuracy={float(r['accuracy']):.4f} "
              f"E[rounds]={float(r['expected_rounds']):.2f}")
    print(f"\ntotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
