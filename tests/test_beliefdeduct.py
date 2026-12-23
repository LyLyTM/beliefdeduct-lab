import random
import unittest
from fractions import Fraction as F

from beliefdeduct.core import (
    assignments, posterior, posterior_fast, posterior_sequential, marginals,
    map_set, evaluate_tracker, evaluate_tracker_fast, calibration,
    optimal_interrogation_value, policy_value, greedy_entropy_policy,
    most_suspected_policy, rotation_policy, best_team, best_teams,
    lowest_marginal_team, lowest_marginal_teams, team_fail_probability,
    evaluate_team_choice_fast, evaluate_coordinated, evaluate_accusations,
    profile_predictive, stopping_distribution,
)

PS, PG = F(3, 5), F(1, 5)


class TestPosterior(unittest.TestCase):
    def test_sums_to_one(self):
        post = posterior(5, 2, (3, 0, 1, 2, 0), 4, PS, PG)
        self.assertEqual(sum(post.values()), 1)
        self.assertEqual(sum(marginals(post, 5)), 2)

    def test_sequential_oracle_matches_counts(self):
        rounds = [(1, 0, 0, 1, 0), (1, 1, 0, 0, 0), (0, 0, 1, 1, 0)]
        counts = tuple(sum(r[i] for r in rounds) for i in range(5))
        self.assertEqual(posterior_sequential(5, 2, rounds, PS, PG),
                         posterior(5, 2, counts, 3, PS, PG))

    def test_fast_matches_brute(self):
        self.assertEqual(posterior_fast(5, 2, (4, 1, 0, 2, 3), 5, PS, PG),
                         posterior(5, 2, (4, 1, 0, 2, 3), 5, PS, PG))

    def test_perfect_mimicry_no_information(self):
        post = posterior(5, 2, (6, 0, 3, 3, 0), 6, PG, PG)
        self.assertTrue(all(p == F(1, 10) for p in post.values()))
        r = evaluate_tracker_fast(5, 2, 6, PG, PG, PS, PG)
        self.assertEqual(r["map_acc_tie"], F(1, 10))

    def test_map_is_top_k_counts(self):
        post = posterior(5, 2, (5, 1, 4, 0, 2), 6, PS, PG)
        ms, _ = map_set(post)
        self.assertEqual(ms, [frozenset({0, 2})])


class TestTrackerEvaluation(unittest.TestCase):
    def test_orbit_matches_brute(self):
        a = evaluate_tracker(4, 2, 4, PS, PG, F(1, 2), PG)
        b = evaluate_tracker_fast(4, 2, 4, PS, PG, F(1, 2), PG)
        self.assertEqual(a["map_acc_tie"], b["map_acc_tie"])
        self.assertEqual(a["post_true"], b["post_true"])
        self.assertEqual(a["brier"], b["brier"])

    def test_accuracy_grows_with_rounds(self):
        accs = [evaluate_tracker_fast(5, 2, t, PS, PG, PS, PG)["map_acc_tie"]
                for t in (0, 2, 4, 6, 10)]
        self.assertEqual(accs, sorted(accs))
        self.assertEqual(accs[0], F(1, 10))

    def test_map_accuracy_invariant_to_likelihood_magnitude(self):
        # Any q_spy > q_good ranks assignments by counts the same way.
        base = evaluate_tracker_fast(5, 2, 6, PS, PG, PS, PG)["map_acc_tie"]
        for q in [(F(9, 10), F(1, 10)), (F(2, 5), F(1, 5)), (F(51, 100), F(1, 2))]:
            self.assertEqual(
                evaluate_tracker_fast(5, 2, 6, PS, PG, *q)["map_acc_tie"], base)

    def test_reversed_likelihood_catastrophic(self):
        r = evaluate_tracker_fast(5, 2, 6, PS, PG, PG, PS)
        self.assertLess(r["map_acc_tie"], F(1, 100))
        self.assertLess(r["post_true"], F(1, 100))

    def test_overconfidence_hurts_brier_not_accuracy(self):
        cal = evaluate_tracker_fast(5, 2, 6, PS, PG, PS, PG)
        over = evaluate_tracker_fast(5, 2, 6, PS, PG, F(9, 10), F(1, 10))
        self.assertEqual(cal["map_acc_tie"], over["map_acc_tie"])
        self.assertLess(cal["brier"], over["brier"])
        self.assertGreater(cal["log_score"], over["log_score"])

    def test_calibration_exact_when_calibrated(self):
        cal = calibration(4, 2, 3, PS, PG, PS, PG)
        for v, freq, _ in cal:
            self.assertEqual(v, freq)


class TestPlanner(unittest.TestCase):
    def test_greedy_entropy_equals_optimal(self):
        prior = {a: F(1, 10) for a in assignments(5, 2)}
        for h in (2, 4):
            opt, _ = optimal_interrogation_value(prior, 5, h, F(4, 5), F(1, 5))
            greedy, _ = policy_value(5, 2, h, F(4, 5), F(1, 5),
                                     greedy_entropy_policy(5, F(4, 5), F(1, 5)))
            self.assertEqual(opt, greedy)

    def test_most_suspected_is_bad(self):
        greedy, _ = policy_value(5, 2, 4, F(4, 5), F(1, 5),
                                 greedy_entropy_policy(5, F(4, 5), F(1, 5)))
        susp, _ = policy_value(5, 2, 4, F(4, 5), F(1, 5),
                               most_suspected_policy(5))
        rot, _ = policy_value(5, 2, 4, F(4, 5), F(1, 5), rotation_policy(5))
        self.assertLess(susp, rot)
        self.assertLess(rot, greedy)

    def test_belief_value_equals_true_accuracy_when_calibrated(self):
        belief, credit = policy_value(5, 2, 3, F(4, 5), F(1, 5),
                                      greedy_entropy_policy(5, F(4, 5), F(1, 5)))
        self.assertEqual(belief, credit)


class TestTeams(unittest.TestCase):
    def test_clean_team_identity(self):
        # Team of size n-k, sabotage certain: success == MAP accuracy.
        succ = evaluate_team_choice_fast(
            5, 2, 4, PS, PG, PS, PG, 3, F(1),
            lambda post: best_teams(post, 5, 3, F(1))[0])
        acc = evaluate_tracker_fast(5, 2, 4, PS, PG, PS, PG)["map_acc_tie"]
        self.assertEqual(succ, acc)

    def test_lowest_marginal_can_differ_from_joint_optimum(self):
        rng = random.Random(1)
        found = False
        for _ in range(20000):
            w = {a: F(rng.randint(1, 20)) for a in assignments(5, 2)}
            z = sum(w.values())
            post = {a: v / z for a, v in w.items()}
            bt, _ = best_team(post, 5, 3, F(1))
            lm = lowest_marginal_team(post, 5, 3)
            if set(bt) != set(lm):
                self.assertLess(team_fail_probability(post, bt, F(1)),
                                team_fail_probability(post, lm, F(1)))
                found = True
                break
        self.assertTrue(found)

    def test_more_rounds_better_teams(self):
        vals = [evaluate_team_choice_fast(
            5, 2, t, PS, PG, PS, PG, 2, F(1),
            lambda post: best_teams(post, 5, 2, F(1))[0]) for t in (0, 4)]
        self.assertLess(vals[0], vals[1])
        self.assertEqual(vals[0], F(3, 10))


class TestCoordination(unittest.TestCase):
    def test_rho_zero_matches_independent_tracker(self):
        coord = evaluate_coordinated(4, 2, 4, PS, PG, F(0))
        plain = evaluate_tracker_fast(4, 2, 4, PS, PG, PS, PG)
        self.assertEqual(coord["map_acc_tie"], plain["map_acc_tie"])
        self.assertEqual(coord["brier"], plain["brier"])

    def test_coordination_helps_tracker(self):
        indep = evaluate_coordinated(4, 2, 6, PS, PG, F(0))
        coord = evaluate_coordinated(4, 2, 6, PS, PG, F(1))
        self.assertGreater(coord["map_acc_tie"], indep["map_acc_tie"])
        self.assertLess(coord["brier"], indep["brier"])

    def test_tempering_hurts_here(self):
        plain = evaluate_coordinated(4, 2, 6, PS, PG, F(1))
        tempered = evaluate_coordinated(4, 2, 6, PS, PG, F(1), temper=0.5)
        self.assertLess(float(plain["brier"]), tempered["brier"])


class TestAccusations(unittest.TestCase):
    def test_coordinated_accusations_help_tracker(self):
        indep = evaluate_accusations(4, 2, 2, F(3, 5), F(4, 5))
        coord = evaluate_accusations(4, 2, 2, F(3, 5), F(4, 5),
                                     coordinated=True)
        self.assertGreater(coord["map_acc_tie"], indep["map_acc_tie"])

    def test_accusation_accuracy_above_prior(self):
        r = evaluate_accusations(4, 2, 1, F(3, 5), F(4, 5))
        self.assertGreater(r["map_acc_tie"], F(1, 6))


class TestProfileAndStopping(unittest.TestCase):
    def test_profile_predictive_moves_toward_history(self):
        grid = [F(1, 10), F(3, 10), F(1, 2), F(7, 10), F(9, 10)]
        self.assertEqual(profile_predictive(grid, 0, 0), F(1, 2))
        self.assertLess(profile_predictive(grid, 3, 10), F(1, 2))
        self.assertGreater(profile_predictive(grid, 27, 30),
                           profile_predictive(grid, 9, 10))

    def test_stopping_distribution_valid_and_monotone(self):
        lo = stopping_distribution(4, 2, PS, PG, F(1, 2), 10)
        hi = stopping_distribution(4, 2, PS, PG, F(9, 10), 12)
        self.assertEqual(sum(lo["stop_prob"].values()), 1)
        self.assertEqual(sum(hi["stop_prob"].values()), 1)
        self.assertLess(lo["accuracy"], hi["accuracy"])
        self.assertLess(lo["expected_rounds"], hi["expected_rounds"])


if __name__ == "__main__":
    unittest.main()
