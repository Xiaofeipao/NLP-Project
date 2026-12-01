"""Boundary cases for the online G/C/V flow with scripted model replies."""
from unittest import TestCase

from experiments.part1_baseline.online import online
from experiments.part1_baseline.policy import line, run

PROMPTS = dict(C="{current} {action}", V="{current}", G="{current}")
GRID = dict(rows=6, cols=6, start=[0, 0], goal=[0, 2], obstacles=[])
S, M, D, T = "(0,0)", "(0,1)", "(1,0)", "(0,2)"


def solve(candidate=None, *, steps=None, labels=None, ranked=None, **options):
    answers = dict(C=steps or {}, V=labels or {}, G=ranked or {})
    calls = []
    def predict(task, texts):
        calls.extend((task, text) for text in texts)
        return [answers[task][text] for text in texts]
    case = dict(id="case", grid=GRID)
    if candidate is not None:
        case["candidate"] = candidate
    return run([online(case, PROMPTS, **options)], predict)[0], calls


class OnlineTests(TestCase):
    def test_verify_only_checks_full_candidate_even_after_early_arrival(self):
        out, calls = solve("right right ???", steps={S+" right": M, M+" right": T, T+" ???": "no_coordinate"},
                           labels={M: "goal_not_reached", T: "valid", "no_coordinate": "invalid_action_token"},
                           verify_only=True)
        self.assertEqual(line(out["verification"]), "invalid | step=3 | reason=invalid_action_token")
        self.assertTrue(all(t != "G" for t, _ in calls))

    def test_empty_and_legal_loop_in_supplied_prefix(self):
        empty, calls = solve("", verify_only=True)
        self.assertEqual(line(empty["verification"]), "invalid | step=1 | reason=goal_not_reached")
        self.assertEqual(calls, [])
        out, _ = solve("right left right right", steps={S+" right":M, M+" left":S, M+" right":T},
                       labels={S:"goal_not_reached",M:"goal_not_reached",T:"valid"}, verify_only=True)
        self.assertEqual(line(out["verification"]), "valid")

    def test_first_error_preserved_and_suffix_can_return_through_old_prefix(self):
        out, _ = solve("right up trash", steps={S+" right":M, M+" up":D, M+" left":S, S+" down":T},
                       labels={S:"goal_not_reached",M:"goal_not_reached",D:"obstacle_collision",T:"valid"},
                       ranked={M:["up","left"], S:["down"]})
        self.assertEqual(line(out["verification"]), "invalid | step=2 | reason=obstacle_collision")
        self.assertEqual(out["repaired_path"], "right left down")
        self.assertEqual([e["action"] for e in out["repair_trace"]], ["left","down"])

    def test_failed_suffix_is_removed_and_repeated_predicted_cell_is_pruned(self):
        out, _ = solve(steps={S+" down":D,D+" up":S,S+" right":M,M+" right":T},
                       labels={D:"goal_not_reached",S:"goal_not_reached",M:"goal_not_reached",T:"valid"},
                       ranked={S:["down","right"],D:["up"],M:["right"]})
        self.assertEqual(out["repaired_path"], "right right")
        self.assertEqual(len(out["repair_trace"]), 4)

    def test_goal_agreement_demotes_only_false_positive_and_preserves_raw_label(self):
        d = {S+" right":M, M+" right":T}
        out, _ = solve("right right", steps=d, labels={M:"valid",T:"goal_not_reached"}, agree=True, verify_only=True)
        self.assertEqual(line(out["verification"]), "invalid | step=3 | reason=goal_not_reached")
        self.assertEqual(out["verification_trace"][0]["raw_verdict"], "valid")
        self.assertEqual(out["verification_trace"][1]["verdict"], "goal_not_reached")

    def test_bad_model_answers_and_budget(self):
        out, calls = solve("?", steps={S+" ?":"bad"}, verify_only=True)
        self.assertEqual(out["repair_status"], "malformed_C")
        self.assertEqual(len(calls), 1)
        out, _ = solve("?", steps={S+" ?":"no_coordinate"}, labels={"no_coordinate":"valid"}, agree=True)
        self.assertEqual(out["repair_status"], "incompatible_V")
        out, _ = solve(limit=1, steps={S+" right":M}, labels={M:"goal_not_reached"}, ranked={S:["right"]})
        self.assertEqual(out["repair_status"], "attempt_limit")
        self.assertEqual(len(out["repair_trace"]), 1)
