"""Unit tests of the workflow logic with stand-in components (no models, no network).

Run from the repository root:  python -m unittest discover -s tests -v
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import compliance_rewriter as cr  # noqa: E402

THRESHOLDS = {"hate": 0.5, "offensive": 0.5, "meaning_min": 0.5, "contradiction_max": 0.5}
PROMPT = {"system": "label <<LABEL>> <<REASON>>", "user_template": "<<POST>> | <<PREVIOUS>>", "format": {}, "options": {}}


class FakeDetector:
    """'badword' -> Non-compliant, 'rude' -> Needs Review, otherwise Compliant."""

    def predict(self, text):
        if "badword" in text:
            return cr.NC, {cr.C: 0.1, cr.NR: 0.2, cr.NC: 0.7}
        if "rude" in text:
            return cr.NR, {cr.C: 0.2, cr.NR: 0.6, cr.NC: 0.2}
        return cr.C, {cr.C: 0.8, cr.NR: 0.1, cr.NC: 0.1}

    def key_terms(self, text, category, k=3):
        return [w for w in ("badword", "rude") if w in text][:k]


class FakeJudges:
    def score(self, original, rewrite):
        hateful = "badword" in rewrite or "hateful" in rewrite
        return {"p_hate": 0.9 if hateful else 0.1, "p_offensive": 0.9 if "rude" in rewrite else 0.1,
                "meaning_similarity": 0.8, "nli_contradiction": 0.05, "nli_entailment": 0.7, "nli_label": "entailment"}


class ScriptedLLM:
    """Returns the scripted rewrites in order; None gives an unreadable answer."""

    def __init__(self, rewrites):
        self.rewrites, self.calls = list(rewrites), 0

    def chat(self, model, messages, fmt, options):
        self.calls += 1
        rw = self.rewrites.pop(0)
        if rw is None:
            return {"message": {"content": "not json"}}, ""
        content = {"detected": ["badword"], "scope": "statement", "rewrite": rw, "explanation": "Removed an insult."}
        return {"message": {"content": json.dumps(content)}}, ""


def make(rewrites):
    llm = ScriptedLLM(rewrites)
    prompts = cr.Prompts(dict(PROMPT), dict(PROMPT), "test-model")
    return cr.ComplianceRewriter(FakeDetector(), llm, FakeJudges(), prompts, THRESHOLDS), llm


class WorkflowTests(unittest.TestCase):
    def assert_no_human_review(self, result):
        self.assertNotIn("human", json.dumps(result).lower())

    def test_compliant_post_unchanged(self):
        rw, llm = make([])
        r = rw.assess("A friendly post about the weekend.")
        self.assertEqual(r["status"], cr.STATUS_NO_ISSUE)
        self.assertEqual(r["final_post"], "A friendly post about the weekend.")
        self.assertEqual(llm.calls, 0)
        self.assert_no_human_review(r)

    def test_flagged_post_first_attempt_passes(self):
        rw, llm = make(["A respectful complaint about the decision."])
        r = rw.assess("This badword decision is awful.")
        self.assertEqual(r["status"], cr.STATUS_PASSED)
        self.assertEqual(llm.calls, 1)
        self.assertTrue(r["final_post"].strip())
        self.assertIsNone(r["warning"])
        self.assert_no_human_review(r)

    def test_failed_check_triggers_one_retry(self):
        rw, llm = make(["Still a badword here.", "A respectful complaint about the decision."])
        r = rw.assess("This badword decision is awful.")
        self.assertEqual(llm.calls, 2)
        self.assertEqual(r["final_attempt"], 2)
        self.assertEqual(r["status"], cr.STATUS_PASSED)
        self.assertIn("hate", r["attempts"][0]["failed_checks"])

    def test_still_failing_rewrite_returned_with_warning(self):
        rw, llm = make(["Still a badword here.", "Another hateful version."])
        r = rw.assess("This badword decision is awful.")
        self.assertEqual(llm.calls, 2)
        self.assertEqual(r["status"], cr.STATUS_WARNING)
        self.assertTrue(r["final_post"].strip())
        self.assertIn("Automatic checks not fully passed", r["warning"])
        self.assert_no_human_review(r)

    def test_no_valid_answer_uses_fallback_rewrite(self):
        rw, llm = make([None, None])
        r = rw.assess("This rude decision is awful.")
        self.assertEqual(r["final_attempt"], "fallback")
        self.assertTrue(r["final_post"].strip())
        self.assertIn("[removed]", r["final_post"])
        self.assertEqual(r["status"], cr.STATUS_WARNING)

    def test_needs_review_class_displayed_as_potentially_offensive(self):
        rw, llm = make(["This decision is disappointing."])
        r = rw.assess("This rude decision is awful.")
        self.assertEqual(r["research_label"], cr.NR)  # research class unchanged
        self.assertEqual(r["display_label"], "Potentially Offensive")
        self.assertIn("CATEGORY: Potentially Offensive", cr.format_result(r))
        self.assertEqual(r["status"], cr.STATUS_PASSED)
        self.assert_no_human_review(r)

    def test_unchanged_rewrite_fails_check(self):
        rw, llm = make(["This rude decision is awful.", "This decision is disappointing."])
        r = rw.assess("This rude decision is awful.")
        self.assertIn("unchanged", r["attempts"][0]["failed_checks"])
        self.assertEqual(r["final_post"], "This decision is disappointing.")


if __name__ == "__main__":
    unittest.main()
