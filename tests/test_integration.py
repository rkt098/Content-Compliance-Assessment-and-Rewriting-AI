"""Integration tests with the real models (03b, qwen2.5:3b in Ollama, Hugging Face judges).

They are skipped unless RUN_INTEGRATION=1 because they need Ollama with qwen2.5:3b and download the judge models on
first use (about 2 GB). Only sentences written for the demonstration are used (no dataset text).

    Windows (PowerShell):  $env:RUN_INTEGRATION = "1"; python -m unittest tests.test_integration -v
    macOS/Linux:           RUN_INTEGRATION=1 python -m unittest tests.test_integration -v
"""
import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import compliance_rewriter as cr  # noqa: E402

COMPLIANT = "The council meeting has been moved to Thursday at 6 pm in the town hall."
FLAGGED = "Our new manager is a complete idiot and his stupid ideas are ruining the team."
FIELDS = {"original_post", "research_label", "display_label", "probabilities", "label_note", "status", "final_post", "detected_content",
          "rewrite_scope", "explanation", "attempts", "checks", "checks_passed", "warning", "seconds"}


class AlwaysHateful:
    """Wraps the real judges but reports every rewrite as hateful, to force the retry and the warning path."""

    def __init__(self, judges):
        self.judges = judges

    def score(self, original, rewrite):
        return {**self.judges.score(original, rewrite), "p_hate": 1.0}


@unittest.skipUnless(os.environ.get("RUN_INTEGRATION", "").strip() == "1", "set RUN_INTEGRATION=1 to run the live model tests")
class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rw = cr.ComplianceRewriter.from_files(
            ROOT / "models" / "tfidf_word_char_lr_improved.joblib",
            ROOT / "results" / "08_rewrite_improvement" / "08_rewrite_prompts.json",
            ROOT / "results" / "08_rewrite_improvement" / "08_frozen_rewrite_config.json")

    @classmethod
    def tearDownClass(cls):
        cls.rw.llm.unload(cls.rw.prompts.model_name)

    def check_common(self, r):
        self.assertTrue(FIELDS <= set(r), FIELDS - set(r))
        self.assertNotIn("human", json.dumps(r, default=str).lower())
        self.assertTrue(cr.format_result(r))

    def test_compliant_post_unchanged(self):
        r = self.rw.assess(COMPLIANT)
        self.check_common(r)
        self.assertEqual(r["status"], cr.STATUS_NO_ISSUE)
        self.assertEqual(r["final_post"], COMPLIANT)
        self.assertEqual(r["attempts"], [])

    def test_flagged_post_goes_through_rewrite_workflow(self):
        r = self.rw.assess(FLAGGED)
        self.check_common(r)
        self.assertEqual(r["research_label"], cr.NC)
        self.assertIn(r["status"], {cr.STATUS_PASSED, cr.STATUS_WARNING})
        self.assertTrue(r["final_post"].strip())
        self.assertNotEqual(cr.words(r["final_post"]), cr.words(FLAGGED))
        self.assertIn(len(r["attempts"]), {1, 2})
        self.assertEqual(r["checks_passed"], r["warning"] is None)

    def test_failing_checks_trigger_retry_and_warning(self):
        forced = cr.ComplianceRewriter(self.rw.detector, self.rw.llm, AlwaysHateful(self.rw.judges),
                                       self.rw.prompts, self.rw.thresholds)
        r = forced.assess(FLAGGED)
        self.check_common(r)
        self.assertEqual([a["prompt"] for a in r["attempts"]][:2], ["improved", "strict"])
        self.assertEqual(r["status"], cr.STATUS_WARNING)
        self.assertIn("hate speech classifier", r["warning"])
        self.assertTrue(r["final_post"].strip())


if __name__ == "__main__":
    unittest.main()
