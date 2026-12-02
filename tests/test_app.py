"""Controlled tests of the Streamlit interface (app.py) with stand-in components (no models, no network).

The real app.py is executed by Streamlit's AppTest; only ComplianceRewriter.from_files is replaced so that the
detector, language model and judges are the stand-ins from test_workflow.py. This checks what the interface DISPLAYS
for the three output paths. Skipped if Streamlit is not installed.

Run from the repository root:  python -m unittest discover -s tests -v
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compliance_rewriter as cr  # noqa: E402
from test_workflow import PROMPT, THRESHOLDS, FakeDetector, FakeJudges, ScriptedLLM  # noqa: E402

try:
    import streamlit as st
    from streamlit.testing.v1 import AppTest
except ImportError:  # pragma: no cover
    st = None


@unittest.skipIf(st is None, "Streamlit is not installed")
class AppDisplayTests(unittest.TestCase):
    def setUp(self):
        self.original = cr.ComplianceRewriter.from_files
        st.cache_resource.clear()

    def tearDown(self):
        cr.ComplianceRewriter.from_files = self.original
        st.cache_resource.clear()

    def run_app(self, post, rewrites):
        fake = cr.ComplianceRewriter(FakeDetector(), ScriptedLLM(rewrites), FakeJudges(),
                                     cr.Prompts(dict(PROMPT), dict(PROMPT), "test-model"), THRESHOLDS)
        cr.ComplianceRewriter.from_files = classmethod(lambda cls, *a, **k: fake)
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
        at.run()
        at.text_area[0].input(post)
        at.button[0].click()
        at.run()
        self.assertFalse(at.exception, at.exception)
        texts = [e.value for group in (at.markdown, at.subheader, at.success, at.warning, at.caption) for e in group]
        self.assertNotIn("human", json.dumps(texts).lower())  # no human-review step is presented
        return at

    def test_compliant_post_displayed_unchanged(self):
        post = "A friendly post about the weekend."
        at = self.run_app(post, [])
        self.assertEqual(at.subheader[0].value, "Category: Compliant")
        self.assertIn(cr.STATUS_NO_ISSUE, at.success[0].value)
        self.assertEqual(at.text_area(key="final_post").value, post)
        self.assertEqual(len(at.warning), 0)

    def test_flagged_post_displays_rewrite(self):
        at = self.run_app("This rude decision is awful.", ["This decision is disappointing."])
        self.assertEqual(at.subheader[0].value, "Category: Potentially Offensive")
        self.assertEqual(at.text_area(key="final_post").value, "This decision is disappointing.")
        self.assertIn(cr.STATUS_PASSED, at.success[0].value)
        self.assertEqual(len(at.warning), 0)
        self.assertEqual(len(at.table), 1)  # automatic check results

    def test_failed_checks_display_rewrite_with_warning(self):
        post = "This badword decision is awful."
        at = self.run_app(post, ["Still a badword here.", "Another hateful version."])
        self.assertEqual(at.subheader[0].value, "Category: Non-compliant")
        shown = at.text_area(key="final_post").value
        self.assertTrue(shown.strip())
        self.assertNotEqual(shown, post)
        self.assertEqual(len(at.warning), 1)
        self.assertIn("Automatic checks not fully passed", at.warning[0].value)
        self.assertTrue(any("2 (strict)" in m.value for m in at.markdown))  # retry shown


if __name__ == "__main__":
    unittest.main()
