"""Tests of the locked files: fingerprint validation of the 03b model, the Notebook 08 prompts and configuration,
the frozen detector rule, and the exact dataset URL. Needs scikit-learn and joblib, but no language model.

Run from the repository root:  python -m unittest discover -s tests -v
"""
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import compliance_rewriter as cr  # noqa: E402

MODEL = ROOT / "models" / "tfidf_word_char_lr_improved.joblib"
PROMPTS = ROOT / "results" / "08_rewrite_improvement" / "08_rewrite_prompts.json"
FROZEN = ROOT / "results" / "08_rewrite_improvement" / "08_frozen_rewrite_config.json"
PROPOSAL_URL = "https://raw.githubusercontent.com/hate-alert/HateXplain/refs/heads/master/Data/dataset.json"


class LockedFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_locked_configuration_is_accepted(self):
        prompts, frozen = cr.load_locked_configuration(PROMPTS, FROZEN)
        self.assertEqual(prompts.model_name, "qwen2.5:3b")
        self.assertEqual(frozen["classifier"]["nc_threshold"], 0.30)
        self.assertEqual(frozen["check_thresholds"],
                         {"hate": 0.5, "offensive": 0.5, "meaning_min": 0.5, "contradiction_max": 0.5})

    def test_tampered_prompt_is_rejected(self):
        data = json.loads(PROMPTS.read_text(encoding="utf-8"))
        data["improved"]["system"] += " "
        bad = self.tmp / "prompts.json"
        bad.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(AssertionError):
            cr.load_locked_configuration(bad, FROZEN)

    def test_tampered_configuration_is_rejected(self):
        data = json.loads(FROZEN.read_text(encoding="utf-8"))
        data["strict_prompt_sha256"] = "0" * 64
        bad = self.tmp / "frozen.json"
        bad.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(AssertionError):
            cr.load_locked_configuration(PROMPTS, bad)

    def test_detector_fingerprint_and_threshold(self):
        frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
        detector = cr.TfidfDetector(MODEL, frozen["classifier"]["model_sha256"])
        self.assertEqual(detector.threshold, 0.30)
        with self.assertRaises(AssertionError):
            cr.TfidfDetector(MODEL, "0" * 64)

    def test_detector_on_demonstration_sentences(self):
        """Sentences written for the demonstration (not dataset text); expected labels as in Notebook 09."""
        detector = cr.TfidfDetector(MODEL)
        self.assertEqual(detector.predict("The council meeting has been moved to Thursday at 6 pm in the town hall.")[0], cr.C)
        self.assertEqual(detector.predict("Our new manager is a complete idiot and his stupid ideas are ruining the team.")[0], cr.NC)

    def test_download_script_uses_official_repository_raw_url(self):
        """The download script uses the raw dataset.json URL of the official HateXplain GitHub repository identified in
        the Research Proposal."""
        spec = importlib.util.spec_from_file_location("dl", ROOT / "scripts" / "download_hatexplain.py")
        dl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dl)
        self.assertEqual(dl.FILES["dataset.json"][0], PROPOSAL_URL)


if __name__ == "__main__":
    unittest.main()
