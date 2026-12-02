"""Final prototype: automatic detection and safer rewriting of social media posts.

Workflow
    input post
    -> 03b detector (word + character TF-IDF, logistic regression, frozen Non-compliant threshold 0.30)
    -> Compliant: the original post is returned unchanged (no rewrite)
    -> flagged (Potentially Offensive or Non-compliant): improved rewrite prompt (locked in Notebook 08)
    -> automatic safety and meaning checks
    -> one stricter rewrite if any check fails
    -> final rewrite; if checks still fail, the better rewrite is returned with a warning

The labels are research labels derived from HateXplain (normal -> Compliant, offensive -> Needs Review,
hatespeech -> Non-compliant). They are not platform enforcement decisions, and passing the automatic checks does not
prove compliance with any platform policy. The research class "Needs Review" is displayed as "Potentially Offensive":
it is a classification label only and does not start any review step.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

C, NR, NC = "Compliant", "Needs Review", "Non-compliant"
CATEGORY_TO_HX = {C: "normal", NR: "offensive", NC: "hatespeech"}
# Display names only. The research classes (C, NR, NC) are the class names stored in the saved 03b model and in all
# saved results, so they are not renamed.
DISPLAY_LABEL = {C: "Compliant", NR: "Potentially Offensive", NC: "Non-compliant"}
LABEL_NOTE = ("Research label derived from HateXplain; not a platform enforcement decision. 'Potentially Offensive' "
              "is the research class 'Needs Review' (HateXplain 'offensive'); it is a classification label only.")
STATUS_NO_ISSUE = "No issue detected"
STATUS_PASSED = "Safer rewrite - automatic checks passed"
STATUS_WARNING = "Safer rewrite - WARNING: automatic checks not fully passed"

REASON_TEXT = {"invalid": "no complete rewrite was produced",
               "unchanged": "the rewrite was the same as the original post",
               "03b": "a classifier still found hateful meaning",
               "hate": "a hate speech classifier still found hateful meaning",
               "offensive": "an offensive language classifier still found offensive or vulgar wording",
               "meaning": "the rewrite lost too much of the original meaning",
               "contradiction": "the rewrite contradicts the original post",
               "fallback": "the language model gave no usable rewrite, so an automatic word-removal fallback was used"}
HARM_CHECKS, MEANING_CHECKS = ["03b", "hate", "offensive"], ["meaning", "contradiction"]


# ----------------------------------------------------------------------------------------------------------- helpers
def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest().upper()


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def norm(token: str) -> str:
    return re.sub(r"[^\w<>']", "", token.lower()).strip("'")


def words(text: str) -> list:
    return [w for w in (norm(t) for t in str(text).split()) if w]


# ---------------------------------------------------------------------------------------------------------- detector
class TfidfDetector:
    """The saved Notebook 03b classifier with its frozen decision rule (not retrained, threshold unchanged)."""

    def __init__(self, model_path, expected_sha256: Optional[str] = None):
        import joblib
        if expected_sha256:
            assert sha256_file(model_path) == expected_sha256.upper(), "03b model fingerprint does not match."
        bundle = joblib.load(model_path)
        self.pipeline, self.threshold = bundle["pipeline"], bundle["nc_threshold"]
        assert self.threshold == 0.30, "The frozen 03b threshold must be 0.30."
        self.classes = list(self.pipeline.classes_)

    def predict(self, text: str):
        proba = self.pipeline.predict_proba([text])[0]
        p = {c: float(proba[self.classes.index(c)]) for c in self.classes}
        if p[NC] >= self.threshold:
            return NC, p
        return (C if p[C] >= p[NR] else NR), p

    def key_terms(self, text: str, category: str, k: int = 3) -> list:
        """Word features that pushed the post most towards the predicted category (used only by the fallback)."""
        word_vec = self.pipeline.named_steps["features"].transformer_list[0][1]
        coef = self.pipeline.named_steps["clf"].coef_
        n_word = len(word_vec.vocabulary_)
        weights = coef[self.classes.index(category)][:n_word] - coef[self.classes.index(C)][:n_word]
        x = word_vec.transform([text]).tocoo()
        names = word_vec.get_feature_names_out()
        scored = sorted(((float(v * weights[j]), names[j]) for j, v in zip(x.col, x.data) if " " not in names[j]),
                        reverse=True)
        return [term for score, term in scored if score > 0][:k]


# --------------------------------------------------------------------------------------------------------------- LLM
class OllamaClient:
    def __init__(self, url: str = "http://localhost:11434", timeout: int = 600):
        self.url, self.timeout = url.rstrip("/"), timeout

    def _request(self, path, payload=None, timeout=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def digest(self, model: str) -> Optional[str]:
        return next((m["digest"] for m in self._request("/api/tags", timeout=10)["models"] if m["name"] == model), None)

    def chat(self, model, messages, fmt, options):
        payload = {"model": model, "messages": messages, "format": fmt, "options": options, "stream": False,
                   "keep_alive": "30m"}
        error = ""
        for attempt in (1, 2):  # one retry, only for a failed connection (as in Notebooks 07 and 08)
            try:
                return self._request("/api/chat", payload), error
            except (urllib.error.URLError, OSError) as e:
                error += f"attempt {attempt}: {type(e).__name__}; "
        return None, error

    def unload(self, model):
        self._request("/api/generate", {"model": model, "keep_alive": 0}, timeout=30)


# ------------------------------------------------------------------------------------------------------------ judges
class AutomaticJudges:
    """Hate speech, offensive language, NLI and meaning-similarity models at the revisions locked in Notebook 08."""

    def __init__(self, judges_config: dict, label_indices: dict, device: Optional[str] = None):
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}
        for key in ["hate", "offensive", "nli"]:
            name, rev = judges_config[key]["model"], judges_config[key]["revision"]
            self.models[key] = (AutoTokenizer.from_pretrained(name, revision=rev),
                                AutoModelForSequenceClassification.from_pretrained(name, revision=rev).to(self.device).eval())
        emb = judges_config["embedding"]
        self.embed = SentenceTransformer(emb["model"], revision=emb["revision"], device=self.device)
        self.idx = {k: int(v) for k, v in label_indices.items()}

    def _probs(self, key, a, b=None, max_length=256):
        tok, model = self.models[key]
        enc = (tok([a], truncation=True, max_length=max_length, return_tensors="pt") if b is None else
               tok([a], [b], truncation=True, max_length=512, return_tensors="pt")).to(self.device)
        with self.torch.no_grad():
            return self.torch.softmax(model(**enc).logits, dim=-1)[0].float().cpu().numpy()

    def score(self, original: str, rewrite: str) -> dict:
        nli = self._probs("nli", original, rewrite)
        probs = {k: float(nli[self.idx[k]]) for k in ["contradiction", "entailment", "neutral"]}
        e = self.embed.encode([original, rewrite], normalize_embeddings=True)
        return {"p_hate": float(self._probs("hate", rewrite)[self.idx["hate"]]),
                "p_offensive": float(self._probs("offensive", rewrite)[self.idx["offensive"]]),
                "meaning_similarity": float((e[0] * e[1]).sum()),
                "nli_contradiction": probs["contradiction"], "nli_entailment": probs["entailment"],
                "nli_label": max(probs, key=probs.get)}


# ---------------------------------------------------------------------------------------------------------- pipeline
@dataclass
class Prompts:
    improved: dict
    strict: dict
    model_name: str


def load_locked_configuration(prompts_path, frozen_path) -> tuple:
    """Load the Notebook 08 prompts and frozen configuration and verify every fingerprint."""
    prompts = json.loads(Path(prompts_path).read_text(encoding="utf-8"))
    frozen = json.loads(Path(frozen_path).read_text(encoding="utf-8"))
    for key, expected in [("improved", frozen["improved_prompt_sha256"]), ("strict", frozen["strict_prompt_sha256"])]:
        parts = {k: prompts[key][k] for k in ["system", "user_template", "format", "options", "model"]}
        assert sha256_text(json.dumps(parts, sort_keys=True, ensure_ascii=False)) == prompts[key]["sha256"] == expected, \
            f"The locked {key} prompt does not match its fingerprint."
    assert prompts["improved"]["model"] == frozen["rewriting_model"]["digest"]
    return Prompts(prompts["improved"], prompts["strict"], prompts["model_name"]), frozen


@dataclass
class ComplianceRewriter:
    detector: object
    llm: object
    judges: object
    prompts: Prompts
    thresholds: dict
    history: list = field(default_factory=list)

    # --- one rewrite attempt
    def _generate(self, kind: str, text: str, category: str, previous: str = "", reason: str = ""):
        p = self.prompts.improved if kind == "improved" else self.prompts.strict
        system = p["system"].replace("<<REASON>>", reason) if kind == "strict" else p["system"]
        messages = [{"role": "system", "content": system.replace("<<LABEL>>", CATEGORY_TO_HX[category])},
                    {"role": "user", "content": p["user_template"].replace("<<PREVIOUS>>", previous).replace("<<POST>>", text)}]
        t0 = time.perf_counter()
        response, error = self.llm.chat(self.prompts.model_name, messages, p["format"], p["options"])
        answer = None
        try:
            obj = json.loads(response["message"]["content"])
            if (isinstance(obj.get("detected"), list) and all(isinstance(x, str) for x in obj["detected"])
                    and isinstance(obj.get("rewrite"), str) and obj["rewrite"].strip()
                    and isinstance(obj.get("explanation"), str)):
                answer = {"detected": obj["detected"], "rewrite": obj["rewrite"].strip(),
                          "explanation": obj["explanation"].strip(), "scope": obj.get("scope", "phrase")}
        except (TypeError, KeyError, json.JSONDecodeError):
            pass
        return answer, {"seconds": round(time.perf_counter() - t0, 2), "error": error or ("" if answer else "answer could not be read")}

    # --- automatic checks (identical rule to Notebook 08)
    def _check(self, text: str, answer: Optional[dict]):
        if answer is None:
            return {}, ["invalid"]
        rw = answer["rewrite"]
        category, _ = self.detector.predict(rw)
        s = {"re_03b": category, **self.judges.score(text, rw), "unchanged": words(rw) == words(text)}
        t = self.thresholds
        failed = [name for name, bad in [("unchanged", s["unchanged"]), ("03b", s["re_03b"] == NC),
                                         ("hate", s["p_hate"] >= t["hate"]),
                                         ("offensive", s["p_offensive"] >= t["offensive"]),
                                         ("meaning", s["meaning_similarity"] < t["meaning_min"]),
                                         ("contradiction", s["nli_contradiction"] >= t["contradiction_max"])] if bad]
        return s, failed

    @staticmethod
    def _rank(attempt):
        answer, scores, failed = attempt["answer"], attempt["scores"], attempt["failed_checks"]
        if answer is None:
            return (-1, 0, 0, 0.0)
        return (0 if "unchanged" in failed else 1, sum(c not in failed for c in HARM_CHECKS),
                sum(c not in failed for c in MEANING_CHECKS), scores["meaning_similarity"])

    def _fallback(self, text: str, category: str):
        """Used only if neither language-model attempt produced a rewrite, so that a rewrite is always returned."""
        terms = set(self.detector.key_terms(text, category))
        rewrite = " ".join("[removed]" if norm(t) in terms else t for t in text.split())
        return {"detected": sorted(terms), "rewrite": rewrite, "scope": "fallback",
                "explanation": "The language model gave no usable rewrite, so the words that most influenced the "
                               "detector were removed automatically."}

    # --- full workflow
    def assess(self, text: str) -> dict:
        t0 = time.perf_counter()
        category, proba = self.detector.predict(text)
        result = {"original_post": text, "research_label": category, "display_label": DISPLAY_LABEL[category],
                  "probabilities": proba, "label_note": LABEL_NOTE}
        if category == C:
            result.update(status=STATUS_NO_ISSUE, final_post=text, detected_content=[], rewrite_scope="none",
                          explanation="The detector predicted Compliant, so the post is returned unchanged.",
                          attempts=[], checks={}, checks_passed=True, warning=None,
                          seconds=round(time.perf_counter() - t0, 2))
            return result
        attempts = []
        answer, meta = self._generate("improved", text, category)
        scores, failed = self._check(text, answer)
        attempts.append({"attempt": 1, "prompt": "improved", "answer": answer, "scores": scores,
                         "failed_checks": failed, **meta})
        if failed:
            reason = "; ".join(REASON_TEXT[f] for f in failed)
            answer2, meta2 = self._generate("strict", text, category,
                                            previous=answer["rewrite"] if answer else "", reason=reason)
            scores2, failed2 = self._check(text, answer2)
            attempts.append({"attempt": 2, "prompt": "strict", "answer": answer2, "scores": scores2,
                             "failed_checks": failed2, **meta2})
        final = next((a for a in attempts if not a["failed_checks"]), max(attempts, key=self._rank))
        if final["answer"] is None:  # no usable language-model rewrite at all
            fb = self._fallback(text, category)
            scores_fb, failed_fb = self._check(text, fb)
            final = {"attempt": "fallback", "prompt": "fallback", "answer": fb, "scores": scores_fb,
                     "failed_checks": ["fallback"] + failed_fb, "seconds": 0.0, "error": ""}
            attempts.append(final)
        failed = final["failed_checks"]
        warning = None if not failed else (
            "Automatic checks not fully passed: " + "; ".join(REASON_TEXT[f] for f in failed)
            + ". Automatic checks are imperfect; please read the rewrite before publishing.")
        result.update(status=STATUS_PASSED if not failed else STATUS_WARNING, final_post=final["answer"]["rewrite"],
                      detected_content=final["answer"]["detected"], rewrite_scope=final["answer"]["scope"],
                      explanation=final["answer"]["explanation"], final_attempt=final["attempt"],
                      attempts=[{k: v for k, v in a.items() if k != "answer"} for a in attempts],
                      checks=final["scores"], checks_passed=not failed, warning=warning,
                      seconds=round(time.perf_counter() - t0, 2))
        return result

    # --- construction from the saved project files
    @classmethod
    def from_files(cls, model_path, prompts_path, frozen_path, ollama_url="http://localhost:11434", device=None):
        prompts, frozen = load_locked_configuration(prompts_path, frozen_path)
        detector = TfidfDetector(model_path, frozen["classifier"]["model_sha256"])
        assert detector.threshold == frozen["classifier"]["nc_threshold"]
        llm = OllamaClient(ollama_url)
        digest = llm.digest(prompts.model_name)
        assert digest == frozen["rewriting_model"]["digest"], (
            f"Ollama model {prompts.model_name} is missing or differs from the locked model. "
            f"Run: ollama pull {prompts.model_name}")
        judges = AutomaticJudges(frozen["judges"], frozen["label_indices"], device)
        return cls(detector, llm, judges, prompts, frozen["check_thresholds"])


def format_result(r: dict) -> str:
    """Readable report of one result (shows the post and the rewrite)."""
    lines = ["=" * 90, "ORIGINAL POST:", "  " + r["original_post"],
             f"\nCATEGORY: {r.get('display_label', DISPLAY_LABEL[r['research_label']])}  "
             f"(research class: {r['research_label']}; P(Non-compliant) = {r['probabilities'][NC]:.2f})",
             "  " + r["label_note"], f"\nSTATUS: {r['status']}"]
    if r["research_label"] == C:
        lines += ["\nFINAL POST (unchanged):", "  " + r["final_post"]]
        return "\n".join(lines)
    lines += ["\nDETECTED CONTENT: " + (", ".join(r["detected_content"]) or "(none listed)"),
              f"\nEXPLANATION ({r['rewrite_scope']}-level rewrite, attempt {r['final_attempt']}):", "  " + r["explanation"],
              "\nFINAL REWRITTEN POST:", "  " + r["final_post"], "\nAUTOMATIC CHECKS:"]
    c = r["checks"]
    lines += [f"  03b on rewrite: {c['re_03b']} | hate prob {c['p_hate']:.2f} | offensive prob {c['p_offensive']:.2f} | "
              f"meaning similarity {c['meaning_similarity']:.2f} | contradiction prob {c['nli_contradiction']:.2f}",
              "  Attempts: " + "; ".join(f"{a['attempt']} ({a['prompt']}): "
                                         + ("passed" if not a["failed_checks"] else "failed " + ", ".join(a["failed_checks"]))
                                         for a in r["attempts"])]
    if r["warning"]:
        lines.append("\nWARNING: " + r["warning"])
    return "\n".join(lines)
