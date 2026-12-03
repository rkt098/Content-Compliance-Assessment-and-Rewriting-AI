# Generative AI-Based Social Media Content Compliance Assessment and Policy-Compliant Content Rewriting using Large Language Models

MSc Data Science dissertation project (Liverpool John Moores University). The project detects potentially problematic
social media posts, explains the problem and automatically suggests a safer rewrite. It uses the HateXplain dataset.

> **Content warning.** The dataset and some example inputs contain hateful and offensive language.

> **Research prototype – no guarantee of policy-safe output.** The categories are *research labels* derived from
> HateXplain. They are not platform enforcement decisions. The automatic checks are imperfect estimates: passing them
> does **not** show compliance with the policies of Facebook, Instagram, YouTube, LinkedIn, X or any other platform,
> and some rewrites that pass all checks still keep a harmful message.

## Contents

- [Research Problem and Objective](#research-problem-and-objective) · [Dataset and Official Split](#dataset-and-official-split) · [Methodology](#methodology)
- [Results](#results) · [Final Prototype](#final-prototype) · [Installation](#installation) · [Running the Prototype](#running-the-prototype)
- [Tests](#tests) · [Reproducing the Research](#reproducing-the-research) · [Repository Structure](#repository-structure)
- [Figures](#figures) · [Limitations](#limitations) · [Academic Integrity and AI-Use Disclosure](#academic-integrity-and-ai-use-disclosure)
- [Citation and Licences](#citation-and-licences) · [Author and Licence](#author-and-licence)

## Research Problem and Objective

Content creators often learn only after posting that a post breaks community guidelines. The project studies an
LLM-based pre-posting check that classifies a post, explains the possible problem and suggests a safer version that
keeps the original meaning, facts and purpose as far as possible. The research questions of the Research Proposal are:

1. How accurately can an LLM classify social media text as hate, offensive or normal compared with a baseline model?
2. Can the LLM find the part of the text that causes the problem and explain it in simple language?
3. Can the LLM rewrite problematic text so that the problem is reduced while meaning, facts and purpose are kept?
4. What are the main mistakes and limitations of the system?

## Dataset and Official Split

- **Source:** The dataset was obtained from the official HateXplain GitHub repository identified in the Research Proposal. The raw dataset file was downloaded from the repository's raw file URL.
  <https://raw.githubusercontent.com/hate-alert/HateXplain/refs/heads/master/Data/dataset.json>
- **Official split:** <https://raw.githubusercontent.com/hate-alert/HateXplain/refs/heads/master/Data/post_id_divisions.json>
  (8:1:1, used unchanged).
- **Size:** 20,148 posts, three annotators per post. After removing posts without a majority label and conflicting
  duplicates (Notebook 02), 19,185 posts remain: 15,344 train, 1,921 validation and 1,920 test.
- **Research label mapping (defined in this project, not part of HateXplain or any platform policy):**
  normal → *Compliant*, offensive → *Needs Review*, hatespeech → *Non-compliant*.
- The dataset is **not included** in this repository. `scripts/download_hatexplain.py` downloads both files from the
  source above and verifies their SHA-256 fingerprints.

## Methodology

| Notebook | Stage |
|---|---|
| 01 | Dataset exploration |
| 02 | Data preparation: majority label, research label mapping, official split |
| 03 | Baseline: word TF-IDF + logistic regression (class-balanced), compared with a majority-class baseline |
| 03b | **Final detector:** word + character TF-IDF + logistic regression; Non-compliant threshold 0.30 chosen on validation (recall target 0.80, at most 0.02 macro F1 loss); evaluated once on test |
| 04 | Zero-shot LLM classification with `qwen2.5:3b` (prompt frozen on 60 validation posts, evaluated on 300 other validation posts) |
| 05, 05b, 05c | Evidence, explanation and rewrite prompts V1–V3 on small validation samples, scored against the human rationales; V2 kept, V3 rejected; 05c also documents that the project has no platform rule set |
| 05d | Decision-rule comparison (Qwen alone, 03b alone, combined) on validation subsets; 03b kept as the classifier |
| 07 | Final evaluation of the integrated V2 pipeline on the test split (run once) |
| 08 (prep) | Selection of 100 unused validation posts (40 development, 60 confirmation) for the rewrite experiment |
| 08 | Rewrite-improvement experiment (improved prompt, automatic checks, one stricter retry, warning); run locally on CPU |
| 09 | Verification of the detector metrics from saved results; final prototype demonstration and requirement tests |

**Data use.** The test split was used only for the one-time evaluations in Notebooks 03, 03b and 07; it was already
used for the baseline results before Notebook 07 (disclosed there). Notebooks 04, 05–05d and 08 used validation posts
only. Notebook 09 read only the saved test confusion matrix; its demonstration used sentences written for it and three
Notebook 08 validation posts (text not shown).

**Notebooks not included in this repository** (kept with the original project files):
- *06 – integrated prototype:* a functional check of the V2 pipeline on development posts before Notebook 07. Notebook
  07 defines the same pipeline functions itself. Its post-ID file (`results/06_prototype_dev_run.csv`) is kept because
  the Notebook 08 preparation uses it to exclude posts that were already used.
- *07b – human review form:* the planned human review of 20 Notebook 07 examples was not carried out (see
  Limitations).
- *08 – Google Colab version:* an unrun duplicate of Notebook 08 for a Colab GPU; the experiment was run locally.

## Results

All values are taken from the saved result files in `results/`.

### Final Detector 03b (1,920 Test Posts, Threshold 0.30)

Source: `results/09_final_prototype/09_metric_verification.json` (recomputed from the confusion matrix in
`results/03b_improved_baseline_metrics.json`; identical to Notebook 07).

| Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
|---|---|---|---|---|
| 0.6620 | 0.6458 | 0.6518 | 0.6424 | 0.6538 |

| View | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Non-compliant vs rest | 494 | 265 | 100 | 1,061 | 0.651 | 0.832 | 0.730 |
| Flagged (Needs Review or Non-compliant) vs Compliant | 949 | 234 | 192 | 545 | 0.802 | 0.832 | 0.817 |
| Needs Review vs rest | 232 | 192 | 315 | 1,181 | 0.547 | 0.424 | 0.478 |
| Compliant vs rest | 545 | 192 | 234 | 949 | 0.739 | 0.700 | 0.719 |

Confusion matrix (rows = reference, columns = prediction; Compliant, Needs Review, Non-compliant):
`[[545, 135, 99], [149, 232, 166], [43, 57, 494]]`.

The word-only baseline (Notebook 03) reached accuracy 0.6646 and macro F1 0.6537 but a lower Non-compliant recall
(0.742); 03b trades a little macro F1 for higher Non-compliant recall. The 03b results file also contains an
"unadjusted" test entry (accuracy 0.674) labelled *transparency only*; it is not the frozen detector.

### LLM Classification (Notebook 04, 300 Validation Posts)

Zero-shot `qwen2.5:3b` reached macro F1 0.375 (03b: 0.598; Notebook 03: 0.592) and Non-compliant recall 0.837
(03b: 0.772), because it over-predicts hate speech. The detector therefore remained 03b.

### Integrated V2 Pipeline (Notebook 07, Test Split, Run Once)

The evidence words agreed with the human highlights with a mean F1 of 0.576 (marking every word: 0.432). Only 38.9% of
the minimal-edit V2 rewrites were re-checked as Compliant by 03b. The historical status rule of this pipeline sent
52.4% of posts to human review, which motivated the automatic rewrite approach of Notebook 08. These results are kept
unchanged as a record.

### Rewrite Improvement (Notebook 08, 60 Validation Confirmation Posts)

Both versions used `qwen2.5:3b` (the fixed model rule selected 3B because only a 4 GB GPU was available), so the
comparison measures the improved prompt, the stricter retry and the checks. Source:
`results/08_rewrite_improvement/08_comparison_metrics.json`.

| Measure (60 confirmation posts) | V2 | Improved |
|---|---|---|
| All automatic checks passed | 19 (32%) | 26 (43%) |
| Returned with a warning | – | 34 (57%) |
| Harm still flagged by at least one judge | 33 | 25 |
| Hate speech classifier flags rewrite (originals: 49) | 26 | 11 |
| Offensive language classifier flags rewrite (originals: 53) | 28 | 19 |
| Mean share of human-highlighted words removed | 0.56 | 0.71 |
| Mean meaning similarity to original | 0.83 | 0.76 |
| Not entailed by the original (estimate of unsupported content) | 5 | 17 |
| Mean share of new content words | 0.18 | 0.35 |
| Judged to contradict the original | 3 | 5 |

11 posts passed all checks only with the improved rewrite and 4 only with V2 (exact McNemar test p = 0.118), so the
difference is **not statistically significant** on 60 posts (development posts: 22 against 14, p = 0.039). The gain in
harm reduction came with **lower meaning preservation and more unsupported content**, and for the 25 Non-compliant
reference posts only 7 improved rewrites (V2: 6) passed all checks.

**Individual rewrites were not saved.** To avoid storing post text, Notebook 08 saved only measures and fingerprints
for each post, so the individual development and confirmation rewrites cannot be shown.

## Final Prototype

`src/compliance_rewriter.py`, used by a local web interface (`app.py`) and a command-line program
(`run_prototype.py`). The prototype loads the saved 03b model (it is not retrained) and the prompts, model and checks
locked in Notebook 08, and verifies all fingerprints before use.

```
input post
  └─► 03b detector (word + character TF-IDF, logistic regression, Non-compliant threshold 0.30)
        ├─ Compliant ─────────────► original post returned unchanged ("No issue detected")
        └─ Potentially Offensive (research class: Needs Review) / Non-compliant
              └─► rewrite prompt (qwen2.5:3b in Ollama: detected words, scope, rewrite, explanation)
                    └─► automatic checks: 03b re-check, hate speech classifier, offensive language classifier,
                        meaning similarity, contradiction (NLI)
                          ├─ all passed ──► final rewrite
                          └─ any failed ──► one stricter rewrite ─► checks again
                                              ├─ passed ──► final rewrite
                                              └─ failed ──► better rewrite returned WITH A WARNING
```

- **No human review.** Every flagged post receives a complete rewrite. If the language model gives no usable answer in
  either attempt, a word-removal fallback still returns a rewrite with a warning.
- **Terminology.** *Needs Review* is the research class name kept in all saved results. In the prototype it is a
  classification label only and is displayed as *Potentially Offensive*. The review status of the earlier V2 pipeline
  (Notebook 07) included human review; it is reported only as a historical result.
- **Output.** Category, detected words, explanation, final post, automatic check scores, attempt history (including
  the retry) and a warning when the checks are not fully passed. The three statuses are *No issue detected*,
  *Safer rewrite – automatic checks passed* and *Safer rewrite – WARNING: automatic checks not fully passed*.

**Example output.** [`examples/prototype_output_examples.md`](examples/prototype_output_examples.md) contains the
unedited output of `run_prototype.py` for four illustrative sentences written for the demonstration (not dataset
posts), including both quality problems seen in that run. An excerpt:

```text
ORIGINAL POST:
  Our new manager is a complete idiot and his stupid ideas are ruining the team.

CATEGORY: Non-compliant  (research class: Non-compliant; P(Non-compliant) = 0.62)

STATUS: Safer rewrite - automatic checks passed

DETECTED CONTENT: complete idiot, stupid ideas, ruining the team

EXPLANATION (statement-level rewrite, attempt 2):
  Changed harsh language to a softer, more neutral description.

FINAL REWRITTEN POST:
  The new manager's ideas are not helpful and this is causing the team to struggle.

AUTOMATIC CHECKS:
  03b on rewrite: Compliant | hate prob 0.00 | offensive prob 0.12 | meaning similarity 0.71 | contradiction prob 0.00
  Attempts: 1 (improved): failed 03b; 2 (strict): passed
```

## Installation

Tested on Windows 10 with Python 3.10.6 (CPU only) and Ollama 0.40.19.

1. Create a virtual environment and install the pinned packages:
   ```
   python -m venv .venv
   .venv\Scripts\activate            # Windows
   source .venv/bin/activate         # macOS / Linux
   pip install -r requirements.txt
   pip install -r requirements-notebooks.txt   # only needed to run the notebooks
   ```
   scikit-learn must be 1.7.2 so that the saved 03b model loads unchanged. A GPU is not needed. On Windows, use a short
   folder path (for example `C:\projects\repo`): some notebook packages contain very long file paths that can exceed the
   Windows path-length limit.
   `requirements.txt` includes Streamlit for the web interface.
2. Install [Ollama](https://ollama.com) and make sure it is running (the Ollama desktop application starts the server;
   otherwise run `ollama serve` in a separate terminal). Then pull the rewriting model:
   ```
   ollama pull qwen2.5:3b
   ```
   The prototype checks that the model digest equals the locked one (`357c53fb659c…`, Q4_K_M).
3. The four judge models are downloaded from Hugging Face on first use (about 2 GB) at the revisions recorded in
   `results/08_rewrite_improvement/08_frozen_rewrite_config.json`. Warnings about unauthenticated Hugging Face requests
   or Windows symlinks are harmless; no token is needed.

The prototype needs only the files in this repository; the dataset is needed only to reproduce the notebooks.

## Running the Prototype

Everything runs locally on your own computer after the installation above; GitHub only stores the code and does not run
the model.

**Web interface.** From the repository root, with the virtual environment activated and Ollama running:

```
streamlit run app.py
```

Streamlit prints a local address (normally <http://localhost:8501>) and opens it in the browser. Paste a post into the
text box and click **Assess and Rewrite**. The interface shows the category, the detected content and explanation, the
final post (the original unchanged for a Compliant post, otherwise the final rewrite), the automatic check results, the
attempts, and a warning when the checks are not fully passed. The first assessment takes longer because the judge
models are loaded.

**Command line.**

```
python run_prototype.py --demo
python run_prototype.py "Our new manager is a complete idiot and his ideas are ruining the team."
python run_prototype.py --json "Some post"
```

From Python:

```python
import sys; sys.path.insert(0, "src")
import compliance_rewriter as cr
rw = cr.ComplianceRewriter.from_files("models/tfidf_word_char_lr_improved.joblib",
                                      "results/08_rewrite_improvement/08_rewrite_prompts.json",
                                      "results/08_rewrite_improvement/08_frozen_rewrite_config.json")
print(cr.format_result(rw.assess("text of a post")))
```

Each result contains `original_post`, `research_label`, `display_label`, `probabilities`, `label_note`, `status`,
`detected_content`, `explanation`, `rewrite_scope`, `final_post`, `attempts`, `checks`, `checks_passed`, `warning` and
`seconds`. On a laptop CPU a flagged post takes about 10–50 seconds.

## Tests

```
python -m unittest discover -s tests -v            # 16 tests without live models (3 integration tests are skipped)
$env:RUN_INTEGRATION = "1"; python -m unittest tests.test_integration -v     # live models, Windows PowerShell
RUN_INTEGRATION=1 python -m unittest tests.test_integration -v              # live models, macOS / Linux
```

The tests check that Compliant input is returned unchanged, flagged input goes through the rewrite workflow, a failed
check triggers the stricter retry, a warning is returned when the checks still fail, the fallback works when no usable
answer is produced, tampered prompts, configuration or model fingerprints are rejected, the threshold is 0.30, the
download script uses the exact dataset URL, the output fields (including the *Potentially Offensive* label) are
present, and no human-review stage exists. `tests/test_app.py` runs the real `app.py` with stand-in models and checks
what the interface displays for a Compliant post, a passing rewrite and a rewrite returned with a warning. Only
sentences written for the tests are used.

## Reproducing the Research

1. `python scripts/download_hatexplain.py` downloads `data/dataset.json` and `data/post_id_divisions.json` and
   verifies them.
2. Run the notebooks in order. Notebooks 04–09 need Ollama with `qwen2.5:3b`. Notebook 02 creates
   `data/processed/` (not included, because it contains post text).
3. The saved outputs are the results reported in the dissertation. Several notebooks have overwrite guards and stop
   rather than replace existing result files. Notebooks 03b and 07 (test split) and Notebook 08 were run once and
   should not be rerun.
4. `08_prep_sample_and_bundle_local.ipynb` creates `colab_upload_08/08_bundle.zip` (the 100 selected validation
   posts; not included because it contains post text), which Notebook 08 and Section 5 of Notebook 09 read.
5. Release notes at the top of Notebooks 03b and 09 record the only differences from the original project files: in
   the original folder the 03b file also contains an older draft with identical code and results, and Notebook 09
   imported the prototype from `github_release/src`. The *Potentially Offensive* display label was added to the
   prototype after Notebook 09 was run, so its saved outputs print the research class name *Needs Review*.

## Repository Structure

```
├── README.md, requirements.txt, requirements-notebooks.txt, .gitignore
├── app.py                               local web interface (Streamlit): streamlit run app.py
├── run_prototype.py                     command-line entry point of the final prototype
├── src/compliance_rewriter.py           final prototype (detector, rewriting, checks, retry, warning, fallback)
├── tests/                               workflow logic, locked files, interface display, live integration (opt-in)
├── scripts/download_hatexplain.py       dataset download from the exact source, with fingerprint check
├── examples/prototype_output_examples.md   unedited prototype output for four illustrative sentences
├── models/                              03b detector (5.8 MB) and Notebook 03 baseline (2.6 MB)
├── results/                             metrics (JSON), per-post IDs and measures without post text (CSV), figures
│   ├── 08_rewrite_improvement/          locked prompts and configuration used by the prototype; Notebook 08 results
│   ├── 09_final_prototype/              metric verification and demonstration results
│   └── baseline_audit/                  audit of the Notebook 03 baseline referenced in Notebooks 03 and 03b
└── 01_ … 09_ notebooks                  the research process with saved outputs (see Methodology)
```

## Figures

| Figure | Notebook | Content |
|---|---|---|
| [01_class_distribution](results/figures/01_class_distribution.png) | 03 | Research label distribution in the official splits |
| [02_validation_model_comparison](results/figures/02_validation_model_comparison.png) | 03 | Validation metrics of the majority-class baseline and TF-IDF models |
| [03_test_confusion_matrix](results/figures/03_test_confusion_matrix.png) | 03 | Test confusion matrix of the word TF-IDF baseline |
| [04_test_per_class_f1](results/figures/04_test_per_class_f1.png) | 03 | Test F1 per class of the word TF-IDF baseline |
| [03b_validation_threshold_tradeoff](results/figures/03b_validation_threshold_tradeoff.png) | 03b | Validation Non-compliant recall and macro F1 per threshold; 0.30 selected |
| [03b_test_confusion_matrix](results/figures/03b_test_confusion_matrix.png) | 03b | Test confusion matrix of the final detector |
| [03b_test_comparison_with_nb03](results/figures/03b_test_comparison_with_nb03.png) | 03b | Final detector compared with the Notebook 03 baseline |
| [04_dev_prompt_comparison](results/figures/04_dev_prompt_comparison.png) | 04 | Development comparison of the two Qwen prompts |
| [04_eval_confusion_matrices](results/figures/04_eval_confusion_matrices.png) | 04 | Confusion matrices on the 300 validation evaluation posts |
| [04_eval_comparison_with_baselines](results/figures/04_eval_comparison_with_baselines.png) | 04 | Qwen compared with the Notebook 03 and 03b classifiers |
| [05_dev_rewrite_recheck](results/figures/05_dev_rewrite_recheck.png) | 05 | Category of 20 development posts before and after the V1 rewrite |
| [05b_v1_v2_comparison](results/figures/05b_v1_v2_comparison.png) | 05b | Prompt V1 compared with V2 (evidence and rewrite measures) |
| [05c_v2_v3_comparison](results/figures/05c_v2_v3_comparison.png) | 05c | Prompt V2 compared with V3 (V3 rejected) |
| [07_test_classification_and_status](results/figures/07_test_classification_and_status.png) | 07 | Test classification and historical review status of the V2 pipeline |
| [08_v2_vs_improved_rewrite](results/08_rewrite_improvement/figures/08_v2_vs_improved_rewrite.png) | 08 | V2 compared with the improved rewrite on the 60 confirmation posts |

The prefixes of the Notebook 03 figures (`01_` to `04_`) are figure numbers within Notebook 03.

![Final detector confusion matrix](results/figures/03b_test_confusion_matrix.png)

![V2 compared with the improved rewrite](results/08_rewrite_improvement/figures/08_v2_vs_improved_rewrite.png)

## Limitations

- The categories are HateXplain research labels, not platform policies; the project has no platform rule set
  (Notebook 05c, Section 2).
- The test split had already been used for the baseline results before the integrated pipeline was evaluated on it.
- A post-hoc near-duplicate audit identified seven text groups spanning different dataset splits after lowercasing and removing punctuation and placeholder tokens. Three groups included test posts. No exact text duplicates crossed splits. At most two test predictions may have been affected, corresponding to approximately 0.1 percentage points of test accuracy. This indicates a small potential near-duplicate leakage limitation.
- The rewriting model is small (3 billion parameters, 4-bit) because only a 4 GB AMD GPU and a CPU were available.
  Some rewrites keep an exclusionary message in milder words or add counter-claims; the improved rewrite preserved
  less meaning and added more unsupported content than V2.
- The automatic judges are imperfect: the NLI check does not reliably detect added claims, and a rewrite that passes
  all checks can still be harmful.
- The detector misses some vulgar or offensive posts (they are returned unchanged) and flags some harmless posts.
- The rewrite experiment used 100 validation posts that 03b had already seen during model selection, and its
  individual rewrites were not saved.
- The small human review of explanations and rewrites planned in the Research Proposal (Section 6.16 and Table 4.1)
  was not carried out. Explanations were assessed only against the HateXplain human highlights. This is a research
  evaluation step, not part of the final workflow, which stays fully automatic.
- The detailed review of difficult cases (Research Proposal, Section 6.12) and the error analysis by target group
  (Section 6.14) were not carried out; error analysis was limited to counts and post IDs so that no post text was
  displayed.
- Fact preservation, purpose and readability of the rewrites (Research Proposal, Table 6.6) were estimated only with
  automatic measures, not judged by people.
- Language-model outputs are not always exactly repeatable across runs and hardware.

## Academic Integrity and AI-Use Disclosure

This repository accompanies an MSc Data Science dissertation (Liverpool John Moores University, delivered with upGrad).
Any use of generative AI tools in the project must be declared in the dissertation and in the official LJMU/upGrad
declaration, following the university's rules. This README does not replace that declaration.

## Citation and Licences

HateXplain (official repository: <https://github.com/hate-alert/HateXplain>, MIT License):

> Mathew, B., Saha, P., Yimam, S. M., Biemann, C., Goyal, P. and Mukherjee, A. (2021) 'HateXplain: A Benchmark Dataset
> for Explainable Hate Speech Detection', *Proceedings of the AAAI Conference on Artificial Intelligence*, 35(17),
> pp. 14867–14875.

Models used: Qwen2.5-3B-Instruct (Ollama `qwen2.5:3b`), `facebook/roberta-hate-speech-dynabench-r4-target`,
`cardiffnlp/twitter-roberta-base-offensive`, `cross-encoder/nli-deberta-v3-base` and
`sentence-transformers/all-mpnet-base-v2`. Each is subject to its own licence.

## Author and Licence

> **To be completed by the author before publication:**
> - Author: *to be added*
> - Licence for this code: *to be chosen* (add a `LICENSE` file when chosen)
