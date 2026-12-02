"""Baseline audit (read-only with respect to all existing project files).

Run from the project folder:  .venv\\Scripts\\python.exe results\\baseline_audit\\baseline_audit.py

Part C - confusion matrix: read from results/03_baseline_metrics.json AND reproduced by loading the saved
         model (no retraining) and predicting the existing test set.
Part D - improvement experiments use TRAIN and VALIDATION only. The test set is never used for tuning or
         selection. Descriptive error analysis by annotator agreement is reported for validation and test.

All outputs are written to results/baseline_audit/. No post text is printed or saved.
"""
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support, accuracy_score
from sklearn.model_selection import StratifiedKFold

SEED = 42
CLASSES = ["Compliant", "Needs Review", "Non-compliant"]
OUT = Path("results") / "baseline_audit"
OUT.mkdir(parents=True, exist_ok=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()


def scores(y, p):
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=CLASSES, zero_division=0)
    return {"accuracy": accuracy_score(y, p),
            "macro_f1": f1_score(y, p, labels=CLASSES, average="macro", zero_division=0),
            **{f"f1_{c}": f1[i] for i, c in enumerate(CLASSES)},
            **{f"recall_{c}": rc[i] for i, c in enumerate(CLASSES)}}


train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/val.csv")
test = pd.read_csv("data/processed/test.csv")
report = {"inputs_sha256": {p: sha(p) for p in [
    "data/processed/train.csv", "data/processed/val.csv", "data/processed/test.csv",
    "models/tfidf_logistic_regression_baseline.joblib", "results/03_baseline_metrics.json"]}}

# ----------------------------------------------------------------------------- Part C
saved = json.load(open("results/03_baseline_metrics.json", encoding="utf-8"))
cm_saved = np.array(saved["test_metrics"]["confusion_matrix"]["rows_actual_cols_predicted"])
assert saved["test_metrics"]["confusion_matrix"]["labels"] == CLASSES

model = joblib.load("models/tfidf_logistic_regression_baseline.joblib")   # loaded, NOT retrained
test_pred = model.predict(test["text"])
cm_repro = confusion_matrix(test["compliance_category"], test_pred, labels=CLASSES)
print("Saved confusion matrix == reproduced from saved model:", bool((cm_saved == cm_repro).all()))

cm_df = pd.DataFrame(cm_repro, index=[f"actual {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES])
pr, rc, f1, sup = precision_recall_fscore_support(test["compliance_category"], test_pred, labels=CLASSES)
per_class = pd.DataFrame({"support": sup, "correct": np.diag(cm_repro), "incorrect": sup - np.diag(cm_repro),
                          "precision": pr, "recall": rc, "f1": f1}, index=CLASSES)
mistakes = sorted(((CLASSES[i], CLASSES[j], int(cm_repro[i, j])) for i in range(3) for j in range(3) if i != j),
                  key=lambda t: -t[2])
cm_df.to_csv(OUT / "test_confusion_matrix.csv")
per_class.round(4).to_csv(OUT / "test_per_class_metrics.csv")
print(cm_df, "\n", per_class.round(4), "\n", mistakes)
report["part_c"] = {"confusion_matrix_matches_saved": bool((cm_saved == cm_repro).all()),
                    "confusion_matrix": cm_repro.tolist(), "labels": CLASSES,
                    "per_class": per_class.round(4).to_dict(orient="index"),
                    "mistakes_ranked": mistakes}

# ----------------------------------------------------------------------------- Annotator agreement (read-only)
raw = json.load(open("data/dataset.json", encoding="utf-8"))
LABEL2CAT = {"normal": "Compliant", "offensive": "Needs Review", "hatespeech": "Non-compliant"}
votes = {pid: [LABEL2CAT[a["label"]] for a in p["annotators"]] for pid, p in raw.items()}


def agreement_view(df, pred, name):
    d = df[["post_id", "compliance_category"]].copy()
    d["pred"] = pred
    d["agree"] = d["post_id"].map(lambda i: Counter(votes[i]).most_common(1)[0][1])
    d["correct"] = d["pred"] == d["compliance_category"]
    # For a wrong prediction: did at least one annotator choose the predicted class?
    d["pred_matches_an_annotator"] = [p in votes[i] for i, p in zip(d["post_id"], d["pred"])]
    by_agree = d.groupby("agree").agg(posts=("correct", "size"), error_rate=("correct", lambda s: 1 - s.mean()))
    err = d[~d["correct"]]
    out = {
        "posts_by_agreement": {int(k): int(v) for k, v in by_agree["posts"].items()},
        "error_rate_by_agreement": {int(k): round(float(v), 4) for k, v in by_agree["error_rate"].items()},
        "errors": int(len(err)),
        "errors_on_2of3_posts": int((err["agree"] == 2).sum()),
        "errors_where_prediction_matches_a_minority_annotator": int(err["pred_matches_an_annotator"].sum()),
        "opposite_end_errors": int(((err["compliance_category"] == "Compliant") & (err["pred"] == "Non-compliant")).sum()
                                   + ((err["compliance_category"] == "Non-compliant") & (err["pred"] == "Compliant")).sum()),
        "opposite_end_errors_matching_an_annotator": int(err[err["compliance_category"].isin(["Compliant", "Non-compliant"])
                                                             & err["pred"].isin(["Compliant", "Non-compliant"])]
                                                         ["pred_matches_an_annotator"].sum()),
    }
    print(f"\n[{name}] agreement analysis:", out)
    return out


report["label_quality"] = {
    "validation_selected_model": agreement_view(val, model.predict(val["text"]), "validation"),
    "test_selected_model_descriptive_only": agreement_view(test, test_pred, "test"),
}
# Ceiling check on validation: how often does a single annotator agree with the majority label?
ann_vs_majority = []
for pid, gold in zip(val["post_id"], val["compliance_category"]):
    ann_vs_majority += [v == gold for v in votes[pid]]
report["label_quality"]["validation_single_annotator_agreement_with_majority"] = round(float(np.mean(ann_vs_majority)), 4)

# ----------------------------------------------------------------------------- Part D experiments (train/val only)
X_tr, y_tr = train["text"], train["compliance_category"].to_numpy()
X_va, y_va = val["text"], val["compliance_category"].to_numpy()
WORD = dict(analyzer="word", ngram_range=(1, 2), max_features=50_000, min_df=2, sublinear_tf=True)
CHAR = dict(analyzer="char_wb", ngram_range=(2, 5), max_features=100_000, min_df=2, sublinear_tf=True)


def lr(cw="balanced", C=1.0):
    return LogisticRegression(C=C, max_iter=3000, class_weight=cw, random_state=SEED)


def run(name, feats, cw="balanced"):
    t = time.time()
    vecs = [TfidfVectorizer(**f) for f in feats]
    Xtr = hstack([v.fit_transform(X_tr) for v in vecs]).tocsr()          # vocabulary from TRAIN only
    Xva = hstack([v.transform(X_va) for v in vecs]).tocsr()
    clf = lr(cw).fit(Xtr, y_tr)
    pred = clf.predict(Xva)
    val_preds[name] = pred
    s = scores(y_va, pred)
    s.update(model=name, n_features=Xtr.shape[1], seconds=round(time.time() - t, 1))
    print(f"{name:<42} val macro F1 {s['macro_f1']:.4f}  ({s['seconds']}s)")
    return s


val_preds = {}
rows = [
    run("word 1-2 (standard)  [NB03 candidate]", [WORD], cw=None),
    run("word 1-2 (balanced)  [NB03 selected]", [WORD]),
    run("char_wb 2-5 (balanced)", [CHAR]),
    run("word 1-2 + char_wb 2-5 (balanced)", [WORD, CHAR]),
]

# Paired bootstrap on VALIDATION: is word+char better than the NB03 word model, or could it be noise?
rng = np.random.default_rng(SEED)
a, b = val_preds["word 1-2 (balanced)  [NB03 selected]"], val_preds["word 1-2 + char_wb 2-5 (balanced)"]
diffs = []
for _ in range(2000):
    i = rng.integers(0, len(y_va), len(y_va))
    diffs.append(f1_score(y_va[i], b[i], average="macro") - f1_score(y_va[i], a[i], average="macro"))
diffs = np.array(diffs)
boot = {"comparison": "word+char minus word (validation macro F1)", "resamples": 2000,
        "mean_diff": round(float(diffs.mean()), 4),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
        "share_of_resamples_where_word_char_better": round(float((diffs > 0).mean()), 4)}
report["part_d_bootstrap_word_vs_word_char"] = boot
print("Paired bootstrap:", boot)

# Threshold / class-weight experiment: tuned on 5-fold out-of-fold TRAIN probabilities, applied ONCE to val.
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof = np.zeros((len(X_tr), 3))
for tr_idx, te_idx in skf.split(X_tr, y_tr):
    v = TfidfVectorizer(**WORD)
    c = lr().fit(v.fit_transform(X_tr.iloc[tr_idx]), y_tr[tr_idx])
    oof[te_idx] = c.predict_proba(v.transform(X_tr.iloc[te_idx]))
order = list(c.classes_)
assert order == CLASSES
grid = np.round(np.arange(0.6, 1.81, 0.05), 2)
best = (-1, None)
for w_nr in grid:
    for w_nc in grid:
        w = np.array([1.0, w_nr, w_nc])
        f = f1_score(y_tr, np.array(CLASSES)[(oof * w).argmax(1)], average="macro")
        if f > best[0]:
            best = (f, w)
oof_base = f1_score(y_tr, np.array(CLASSES)[oof.argmax(1)], average="macro")
val_proba = model.predict_proba(X_va)            # the saved NB03 model (trained on train only)
val_adj = scores(y_va, np.array(CLASSES)[(val_proba * best[1]).argmax(1)])
val_adj.update(model=f"NB03 selected + class weights {best[1].tolist()} (tuned on train OOF)", n_features=None, seconds=None)
rows.append(val_adj)
print(f"Threshold weights {best[1].tolist()}: train-OOF macro F1 {oof_base:.4f} -> {best[0]:.4f}; "
      f"val macro F1 {val_adj['macro_f1']:.4f}")

exp = pd.DataFrame(rows).set_index("model")
exp.round(4).to_csv(OUT / "validation_experiments.csv")
report["part_d_validation_experiments"] = json.loads(exp.round(4).to_json(orient="index"))
report["part_d_threshold"] = {"tuned_on": "5-fold out-of-fold train probabilities", "weights_C_NR_NC": best[1].tolist(),
                              "train_oof_macro_f1_before": round(oof_base, 4), "train_oof_macro_f1_after": round(best[0], 4)}

# Validation confidence: are wrong predictions low-confidence?
conf = val_proba.max(1)
val_correct = model.predict(X_va) == y_va
bins = pd.cut(conf, [0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])
cal = pd.DataFrame({"bin": bins, "correct": val_correct}).groupby("bin", observed=True)["correct"].agg(["size", "mean"])
cal.columns = ["posts", "accuracy"]
cal.round(4).to_csv(OUT / "validation_confidence_bins.csv")
report["part_d_validation_confidence_bins"] = {str(k): {"posts": int(r.posts), "accuracy": round(float(r.accuracy), 4)}
                                              for k, r in cal.iterrows()}
print(cal.round(3))

report["note"] = ("Experiments used train and validation only. No new model was selected or saved; the test set "
                  "was used only to reproduce the saved Notebook 03 confusion matrix and for descriptive error analysis.")
json.dump(report, open(OUT / "baseline_audit_results.json", "w", encoding="utf-8"), indent=2, default=float)
print("\nSaved to", OUT)
