"""Fake news detection (LIAR2-derived, binary) - Tool Battle, MLWEU 2026.

Classical ML pipeline: sparse TF-IDF + metadata logistic regression,
gradient boosting on target-encoded / SVD / handcrafted features, and a
rank-average blend. Everything is validated with 5-fold stratified CV where
all fitted transformers live inside the fold (no leakage).

Usage: python -I train.py <data_dir> <out_dir>
"""
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

warnings.filterwarnings("ignore")
SEED = 42
DATA, OUT = sys.argv[1], sys.argv[2]

TEXT_COLS = ["statement", "subject", "speaker", "speaker_description", "state_info", "context"]
CAT_COLS = ["speaker", "state_info", "context_norm", "year_s", "subject_first"]


def prepare(df):
    df = df.copy()
    for c in TEXT_COLS:
        df[c] = df[c].fillna("").astype(str).str.strip()
    d = pd.to_datetime(df["date"], format="%B %d, %Y", errors="coerce")
    df["year"] = d.dt.year.fillna(-1).astype(int)
    df["month"] = d.dt.month.fillna(-1).astype(int)
    df["dow"] = d.dt.dayofweek.fillna(-1).astype(int)
    df["year_s"] = df["year"].astype(str)
    df["context_norm"] = df["context"].str.lower().str.replace(r"^(an?|the)\s+", "", regex=True)
    df["subject_first"] = df["subject"].str.split(";").str[0]
    return df


def handcrafted(df):
    s = df["statement"]
    f = pd.DataFrame(index=df.index)
    f["n_char"] = s.str.len()
    f["n_word"] = s.str.split().str.len()
    f["n_digit"] = s.str.count(r"\d")
    f["has_pct"] = s.str.contains(r"%|percent", case=False).astype(int)
    f["has_dollar"] = s.str.contains(r"\$").astype(int)
    f["n_quote"] = s.str.count(r"[\"“”]")
    f["n_excl"] = s.str.count("!")
    f["n_q"] = s.str.count(r"\?")
    f["caps_ratio"] = s.str.count(r"[A-Z]") / f["n_char"].clip(lower=1)
    f["n_allcaps"] = s.apply(lambda t: sum(1 for w in t.split() if len(w) > 2 and w.isupper()))
    f["starts_says"] = s.str.lower().str.startswith("says").astype(int)
    f["n_subject"] = df["subject"].str.count(";") + (df["subject"] != "").astype(int)
    f["desc_len"] = df["speaker_description"].str.len()
    f["no_state"] = (df["state_info"] == "").astype(int)
    f["year"], f["month"], f["dow"] = df["year"], df["month"], df["dow"]
    return f.astype(float)


def subj_tok(s):
    return [t.strip() for t in s.split(";") if t.strip()]


def sparse_blocks():
    """Unfitted vectorizers for the linear model, as (name, column, vectorizer)."""
    return [
        ("stmt_word", "statement", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode")),
        ("stmt_char", "statement", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=150000)),
        ("subject", "subject", TfidfVectorizer(tokenizer=subj_tok, lowercase=True, token_pattern=None, min_df=2)),
        ("context", "context", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("desc", "speaker_description", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)),
    ]


def fit_linear(tr, y_tr, te, groups=None, C=3.0):
    """LR on TF-IDF text + one-hot metadata. `groups` selects feature blocks (ablation)."""
    Xtr, Xte = [], []
    for name, col, vec in sparse_blocks():
        if groups is not None and name not in groups:
            continue
        Xtr.append(vec.fit_transform(tr[col]))
        Xte.append(vec.transform(te[col]))
    if groups is None or "meta" in groups:
        oh = OneHotEncoder(handle_unknown="ignore", min_frequency=2)
        cols = ["speaker", "state_info", "year_s", "month"]
        Xtr.append(oh.fit_transform(tr[cols].astype(str)))
        Xte.append(oh.transform(te[cols].astype(str)))
    Xtr, Xte = hstack(Xtr).tocsr(), hstack(Xte).tocsr()
    m = LogisticRegression(C=C, max_iter=3000, solver="liblinear")
    m.fit(Xtr, y_tr)
    return m.predict_proba(Xte)[:, 1]


def fit_gbm(tr, y_tr, te):
    """HistGradientBoosting on handcrafted + target-encoded categoricals + SVD of text
    + an inner-CV logistic text score (stacking feature)."""
    # Target encoding: sklearn's TargetEncoder cross-fits internally on fit_transform,
    # so training rows never see their own label.
    te_enc = TargetEncoder(target_type="binary", cv=5, smooth="auto", random_state=SEED)
    tr_te = te_enc.fit_transform(tr[CAT_COLS].astype(str), y_tr)
    te_te = te_enc.transform(te[CAT_COLS].astype(str))

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    A, B = vec.fit_transform(tr["statement"]), vec.transform(te["statement"])
    svd = TruncatedSVD(n_components=40, random_state=SEED)
    tr_svd, te_svd = svd.fit_transform(A), svd.transform(B)

    # Stacking feature: text-only LR score, out-of-fold for train rows.
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED + 1)
    tr_txt = np.zeros(len(tr))
    for a, b in inner.split(tr, y_tr):
        tr_txt[b] = fit_linear(tr.iloc[a], y_tr[a], tr.iloc[b], groups={"stmt_word", "stmt_char", "subject"})
    te_txt = fit_linear(tr, y_tr, te, groups={"stmt_word", "stmt_char", "subject"})

    Xtr = np.hstack([handcrafted(tr).values, tr_te, tr_svd, tr_txt[:, None]])
    Xte = np.hstack([handcrafted(te).values, te_te, te_svd, te_txt[:, None]])
    m = HistGradientBoostingClassifier(
        learning_rate=0.04, max_iter=400, max_leaf_nodes=15, min_samples_leaf=30,
        l2_regularization=1.0, max_features=0.6, early_stopping=True,
        validation_fraction=0.15, n_iter_no_change=30, random_state=SEED)
    m.fit(Xtr, y_tr)
    return m.predict_proba(Xte)[:, 1]


def blend(*preds):
    return np.mean([rankdata(p) / len(p) for p in preds], axis=0)


def main():
    train = prepare(pd.read_csv(f"{DATA}/train.csv"))
    test = prepare(pd.read_csv(f"{DATA}/test.csv"))
    y = train["label"].values.astype(int)
    print(f"train={train.shape} test={test.shape} fake_rate={y.mean():.4f}")
    print("duplicate statements train/test:", test["statement"].isin(train["statement"]).sum())
    print("test speakers seen in train: %.3f" % test["speaker"].isin(train["speaker"]).mean())
    print("year range train:", train["year"].min(), train["year"].max(), "| test:", test["year"].min(), test["year"].max())

    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    names = ["lr_statement_word", "lr_text_only", "lr_meta_only", "lr_full", "gbm"]
    oof = {n: np.zeros(len(train)) for n in names}
    for k, (a, b) in enumerate(skf.split(train, y)):
        tr, va = train.iloc[a], train.iloc[b]
        oof["lr_statement_word"][b] = fit_linear(tr, y[a], va, groups={"stmt_word"})
        oof["lr_text_only"][b] = fit_linear(tr, y[a], va, groups={"stmt_word", "stmt_char"})
        oof["lr_meta_only"][b] = fit_linear(tr, y[a], va, groups={"subject", "context", "desc", "meta"})
        oof["lr_full"][b] = fit_linear(tr, y[a], va)
        oof["gbm"][b] = fit_gbm(tr, y[a], va)
        print(f"fold {k}: " + "  ".join(f"{n}={roc_auc_score(y[b], oof[n][b]):.4f}" for n in names), flush=True)

    print("\n=== 5-fold OOF ROC-AUC ===")
    for n in names:
        fold_auc = [roc_auc_score(y[b], oof[n][b]) for _, b in skf.split(train, y)]
        print(f"{n:20s} {roc_auc_score(y, oof[n]):.4f}  (fold mean {np.mean(fold_auc):.4f} +/- {np.std(fold_auc):.4f})")
    # per-fold rank blend (ranks are computed within each validation fold)
    bl = np.zeros(len(train))
    for _, b in skf.split(train, y):
        bl[b] = blend(oof["lr_full"][b], oof["gbm"][b])
    fold_auc = [roc_auc_score(y[b], bl[b]) for _, b in skf.split(train, y)]
    print(f"{'blend lr_full+gbm':20s} {np.mean(fold_auc):.4f} +/- {np.std(fold_auc):.4f} (fold mean)")

    # Temporal sanity check: train on older 80%, validate on newest 20%.
    order = np.argsort(pd.to_datetime(train["date"], format="%B %d, %Y", errors="coerce").values, kind="stable")
    cut = int(0.8 * len(train))
    a, b = order[:cut], order[cut:]
    p1 = fit_linear(train.iloc[a], y[a], train.iloc[b])
    p2 = fit_gbm(train.iloc[a], y[a], train.iloc[b])
    print(f"\ntemporal holdout (newest 20%): lr_full={roc_auc_score(y[b], p1):.4f} gbm={roc_auc_score(y[b], p2):.4f} "
          f"blend={roc_auc_score(y[b], blend(p1, p2)):.4f}")

    # Final fit on all training data -> test predictions.
    p_lr = fit_linear(train, y, test)
    p_gbm = fit_gbm(train, y, test)
    pred = blend(p_lr, p_gbm)
    pred = np.clip(pred, 0.001, 0.999)
    sub = pd.DataFrame({"id": test["id"].values, "prediction": np.round(pred, 5)})
    sub.to_csv(f"{OUT}/submission.csv", index=False)
    print("\nsubmission:", sub.shape, "mean=%.3f" % sub["prediction"].mean(),
          "corr(lr,gbm)=%.3f" % np.corrcoef(p_lr, p_gbm)[0, 1])


if __name__ == "__main__":
    main()
