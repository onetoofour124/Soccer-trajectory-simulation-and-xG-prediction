"""
xG model trainer for StatsBomb open data.

Reads all *.json event files in a folder, extracts shots with embedded
freeze_frame, engineers features (geometry, body part, shot type,
technique, key-pass attributes, freeze-frame pressure), trains a
logistic regression and a gradient boosting classifier, evaluates them,
and saves artifacts to disk.

Pitch coordinates: StatsBomb 120 x 80, attacking goal at x=120, y in [36, 44].

Run:
    python xg_train.py --data "sports data" --out xg_artifacts
"""
from __future__ import annotations
import argparse, json, math, os, glob, warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import (
    roc_auc_score, log_loss, brier_score_loss,
)
import joblib

# StatsBomb pitch constants
PITCH_X, PITCH_Y = 120.0, 80.0
GOAL_X = 120.0
GOAL_CENTER_Y = 40.0
LEFT_POST_Y = 36.0
RIGHT_POST_Y = 44.0
GOAL_HEIGHT = 2.44  # meters; only relevant if you ever use 3D end_location

NUM_FEATURES = [
    "distance", "angle", "x", "y_abs",
    "gk_dist", "gk_to_goal_dist", "nearest_def_dist",
    "n_def_3m", "n_def_in_triangle",
    "pass_length", "shot_seconds_in_possession",
]
CAT_FEATURES = [
    "body_part", "shot_type", "technique",
    "pass_height", "pass_cross", "pass_through_ball", "pass_cutback",
    "first_time", "under_pressure",
]


# ----------- helpers -----------
def shot_distance(x: float, y: float) -> float:
    return math.hypot(GOAL_X - x, GOAL_CENTER_Y - y)


def shot_angle(x: float, y: float) -> float:
    """Angular width subtended by the goal posts at the shot location (radians)."""
    a = math.hypot(GOAL_X - x, LEFT_POST_Y - y)
    b = math.hypot(GOAL_X - x, RIGHT_POST_Y - y)
    c = RIGHT_POST_Y - LEFT_POST_Y
    denom = 2 * a * b
    if denom == 0:
        return 0.0
    cos_t = (a * a + b * b - c * c) / denom
    cos_t = max(-1.0, min(1.0, cos_t))
    return math.acos(cos_t)


def point_in_triangle(p, a, b, c) -> bool:
    """Barycentric test."""
    (x, y), (x1, y1), (x2, y2), (x3, y3) = p, a, b, c
    den = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    if den == 0:
        return False
    l1 = ((y2 - y3) * (x - x3) + (x3 - x2) * (y - y3)) / den
    l2 = ((y3 - y1) * (x - x3) + (x1 - x3) * (y - y3)) / den
    l3 = 1.0 - l1 - l2
    return (l1 >= 0) and (l2 >= 0) and (l3 >= 0)


def freeze_features(loc, ff):
    """Returns gk_dist, gk_to_goal_dist, nearest_def_dist, n_def_3m, n_def_in_triangle."""
    gk_dist = np.nan
    gk_to_goal = np.nan
    nearest_def = np.nan
    n_def_3m = 0
    n_def_in_tri = 0
    if not isinstance(ff, list) or loc is None:
        return gk_dist, gk_to_goal, nearest_def, n_def_3m, n_def_in_tri
    sx, sy = loc[0], loc[1]
    A = (sx, sy)
    B = (GOAL_X, LEFT_POST_Y)
    C = (GOAL_X, RIGHT_POST_Y)
    def_dists = []
    for p in ff:
        ploc = p.get("location")
        if not ploc or len(ploc) < 2:
            continue
        is_team = p.get("teammate", False)
        is_keeper = (p.get("position", {}) or {}).get("name") == "Goalkeeper"
        if is_keeper and not is_team:
            gk_dist = math.hypot(sx - ploc[0], sy - ploc[1])
            gk_to_goal = math.hypot(GOAL_X - ploc[0], GOAL_CENTER_Y - ploc[1])
        elif (not is_team) and (not is_keeper):
            d = math.hypot(sx - ploc[0], sy - ploc[1])
            def_dists.append(d)
            if point_in_triangle((ploc[0], ploc[1]), A, B, C):
                n_def_in_tri += 1
    if def_dists:
        nearest_def = min(def_dists)
        n_def_3m = sum(1 for d in def_dists if d <= 3.0)
    return gk_dist, gk_to_goal, nearest_def, n_def_3m, n_def_in_tri


def parse_timestamp(ts: str) -> float:
    if not isinstance(ts, str):
        return np.nan
    try:
        h, m, s = ts.split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    except Exception:
        return np.nan


# ----------- extraction -----------
def extract_shots_from_file(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        events = json.load(f)
    by_id = {e.get("id"): e for e in events}
    rows = []
    # also build possession start times for "shot seconds in possession"
    poss_start = {}
    for e in events:
        poss = e.get("possession")
        if poss is not None and poss not in poss_start:
            poss_start[poss] = parse_timestamp(e.get("timestamp"))
    for e in events:
        if (e.get("type") or {}).get("name") != "Shot":
            continue
        shot = e.get("shot") or {}
        loc = e.get("location")
        if not loc or len(loc) < 2:
            continue
        body = (shot.get("body_part") or {}).get("name")
        stype = (shot.get("type") or {}).get("name")
        tech = (shot.get("technique") or {}).get("name")
        outcome = (shot.get("outcome") or {}).get("name")
        sb_xg = shot.get("statsbomb_xg")
        first_time = bool(shot.get("first_time", False))
        ff = shot.get("freeze_frame")
        gk_dist, gk_to_goal, nearest_def, n3m, ntri = freeze_features(loc, ff)
        # key pass features
        key_pass_id = shot.get("key_pass_id")
        pass_height = "Unknown"
        pass_cross = False
        pass_through = False
        pass_cutback = False
        pass_length = np.nan
        if key_pass_id and key_pass_id in by_id:
            kp = (by_id[key_pass_id].get("pass") or {})
            pass_height = (kp.get("height") or {}).get("name", "Unknown")
            pass_cross = bool(kp.get("cross", False))
            pass_through = bool(kp.get("through_ball", False))
            pass_cutback = bool(kp.get("cut_back", False))
            pass_length = kp.get("length", np.nan)
        # possession dwell
        ts = parse_timestamp(e.get("timestamp"))
        poss_t0 = poss_start.get(e.get("possession"), np.nan)
        dwell = ts - poss_t0 if not (np.isnan(ts) or np.isnan(poss_t0)) else np.nan
        rows.append({
            "match_file": os.path.basename(path),
            "shot_id": e.get("id"),
            "x": loc[0], "y": loc[1], "y_abs": abs(loc[1] - GOAL_CENTER_Y),
            "distance": shot_distance(loc[0], loc[1]),
            "angle": shot_angle(loc[0], loc[1]),
            "body_part": body or "Unknown",
            "shot_type": stype or "Unknown",
            "technique": tech or "Unknown",
            "first_time": first_time,
            "under_pressure": bool(e.get("under_pressure", False)),
            "pass_height": pass_height,
            "pass_cross": pass_cross,
            "pass_through_ball": pass_through,
            "pass_cutback": pass_cutback,
            "pass_length": pass_length,
            "gk_dist": gk_dist,
            "gk_to_goal_dist": gk_to_goal,
            "nearest_def_dist": nearest_def,
            "n_def_3m": n3m,
            "n_def_in_triangle": ntri,
            "shot_seconds_in_possession": dwell,
            "statsbomb_xg": sb_xg,
            "outcome": outcome,
            "is_goal": int(outcome == "Goal"),
        })
    return rows


def load_dataset(folder: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(folder, "*.json")))
    rows = []
    for fp in files:
        try:
            rows.extend(extract_shots_from_file(fp))
        except Exception as ex:
            warnings.warn(f"Failed {fp}: {ex}")
    df = pd.DataFrame(rows)
    return df


# ----------- training -----------
def build_pipeline(model):
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(with_mean=True), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline([("pre", pre), ("clf", model)])


def evaluate(name, y_true, p):
    auc = roc_auc_score(y_true, p)
    ll = log_loss(y_true, np.clip(p, 1e-6, 1 - 1e-6))
    brier = brier_score_loss(y_true, p)
    print(f"  {name:24s}  AUC={auc:.3f}  LogLoss={ll:.3f}  Brier={brier:.4f}")
    return {"auc": auc, "log_loss": ll, "brier": brier}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sports data")
    ap.add_argument("--out", default="xg_artifacts")
    ap.add_argument("--exclude-penalties", action="store_true",
                    help="Drop penalties before training (they bias the intercept).")
    args = ap.parse_args()

    print(f"Loading shots from {args.data!r} ...")
    df = load_dataset(args.data)
    print(f"  rows: {len(df)}, goals: {df['is_goal'].sum()}, "
          f"goal rate: {df['is_goal'].mean():.3f}")
    if args.exclude_penalties:
        before = len(df)
        df = df[df["shot_type"] != "Penalty"].copy()
        print(f"  dropped {before - len(df)} penalties")

    # impute with column medians for numeric, "Unknown" already handled for cat
    for col in NUM_FEATURES:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    X = df[NUM_FEATURES + CAT_FEATURES].copy()
    y = df["is_goal"].astype(int).values

    # held-out test
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n=== Cross-validated train metrics (5-fold stratified) ===")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    metrics = {}
    fitted = {}
    for name, model in [
        ("logistic", LogisticRegression(max_iter=2000, C=1.0)),
        ("gbt", GradientBoostingClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.9, random_state=42)),
    ]:
        pipe = build_pipeline(model)
        cv_p = cross_val_predict(pipe, X_tr, y_tr, cv=skf, method="predict_proba")[:, 1]
        m_cv = evaluate(f"{name}-cv", y_tr, cv_p)
        pipe.fit(X_tr, y_tr)
        p_te = pipe.predict_proba(X_te)[:, 1]
        m_te = evaluate(f"{name}-test", y_te, p_te)
        metrics[name] = {"cv": m_cv, "test": m_te}
        fitted[name] = pipe

    # Compare to StatsBomb's xG on the test set (sanity benchmark)
    sb = df.loc[X_te.index, "statsbomb_xg"]
    mask = sb.notna()
    if mask.sum() > 0:
        print("\n=== StatsBomb xG benchmark on same test rows ===")
        evaluate("statsbomb_xg", y_te[mask.values], sb[mask].values)

    # save
    os.makedirs(args.out, exist_ok=True)
    joblib.dump(fitted["logistic"], os.path.join(args.out, "xg_logistic.pkl"))
    joblib.dump(fitted["gbt"], os.path.join(args.out, "xg_gbt.pkl"))
    df.to_csv(os.path.join(args.out, "shots_features.csv"), index=False)
    with open(os.path.join(args.out, "feature_spec.json"), "w") as f:
        json.dump({"num": NUM_FEATURES, "cat": CAT_FEATURES}, f, indent=2)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Print logistic coefficients (after the encoder) for interpretability
    pipe = fitted["logistic"]
    pre = pipe.named_steps["pre"]
    clf = pipe.named_steps["clf"]
    feat_names = list(NUM_FEATURES)
    ohe = pre.named_transformers_["cat"]
    feat_names += list(ohe.get_feature_names_out(CAT_FEATURES))
    coefs = clf.coef_[0]
    print("\n=== Logistic coefficients (sorted by |coef|) ===")
    order = np.argsort(-np.abs(coefs))
    for i in order[:25]:
        print(f"  {feat_names[i]:40s}  {coefs[i]:+.3f}")
    print(f"\n  intercept: {clf.intercept_[0]:+.3f}")
    print(f"\nSaved artifacts to {args.out}/")


if __name__ == "__main__":
    main()
