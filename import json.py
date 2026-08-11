import json
import pandas as pd
import math
from sklearn.linear_model import LogisticRegression

# -------------------------
# LOAD FILES
# -------------------------
with open("15946.json", "r", encoding="utf-8") as f:
    events = json.load(f)

with open("3788741.json", "r", encoding="utf-8") as f:
    frames = json.load(f)

events_df = pd.json_normalize(events)
frames_df = pd.json_normalize(frames)

# -------------------------
# KEEP ONLY SHOTS
# -------------------------
shots = events_df[events_df["type.name"] == "Shot"].copy()

# merge events.id with frames.event_uuid
shots = shots.merge(frames_df, left_on="id", right_on="event_uuid", how="left")

# -------------------------
# TARGET VARIABLE
# -------------------------
shots["goal"] = (shots["shot.outcome.name"] == "Goal").astype(int)

# -------------------------
# BASIC GEOMETRY FEATURES
# StatsBomb pitch: 120 x 80
# Goal center = (120, 40)
# Posts approx at y = 36 and y = 44
# -------------------------
GOAL_X = 120
GOAL_CENTER_Y = 40
LEFT_POST_Y = 36
RIGHT_POST_Y = 44

def shot_distance(loc):
    if not isinstance(loc, list) or len(loc) < 2:
        return None
    x, y = loc[0], loc[1]
    return math.sqrt((GOAL_X - x)**2 + (GOAL_CENTER_Y - y)**2)

def shot_angle(loc):
    if not isinstance(loc, list) or len(loc) < 2:
        return None
    x, y = loc[0], loc[1]

    a = math.hypot(GOAL_X - x, LEFT_POST_Y - y)
    b = math.hypot(GOAL_X - x, RIGHT_POST_Y - y)
    c = RIGHT_POST_Y - LEFT_POST_Y

    denom = 2 * a * b
    if denom == 0:
        return 0

    cos_theta = (a*a + b*b - c*c) / denom
    cos_theta = max(-1, min(1, cos_theta))
    return math.acos(cos_theta)

shots["distance"] = shots["location"].apply(shot_distance)
shots["angle"] = shots["location"].apply(shot_angle)

# -------------------------
# SIMPLE CONTEXT FEATURES
# -------------------------
shots["header"] = (shots["shot.body_part.name"] == "Head").astype(int)
shots["open_play"] = (shots["shot.type.name"] == "Open Play").astype(int)

# -------------------------
# 360 FEATURES
# -------------------------
def euclid(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

def freeze_features(row):
    ff = row.get("freeze_frame", None)

    if not isinstance(ff, list):
        return pd.Series({
            "nearest_defender_dist": None,
            "num_defenders_3m": None,
            "goalkeeper_dist": None
        })

    actor_loc = None
    defenders = []
    keeper_loc = None

    for p in ff:
        loc = p.get("location", None)
        if not loc or len(loc) < 2:
            continue

        if p.get("actor", False):
            actor_loc = loc

        if p.get("keeper", False):
            keeper_loc = loc

        if (p.get("teammate", None) is False) and (not p.get("keeper", False)):
            defenders.append(loc)

    if actor_loc is None:
        return pd.Series({
            "nearest_defender_dist": None,
            "num_defenders_3m": None,
            "goalkeeper_dist": None
        })

    if defenders:
        dists = [euclid(actor_loc, d) for d in defenders]
        nearest_def = min(dists)
        num_def_3m = sum(d <= 3 for d in dists)
    else:
        nearest_def = None
        num_def_3m = 0

    gk_dist = euclid(actor_loc, keeper_loc) if keeper_loc else None

    return pd.Series({
        "nearest_defender_dist": nearest_def,
        "num_defenders_3m": num_def_3m,
        "goalkeeper_dist": gk_dist
    })

shots[["nearest_defender_dist", "num_defenders_3m", "goalkeeper_dist"]] = shots.apply(freeze_features, axis=1)

# -------------------------
# SELECT MODEL COLUMNS
# -------------------------
model_cols = [
    "distance",
    "angle",
    "header",
    "open_play",
    "nearest_defender_dist",
    "num_defenders_3m",
    "goalkeeper_dist"
]

model_data = shots[model_cols + ["goal"]].dropna().copy()

X = model_data[model_cols]
y = model_data["goal"]

# -------------------------
# TRAIN LOGISTIC MODEL
# -------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

print("Intercept:")
print(model.intercept_)

print("\nWeights:")
for name, coef in zip(model_cols, model.coef_[0]):
    print(f"{name}: {coef:.4f}")

# -------------------------
# PREDICT xG
# -------------------------
model_data["xG"] = model.predict_proba(X)[:, 1]

print("\nSample xG values:")
print(model_data.head())