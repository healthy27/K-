import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split

# =========================
# 설정
# =========================
K = 20
SEED = 42
FIELD_X = 105

# =========================
# 데이터 로드
# =========================
train = pd.read_csv("train.csv")
test_index = pd.read_csv("test.csv")
sample_sub = pd.read_csv("sample_submission.csv")

# =========================
# Feature Engineering (최종)
# =========================
def make_features(df):
    df = df.sort_values("time_seconds")

    # -------------------------
    # 🔥 공격 방향 정규화
    # -------------------------
    if "is_home" in df.columns:
        is_home = df["is_home"].iloc[-1]
        if is_home == 0:
            df = df.copy()
            df["start_x"] = FIELD_X - df["start_x"]
            df["end_x"] = FIELD_X - df["end_x"]

    last = df.tail(K)
    last_event = last.iloc[-1]

    # 이동 방향 (마지막 2 step)
    if len(last) >= 2:
        prev_event = last.iloc[-2]
        dx = last_event["start_x"] - prev_event["start_x"]
        dy = last_event["start_y"] - prev_event["start_y"]
        dist = np.sqrt(dx**2 + dy**2)
    else:
        dx, dy, dist = 0.0, 0.0, 0.0

    return pd.Series({
        # 위치 정보
        "mean_start_x": last["start_x"].mean(),
        "mean_start_y": last["start_y"].mean(),
        "last_start_x": last_event["start_x"],
        "last_start_y": last_event["start_y"],

        # 시간 / 길이
        "mean_time": last["time_seconds"].mean(),
        "n_events": len(last),

        # 방향성 (핵심)
        "last_dx": dx,
        "last_dy": dy,
        "last_dist": dist
    })

# =========================
# Train Feature 생성
# =========================
X = (
    train
    .groupby("game_episode")
    .apply(make_features)
    .reset_index()
)

y = (
    train
    .groupby("game_episode")
    .tail(1)[["game_episode", "end_x", "end_y"]]
)

data = X.merge(y, on="game_episode")

feature_cols = [
    "mean_start_x", "mean_start_y",
    "last_start_x", "last_start_y",
    "mean_time", "n_events",
    "last_dx", "last_dy", "last_dist"
]

X_feat = data[feature_cols]
y_x = data["end_x"]
y_y = data["end_y"]

# =========================
# Train / Valid split
# =========================
X_tr, X_val, y_tr_x, y_val_x = train_test_split(
    X_feat, y_x, test_size=0.2, random_state=SEED
)

_, _, y_tr_y, y_val_y = train_test_split(
    X_feat, y_y, test_size=0.2, random_state=SEED
)

# =========================
# LightGBM 모델
# =========================
model_x = LGBMRegressor(
    n_estimators=600,
    learning_rate=0.05,
    num_leaves=64,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=SEED
)

model_y = LGBMRegressor(
    n_estimators=600,
    learning_rate=0.05,
    num_leaves=64,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=SEED
)

print("end_x 모델 학습")
model_x.fit(X_tr, y_tr_x)

print("end_y 모델 학습")
model_y.fit(X_tr, y_tr_y)

# =========================
# Test Feature 생성
# =========================
test_rows = []

for _, row in test_index.iterrows():
    df_ep = pd.read_csv(row["path"])
    feat = make_features(df_ep)
    feat["game_episode"] = row["game_episode"]
    test_rows.append(feat)

X_test = pd.DataFrame(test_rows)
X_test_feat = X_test[feature_cols]

# =========================
# 예측 + Submission
# =========================
test_pred_x = model_x.predict(X_test_feat)
test_pred_y = model_y.predict(X_test_feat)

sub = sample_sub.copy()
sub["end_x"] = test_pred_x
sub["end_y"] = test_pred_y

sub.to_csv("submission_final_15pt.csv", index=False)
print("✅ submission_final_15pt.csv 생성 완료")
