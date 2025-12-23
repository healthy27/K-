import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor

# =========================
# 설정
# =========================
K = 20
SEED = 42

# =========================
# 데이터 로드
# =========================
train = pd.read_csv("train.csv")
test_index = pd.read_csv("test.csv")
sample_sub = pd.read_csv("sample_submission.csv")

# =========================
# Feature 함수 (17점짜리 그대로)
# =========================
def make_features(df):
    df = df.sort_values("time_seconds")
    last = df.tail(K)
    last_event = last.iloc[-1]

    return pd.Series({
        "mean_start_x": last["start_x"].mean(),
        "mean_start_y": last["start_y"].mean(),
        "last_start_x": last_event["start_x"],
        "last_start_y": last_event["start_y"],
        "mean_time": last["time_seconds"].mean(),
        "n_events": len(last)
    })

# =========================
# Train feature 생성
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

features = [
    "mean_start_x", "mean_start_y",
    "last_start_x", "last_start_y",
    "mean_time", "n_events"
]

X_feat = data[features]
y_x = data["end_x"]
y_y = data["end_y"]

# =========================
# 스케일링 (MLP 필수)
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_feat)

# =========================
# Train / Valid 분리
# =========================
X_tr, X_val, y_tr_x, y_val_x = train_test_split(
    X_scaled, y_x, test_size=0.2, random_state=SEED
)

_, _, y_tr_y, y_val_y = train_test_split(
    X_scaled, y_y, test_size=0.2, random_state=SEED
)

# =========================
# MLP 모델 정의
# =========================
mlp_x = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    max_iter=500,
    random_state=SEED
)

mlp_y = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    max_iter=500,
    random_state=SEED
)

# =========================
# 학습
# =========================
mlp_x.fit(X_tr, y_tr_x)
mlp_y.fit(X_tr, y_tr_y)

# =========================
# Train 예측 (시각화용)
# =========================
train_pred_x = mlp_x.predict(X_scaled)
train_pred_y = mlp_y.predict(X_scaled)

# =========================
# Test feature 생성
# =========================
test_rows = []

for _, row in test_index.iterrows():
    df_ep = pd.read_csv(row["path"])
    feat = make_features(df_ep)
    feat["game_episode"] = row["game_episode"]
    test_rows.append(feat)

X_test = pd.DataFrame(test_rows)
X_test_feat = X_test[features]
X_test_scaled = scaler.transform(X_test_feat)

# =========================
# Test 예측 + submission
# =========================
test_pred_x = mlp_x.predict(X_test_scaled)
test_pred_y = mlp_y.predict(X_test_scaled)

sub = sample_sub.copy()
sub["end_x"] = test_pred_x
sub["end_y"] = test_pred_y
sub.to_csv("submission_mlp.csv", index=False)

print("✅ submission_mlp.csv 생성 완료")

# =====================================================
# ===================== 시각화 =========================
# =====================================================

# --------- 실제 vs 예측 위치 ---------
plt.figure(figsize=(7, 5))
plt.scatter(data["end_x"], data["end_y"], alpha=0.4, label="Actual", color="blue")
plt.scatter(train_pred_x, train_pred_y, alpha=0.4, label="Predicted (MLP)", color="red")
plt.xlabel("X")
plt.ylabel("Y")
plt.title("MLP: Actual vs Predicted End Positions")
plt.legend()
plt.show()
