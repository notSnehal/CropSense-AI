# ============================================================
# PART 1 - Replicating the paper on soybean yield prediction
# Paper: Oikonomidis, Catal & Kassahun (2022), "Hybrid Deep Learning-based Models for Crop Yield Prediction"
# Models: XGBoost, DNN, CNN-DNN, CNN-LSTM, CNN-XGBoost   |  Metrics: RMSE, MSE, MAE, R2
# Run:  python get_data.py soybean     then     python part1_soybean.py
# ============================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
from tensorflow import keras
from tensorflow.keras import layers

os.makedirs("results/part1", exist_ok=True)
keras.utils.set_random_seed(42)

# ------------------------------------------------------------
# 1. LOAD AND CLEAN THE DATA   (Objective 1)
# ------------------------------------------------------------
df = pd.read_csv("data/soybean/khaki_multi_crop_yield.csv")
print("rows in file:", len(df))

# the file also has corn and wheat yields - they must not be used as inputs, so drop them
other_yields = [c for c in df.columns if c.endswith("yield") and c != "soybean_yield"]
df = df.drop(columns=other_yields)
df = df.dropna(subset=["soybean_yield"])          # keep only counties that have soybean yield
df = df[df["soybean_yield"] > 0]
df = df.fillna(df.median(numeric_only=True))      # fill the few missing input values with the median
print("rows with soybean yield:", len(df))

# weather columns are named W_1_1 ... W_6_52  (6 weather variables x 52 weeks)
weather_cols = [f"W_{v}_{w}" for v in range(1, 7) for w in range(1, 53)]
weather = np.stack([df[[f"W_{v}_{w}" for w in range(1, 53)]].values for v in range(1, 7)], axis=2)
print("weather array (rows, weeks, variables):", weather.shape)

# everything else that is a number (soil, practices, year, latitude, longitude) = static features
static = df.drop(columns=weather_cols + ["loc_ID", "soybean_yield"]).select_dtypes("number")
print("static features:", static.shape[1])
y = df["soybean_yield"].values

# ------------------------------------------------------------
# 2. TRAIN / TEST SPLIT AND SCALING
# ------------------------------------------------------------
idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42)

# scale using the TRAINING data only (so the test data stays unseen)
w_mean = weather[idx_train].mean(axis=(0, 1))
w_std = weather[idx_train].std(axis=(0, 1))
weather = (weather - w_mean) / w_std
static = StandardScaler().fit(static.values[idx_train]).transform(static.values)
y_mean, y_std = y[idx_train].mean(), y[idx_train].std()
y_scaled = (y - y_mean) / y_std                   # same style as the paper: standardised yield

w_train, w_test = weather[idx_train], weather[idx_test]
s_train, s_test = static[idx_train], static[idx_test]
y_train, y_test = y_scaled[idx_train], y_scaled[idx_test]

# models that need ONE flat table get weather + static side by side
flat_train = np.hstack([w_train.reshape(len(w_train), -1), s_train])
flat_test = np.hstack([w_test.reshape(len(w_test), -1), s_test])

early_stop = keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True)   # stop when validation error stops improving
lower_lr = keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=6)                  # halve the learning rate when stuck
results = []


def block(x, units):
    """one dense block: Dense -> BatchNormalization -> ReLU -> Dropout (BatchNormalization keeps training stable)"""
    x = layers.Dense(units)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return layers.Dropout(0.2)(x)


def conv_block(x, filters):
    """one CNN block: Conv1D -> BatchNormalization -> ReLU -> MaxPooling"""
    x = layers.Conv1D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return layers.MaxPooling1D(2)(x)


def train(model, inputs):
    """compile and train a Keras model on the training data"""
    model.compile(optimizer="adam", loss="mse")
    model.fit(inputs, y_train, epochs=150, batch_size=128, validation_split=0.15, callbacks=[early_stop, lower_lr], verbose=0)
    return model


def evaluate(name, pred):
    """same four metrics as the paper"""
    mse = mean_squared_error(y_test, pred)
    results.append({"Model": name, "RMSE": np.sqrt(mse), "MSE": mse,
                    "MAE": mean_absolute_error(y_test, pred), "R2": r2_score(y_test, pred),
                    "RMSE_bu_per_acre": np.sqrt(mse) * y_std})
    print(f"{name:12s} RMSE={np.sqrt(mse):.4f}  R2={r2_score(y_test, pred):.4f}")


# ------------------------------------------------------------
# 3. MODELS   (Objective 3)
# ------------------------------------------------------------
# --- 3a. XGBoost (baseline) ---
xgb = XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.7)
xgb.fit(flat_train, y_train)
evaluate("XGBoost", xgb.predict(flat_test))

# --- 3b. DNN: plain fully connected network on the flat table ---
dnn_in = layers.Input(shape=(flat_train.shape[1],))
x = block(block(block(block(dnn_in, 512), 256), 128), 64)
dnn = keras.Model(dnn_in, layers.Dense(1)(x))
train(dnn, flat_train)
evaluate("DNN", dnn.predict(flat_test, verbose=0).ravel())

# --- 3c. CNN-DNN (the paper's best model) ---
# the CNN reads the 52-week weather curves, a dense layer reads the soil/other data, then both are joined
weather_in = layers.Input(shape=(52, 6))
x = conv_block(conv_block(conv_block(weather_in, 32), 64), 128)
x = layers.Flatten()(x)
static_in = layers.Input(shape=(s_train.shape[1],))
s = block(static_in, 128)
h = block(layers.concatenate([x, s]), 256)
h = layers.Dense(64, activation="relu", name="features")(h)
cnn_dnn = keras.Model([weather_in, static_in], layers.Dense(1)(h))
train(cnn_dnn, [w_train, s_train])
cnn_pred = cnn_dnn.predict([w_test, s_test], verbose=0).ravel()
evaluate("CNN-DNN", cnn_pred)

# --- 3d. CNN-LSTM: the LSTM reads the sequence produced by the CNN ---
weather_in_2 = layers.Input(shape=(52, 6))
x = conv_block(conv_block(weather_in_2, 32), 64)
x = layers.LSTM(64)(x)
static_in_2 = layers.Input(shape=(s_train.shape[1],))
s = block(static_in_2, 64)
h = block(layers.concatenate([x, s]), 64)
cnn_lstm = keras.Model([weather_in_2, static_in_2], layers.Dense(1)(h))
train(cnn_lstm, [w_train, s_train])
evaluate("CNN-LSTM", cnn_lstm.predict([w_test, s_test], verbose=0).ravel())

# --- 3e. CNN-XGBoost: use the trained CNN-DNN as a feature extractor, XGBoost makes the prediction ---
extractor = keras.Model(cnn_dnn.input, cnn_dnn.get_layer("features").output)
f_train = extractor.predict([w_train, s_train], verbose=0)
f_test = extractor.predict([w_test, s_test], verbose=0)
cnn_xgb = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8)
cnn_xgb.fit(f_train, y_train)
evaluate("CNN-XGBoost", cnn_xgb.predict(f_test))

# ------------------------------------------------------------
# 4. RESULTS TABLE AND PLOTS
# ------------------------------------------------------------
table = pd.DataFrame(results).sort_values("RMSE")
table.to_csv("results/part1/model_comparison.csv", index=False)
print("\n", table.round(4).to_string(index=False))
print("\nPaper reported for CNN-DNN: RMSE 0.266, MSE 0.071, MAE 0.199, R2 0.87")

plt.figure(figsize=(7, 4))
plt.bar(table["Model"], table["RMSE"], color="seagreen")
plt.ylabel("RMSE (lower is better)")
plt.title("Soybean yield: model comparison")
plt.savefig("results/part1/model_comparison.png", dpi=150, bbox_inches="tight")

plt.figure(figsize=(5, 5))
plt.scatter(y_test * y_std + y_mean, cnn_pred * y_std + y_mean, s=5, alpha=0.4)
lim = [y.min(), y.max()]
plt.plot(lim, lim, "r--")
plt.xlabel("Actual yield (bu/acre)")
plt.ylabel("Predicted yield (bu/acre)")
plt.title("CNN-DNN: predicted vs actual")
plt.savefig("results/part1/cnn_dnn_predicted_vs_actual.png", dpi=150, bbox_inches="tight")

# ------------------------------------------------------------
# 5. FEATURE ENGINEERING STUDY   (Objective 2)
# compare XGBoost on: all features / PCA (keep 95% variance) / the 100 best features (F-test)
# ------------------------------------------------------------
fe_rows = []
pca = PCA(n_components=0.95).fit(flat_train)
best100 = SelectKBest(f_regression, k=100).fit(flat_train, y_train)
versions = {"all features": (flat_train, flat_test),
            f"PCA ({pca.n_components_} components)": (pca.transform(flat_train), pca.transform(flat_test)),
            "top 100 features": (best100.transform(flat_train), best100.transform(flat_test))}
for name, (a, b) in versions.items():
    m = XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.7)
    m.fit(a, y_train)
    p = m.predict(b)
    fe_rows.append({"features": name, "RMSE": np.sqrt(mean_squared_error(y_test, p)), "R2": r2_score(y_test, p)})
fe = pd.DataFrame(fe_rows)
fe.to_csv("results/part1/feature_engineering_study.csv", index=False)
print("\nFeature engineering study (XGBoost):\n", fe.round(4).to_string(index=False))