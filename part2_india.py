# ============================================================
# PART 2 - Crop yield prediction for Punjab and Haryana (Indian crops), with improvements over the paper
# Data : official district-wise yield statistics (India Data Portal)  +  real daily weather from NASA POWER
# Run  : python get_data.py india --file <downloaded csv>      then      python part2_india.py
# Run it twice: USE_LAG = True, then USE_LAG = False (weather-only version)
# ============================================================
import os
import glob
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor
from tensorflow import keras
from tensorflow.keras import layers
from districts import DISTRICTS, clean_district_name

USE_LAG = False     # True: models may use last years' yields.   False: weather only
TAG = "lag" if USE_LAG else "nolag"
os.makedirs("results/part2", exist_ok=True)
os.makedirs("data/india/weather_cache", exist_ok=True)

# ------------------------------------------------------------
# 1. LOAD AND CLEAN THE YIELD DATA   (Objective 1)
# ------------------------------------------------------------
df = pd.read_csv("data/india/crop_production.csv")
print("rows in file:", len(df))
df = df.rename(columns={"state_name": "state", "district_name": "district", "crop_name": "crop"})
df["state"] = df["state"].str.upper().str.strip()
df = df[df["state"].isin(["PUNJAB", "HARYANA"])]                  # the file may cover all of India - keep our two states
print("Punjab + Haryana rows:", len(df))
df["district"] = df["district"].map(clean_district_name)
df["crop"] = df["crop"].str.lower().str.replace(" ", "")
df["year"] = df["year"].astype(str).str[:4].astype(int)          # "2019-2020" -> 2019

df = df[(df["area"] > 0) & (df["production"] > 0)]                # remove missing / zero rows
# every crop should be measured in one unit (for example tonnes) - keep the most common one
df = df[df["production_unit"] == df.groupby("crop")["production_unit"].transform(lambda s: s.mode()[0])]
df = df[df["area_unit"] == df.groupby("crop")["area_unit"].transform(lambda s: s.mode()[0])]

# one row per district + crop + season + year, then yield = production / area
df = df.groupby(["state", "district", "crop", "season", "year"], as_index=False)[["area", "production"]].sum()
df["yield"] = df["production"] / df["area"]

# remove impossible values: a yield far from the crop's median (below 0.2x or above 5x) is a wrong-unit record
median = df.groupby("crop")["yield"].transform("median")
df = df[(df["yield"] >= 0.2 * median) & (df["yield"] <= 5 * median)]
# remove extreme values (lowest and highest 1% of each crop) - they are mostly recording errors
low = df.groupby("crop")["yield"].transform(lambda s: s.quantile(0.01))
high = df.groupby("crop")["yield"].transform(lambda s: s.quantile(0.99))
df = df[(df["yield"] >= low) & (df["yield"] <= high)]

# keep the 8 crops that have the most records
top_crops = df["crop"].value_counts().head(8).index
df = df[df["crop"].isin(top_crops)]
print("crops used:", list(top_crops))

# sort so that the previous years of the same field come one after another
df = df.sort_values(["state", "district", "crop", "season", "year"]).reset_index(drop=True)

# ------------------------------------------------------------
# 2. DOWNLOAD REAL WEATHER (NASA POWER) FOR EVERY DISTRICT   (Objective 1: second data source)
# daily weather -> monthly values of one crop year (June of the year ... May of the next year) = 12 steps
# ------------------------------------------------------------
weather_vars = ["T2M", "T2M_MAX", "T2M_MIN", "PRECTOTCORR", "RH2M", "ALLSKY_SFC_SW_DWN"]
# average temp, max temp, min temp, rainfall, humidity, solar radiation


def get_daily_weather(state, district):
    saved = glob.glob(f"data/india/weather_cache/{state}_{district.replace(' ', '_')}_*.csv")
    if saved:                                                       # already downloaded earlier
        return pd.read_csv(saved[0], index_col=0, parse_dates=True)
    lat, lon = DISTRICTS[state][district]
    print("  downloading weather for", state, district)
    params = {"parameters": ",".join(weather_vars), "community": "AG", "latitude": lat, "longitude": lon,
              "start": "19960101", "end": "20231231", "format": "JSON"}
    r = requests.get("https://power.larc.nasa.gov/api/temporal/daily/point", params=params, timeout=180)
    r.raise_for_status()
    w = pd.DataFrame(r.json()["properties"]["parameter"])
    w.index = pd.to_datetime(w.index, format="%Y%m%d")
    w = w.replace(-999, np.nan)                                     # -999 means "no data"
    w.to_csv(f"data/india/weather_cache/{state}_{district.replace(' ', '_')}_1996_2023.csv")
    return w


weather = {}                                                        # (state, district) -> {crop year: 12x6 array}
for state, district in sorted(set(zip(df["state"], df["district"]))):
    if district not in DISTRICTS.get(state, {}):
        print("  no coordinates for", state, district, "- skipped")
        continue
    daily = get_daily_weather(state, district).interpolate(limit_direction="both")
    monthly = daily.resample("MS").agg({"T2M": "mean", "T2M_MAX": "mean", "T2M_MIN": "mean",
                                        "PRECTOTCORR": "sum", "RH2M": "mean", "ALLSKY_SFC_SW_DWN": "mean"})
    crop_year = monthly.index.year - (monthly.index.month < 6)      # January-May belong to the previous crop year
    weather[(state, district)] = {int(cy): g[weather_vars].values
                                  for cy, g in monthly.groupby(crop_year) if len(g) == 12}

# attach the 12x6 weather array to every yield row
seqs, keep = [], []
for i, row in enumerate(df.itertuples()):
    w = weather.get((row.state, row.district), {}).get(row.year)
    if w is not None:
        seqs.append(w)
        keep.append(i)
df = df.iloc[keep].reset_index(drop=True)
seq_all = np.array(seqs)                                            # shape (rows, 12 months, 6 variables)
print("rows with yield AND weather:", len(df), "| weather array:", seq_all.shape)
print(df.groupby(["crop", "state"]).size().unstack())

# ------------------------------------------------------------
# 3. CROP-SPECIFIC FEATURES   (Objective 2)
# ------------------------------------------------------------
# months of the growing season of each crop, counted from June = 0 ... May = 11
season_months = {"rice": (0, 4), "wheat": (5, 10), "maize": (0, 3), "cotton(lint)": (0, 5),
                 "sugarcane": (0, 11), "rapeseed&mustard": (5, 9), "barley": (5, 9),
                 "gram": (5, 9), "moong(greengram)": (1, 4), "arhar/tur": (0, 8)}
season_features = []
for crop, s in zip(df["crop"], seq_all):
    a, b = season_months.get(crop, (0, 11))
    x = s[a:b + 1]                                                  # only the months in which this crop grows
    season_features.append([x[:, 0].mean(), x[:, 1].mean(), x[:, 2].mean(),
                            x[:, 3].sum(), x[:, 4].mean(), x[:, 5].mean()])
season_features = np.array(season_features)   # mean temp, mean max temp, mean min temp, total rain, humidity, radiation

# region-specific features: coordinates of the district
lat = np.array([DISTRICTS[s][d][0] for s, d in zip(df["state"], df["district"])])
lon = np.array([DISTRICTS[s][d][1] for s, d in zip(df["state"], df["district"])])
crop_dummies = pd.get_dummies(df["crop"]).values.astype(float)      # crop type as 0/1 columns

# yield history: yield of the previous year, and the average of the previous 3 years (same district + crop + season)
df["log_yield"] = np.log(df["yield"])
history = df.groupby(["state", "district", "crop", "season"])["log_yield"]
df["lag1"] = history.shift(1)
df["lag3"] = history.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())

# ------------------------------------------------------------
# 4. MODELS   (Objective 3)
# ------------------------------------------------------------
early_stop = keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)


def train(model, inputs, y, loss="mse"):
    model.compile(optimizer="adam", loss=loss)
    model.fit(inputs, y, epochs=100, batch_size=64, validation_split=0.15, callbacks=[early_stop], verbose=0)
    return model


def cnn_dnn_model(n_tab):
    """the paper's model: CNN for the weather curve + dense layer for the other features"""
    w_in = layers.Input(shape=(12, 6))
    x = layers.Conv1D(32, 3, activation="relu")(w_in)
    x = layers.Conv1D(64, 3, activation="relu")(x)
    x = layers.Flatten()(x)
    t_in = layers.Input(shape=(n_tab,))
    t = layers.Dense(64, activation="relu")(t_in)
    h = layers.Dense(64, activation="relu")(layers.concatenate([x, t]))
    return keras.Model([w_in, t_in], layers.Dense(1)(h))


def cnn_bilstm_model(n_tab):
    """our improved model: CNN + bidirectional LSTM (reads the season forwards and backwards)"""
    w_in = layers.Input(shape=(12, 6))
    x = layers.Conv1D(32, 3, padding="same", activation="relu")(w_in)
    x = layers.Bidirectional(layers.LSTM(32))(x)
    t_in = layers.Input(shape=(n_tab,))
    t = layers.Dense(64, activation="relu")(t_in)
    h = layers.Dense(64, activation="relu")(layers.concatenate([x, t]))
    h = layers.Dropout(0.2)(h)
    return keras.Model([w_in, t_in], layers.Dense(1)(h))


def run_experiment(train_mask, test_mask):
    """train on the rows in train_mask, return the predicted log-yield of the rows in test_mask for every model"""
    # --- baseline = what we expect for this district and crop WITHOUT looking at the weather ---
    train_rows = df[train_mask]
    district_crop_mean = train_rows.groupby(["district", "crop"])["log_yield"].mean().to_dict()
    crop_mean = train_rows.groupby("crop")["log_yield"].mean()
    dc = pd.Series([district_crop_mean.get((d, c), np.nan) for d, c in zip(df["district"], df["crop"])])
    base = df["lag3"].fillna(dc) if USE_LAG else dc                 # recent yields (if allowed) else long-term mean
    base = base.fillna(df["crop"].map(crop_mean)).fillna(train_rows["log_yield"].mean()).values   # last fallback: overall mean

    # --- the models learn only the DIFFERENCE between the real yield and the baseline (the "anomaly") ---
    y = df["log_yield"].values - base

    # --- input table, scaled with the training rows only ---
    tab = np.column_stack([season_features, df["year"], lat, lon, np.log(df["area"]), base, crop_dummies])
    if USE_LAG:
        tab = np.column_stack([tab, df["lag1"].fillna(pd.Series(base)).values])
    tab = StandardScaler().fit(tab[train_mask]).transform(tab)
    m, s = seq_all[train_mask].mean(axis=(0, 1)), seq_all[train_mask].std(axis=(0, 1))
    seq = (seq_all - m) / s

    # shuffle the training rows (Keras takes its validation part from the end of the data)
    order = np.random.RandomState(0).permutation(train_mask.sum())
    seq_tr, tab_tr, y_tr = seq[train_mask][order], tab[train_mask][order], y[train_mask][order]
    seq_te, tab_te = seq[test_mask], tab[test_mask]

    anomalies = {"Naive baseline": np.zeros(test_mask.sum())}       # naive = "no change from the baseline"

    xgb = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8)
    xgb.fit(np.hstack([seq_tr.reshape(len(seq_tr), -1), tab_tr]), y_tr)
    anomalies["XGBoost"] = xgb.predict(np.hstack([seq_te.reshape(len(seq_te), -1), tab_te]))

    paper = train(cnn_dnn_model(tab_tr.shape[1]), [seq_tr, tab_tr], y_tr)
    anomalies["CNN-DNN (paper)"] = paper.predict([seq_te, tab_te], verbose=0).ravel()

    # improved model: 3 CNN-BiLSTM networks with different random starts are averaged, then averaged with XGBoost
    lstm_preds = []
    for seed in range(3):
        keras.utils.set_random_seed(seed)
        net = train(cnn_bilstm_model(tab_tr.shape[1]), [seq_tr, tab_tr], y_tr, loss=keras.losses.Huber())  # Huber: less sensitive to outliers
        lstm_preds.append(net.predict([seq_te, tab_te], verbose=0).ravel())
    anomalies["CNN-BiLSTM (3 seeds)"] = np.mean(lstm_preds, axis=0)
    anomalies["Improved (CNN-BiLSTM + XGBoost)"] = 0.5 * anomalies["CNN-BiLSTM (3 seeds)"] + 0.5 * anomalies["XGBoost"]

    return {name: base[test_mask] + a for name, a in anomalies.items()}   # prediction = baseline + predicted anomaly


crop_mean_all = df.groupby("crop")["log_yield"].transform("mean").values   # only used to put every crop on the same scale
crop_std_all = df.groupby("crop")["log_yield"].transform("std").values


def scores(true_log, pred_log, mask):
    """R2 after removing the average difference between crops (so it measures what the weather explains),
    RMSE on log-yield, MAPE on the real yield"""
    z_true = (true_log - crop_mean_all[mask]) / crop_std_all[mask]
    z_pred = (pred_log - crop_mean_all[mask]) / crop_std_all[mask]
    rmse = np.sqrt(mean_squared_error(true_log, pred_log))
    mape = np.mean(np.abs(np.exp(pred_log) - np.exp(true_log)) / np.exp(true_log)) * 100
    return r2_score(z_true, z_pred), rmse, mape


# ------------------------------------------------------------
# 5. EXPERIMENTS   (Objective 4)
# ------------------------------------------------------------
rows = []
print("\nSETTING:", "with previous-year yields" if USE_LAG else "weather only")

# (a) time test: train on the older years, test on the newest years
train_mask = (df["year"] <= 2018).values
test_mask = (df["year"] >= 2019).values
preds = run_experiment(train_mask, test_mask)
true = df["log_yield"].values[test_mask]
print(f"\nTIME TEST: train {train_mask.sum()} rows (<=2018), test {test_mask.sum()} rows (>=2019)")
for name, p in preds.items():
    r2, rmse, mape = scores(true, p, test_mask)
    rows.append({"experiment": "time test", "model": name, "R2": r2, "RMSE": rmse, "MAPE_%": mape})
    print(f"  {name:34s} R2={r2:6.3f}  RMSE={rmse:.3f}  MAPE={mape:5.1f}%")

# R2 of every crop
crops_test = df["crop"].values[test_mask]
per_crop = pd.DataFrame({name: {c: r2_score(true[crops_test == c], preds[name][crops_test == c]) for c in sorted(set(crops_test))}
                         for name in ["Naive baseline", "CNN-DNN (paper)", "Improved (CNN-BiLSTM + XGBoost)"]})
print("\nR2 per crop:\n", per_crop.round(3).to_string())
per_crop.to_csv(f"results/part2/per_crop_{TAG}.csv")

# (b) cross-region test: learn in one state, predict the other state
for a, b in [("PUNJAB", "HARYANA"), ("HARYANA", "PUNJAB")]:
    train_mask_c = (df["state"] == a).values
    test_mask_c = ((df["state"] == b) & df["crop"].isin(df["crop"][train_mask_c])).values   # crops seen in training
    preds_cross = run_experiment(train_mask_c, test_mask_c)
    true_cross = df["log_yield"].values[test_mask_c]
    print(f"\nCROSS-REGION: train {a} -> test {b}")
    for name, p in preds_cross.items():
        r2, rmse, mape = scores(true_cross, p, test_mask_c)
        rows.append({"experiment": f"{a} -> {b}", "model": name, "R2": r2, "RMSE": rmse, "MAPE_%": mape})
        print(f"  {name:34s} R2={r2:6.3f}  RMSE={rmse:.3f}  MAPE={mape:5.1f}%")

results = pd.DataFrame(rows)
results.to_csv(f"results/part2/results_{TAG}.csv", index=False)

# ------------------------------------------------------------
# 6. PLOTS
# ------------------------------------------------------------
t = results[results["experiment"] == "time test"]
plt.figure(figsize=(8, 4))
plt.bar(t["model"], t["R2"], color="seagreen")
plt.xticks(rotation=45, ha="right")
plt.ylabel("R2 within crops (higher is better)")
plt.title("Time test: " + TAG)
plt.savefig(f"results/part2/model_comparison_{TAG}.png", dpi=150, bbox_inches="tight")

plt.figure(figsize=(5, 5))
plt.scatter(np.exp(true), np.exp(preds["Improved (CNN-BiLSTM + XGBoost)"]), s=6, alpha=0.4)
plt.xscale("log"); plt.yscale("log")
plt.xlabel("Actual yield"); plt.ylabel("Predicted yield"); plt.title("Improved model: predicted vs actual")
plt.savefig(f"results/part2/predicted_vs_actual_{TAG}.png", dpi=150, bbox_inches="tight")
print("\nAll results saved in results/part2/")
