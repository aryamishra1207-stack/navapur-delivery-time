import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

# 1. OPEN the files
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
d = pd.concat([train, test], ignore_index=True)
n = len(train)
y = train["delivery_minutes"].values.astype(float)

# 2. FIX the times (three writing styles)
s = d["order_time"].astype(str)
utc = s.str.endswith("Z")
dmy = s.str.match(r"\d\d-")
t = pd.to_datetime(s.where(dmy), format="%d-%m-%Y %H:%M")
t = t.fillna(pd.to_datetime(s.where(~dmy & ~utc), format="%Y-%m-%d %H:%M:%S"))
t[utc] = pd.to_datetime(s[utc], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)

d["source"] = np.where(utc, 2, np.where(dmy, 1, 0))   # which writing style
d["h"] = t.dt.hour + t.dt.minute / 60
d["weekday"] = t.dt.dayofweek
d["day"] = (t.dt.normalize() - pd.Timestamp("2026-10-01")).dt.days

# 3. MAKE words match
d["veh"] = d["rider_vehicle"].str.lower().map({
    "motorcycle": 0, "bike": 0, "scooty": 1, "scooter": 1,
    "electric_scooter": 2, "ev": 2, "e-scooter": 2, "bicycle": 3, "cycle": 3})
d["cuisine_no"] = d["cuisine"].astype("category").cat.codes
d["pay_no"] = d["payment_method"].str.lower().replace(
    {"cash": "cod", "cash_on_delivery": "cod"}).astype("category").cat.codes

# 4. MAP in km
d["rx"] = (d["restaurant_lon"] - 75.04) * 106.6
d["ry"] = (d["restaurant_lat"] - 16.52) * 111
d["dx"] = (d["drop_lon"] - 75.04) * 106.6
d["dy"] = (d["drop_lat"] - 16.52) * 111
d["dist"] = np.hypot(d.rx - d.dx, d.ry - d.dy)

# 5. RIVER and 3 BRIDGES (position found by searching the training data)
angle = 2.73972
curve = [-0.50111, 0.18527, -0.18995, -0.49670, 0.00144, -0.00189]
bridges = [(1.856, 9.715), (0.885, 0.699), (-0.398, -9.046)]

def side(x, y_):
    u = x * np.cos(angle) + y_ * np.sin(angle)
    w = np.clip((-x * np.sin(angle) + y_ * np.cos(angle)) / 5, -2.2, 2.2)
    return u > sum(c * w**i for i, c in enumerate(curve))

d["cross"] = (side(d.rx, d.ry) ^ side(d.dx, d.dy)).astype(int)
via = np.min([np.hypot(d.rx - bx, d.ry - by) + np.hypot(d.dx - bx, d.dy - by)
              for bx, by in bridges], axis=0)
d["route"] = np.where(d.cross == 1, via, d.dist)     # road through a bridge

# 6. LEARN each vehicle's speed and each hour's traffic
h = t.dt.hour.values
v = d["veh"].values.astype(int)
items = np.minimum(d["items_count"].values, 7)
fixed_part = np.c_[np.eye(3)[d.source], np.eye(8)[items][:, 1:],
                   np.eye(d.cuisine_no.max() + 1)[d.cuisine_no][:, 1:]]
M = fixed_part[:n]
traffic, pace = np.ones(24), np.full(4, 4.0)
route = d["route"].values[:n]
for _ in range(20):
    travel = traffic[h[:n]] * pace[v[:n]] * route
    coef = np.linalg.lstsq(M, y - travel, rcond=None)[0]
    left = y - M @ coef
    weight = 1 / np.maximum(1, np.abs(left - travel) / 6)   # trust strange orders less
    for i in range(4):
        m = v[:n] == i
        g = traffic[h[:n][m]] * route[m]
        pace[i] = (weight[m] * g * left[m]).sum() / (weight[m] * g * g).sum()
    for i in range(24):
        m = h[:n] == i
        g = pace[v[:n][m]] * route[m]
        traffic[i] = (weight[m] * g * left[m]).sum() / (weight[m] * g * g).sum()
    pace *= traffic.mean()
    traffic /= traffic.mean()
d["travel_guess"] = traffic[h] * pace[v] * d["route"]

# 6b. BUSY KITCHEN: find restaurants (dots very close together), count earlier orders
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

xy = d[["rx", "ry"]].values
rest = np.zeros(len(d), int)
found = 0
for idx in d.groupby(["cuisine", "restaurant_rating"]).indices.values():
    pairs = cKDTree(xy[idx]).query_pairs(0.015, output_type="ndarray")   # within 15 m
    links = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(idx), len(idx)))
    count, label = connected_components(links, directed=False)
    rest[idx] = found + label
    found += count

minute = t.values.astype("datetime64[s]").astype(np.int64) / 60
windows = [5, 10, 15, 20, 30, 45, 60]
queue_names = [f"q{w}" for w in windows] + ["qitems", "gap"]
q = {name: np.zeros(len(d)) for name in queue_names}
for idx in pd.Series(rest).groupby(rest).indices.values():
    idx = idx[np.argsort(minute[idx], kind="stable")]
    m = minute[idx]
    now = np.searchsorted(m, m)             # only orders placed EARLIER
    for w in windows:
        q[f"q{w}"][idx] = now - np.searchsorted(m, m - w)
    total = np.r_[0, np.cumsum(d["items_count"].values[idx])]
    q["qitems"][idx] = total[now] - total[np.searchsorted(m, m - 20)]
    q["gap"][idx] = np.where(now > 0, m - m[np.maximum(now - 1, 0)], 999)
for name in queue_names:
    d[name] = q[name]

# 7. LEARN and GUESS
features = ["source", "veh", "h", "weekday", "day", "cuisine_no", "items_count",
            "order_value", "pay_no", "rider_age", "rider_rating", "restaurant_rating",
            "rx", "ry", "dx", "dy", "dist", "cross", "route", "travel_guess"] + queue_names
X, X_test = d[features].iloc[:n], d[features].iloc[n:]

def new_model():
    return HistGradientBoostingRegressor(max_iter=1800, learning_rate=0.03,
                                         early_stopping=False, random_state=42)

# practice exam: 5 parts
errors, pred = [], np.zeros(len(test))
for a, b in KFold(5, shuffle=True, random_state=42).split(X):
    model = new_model().fit(X.iloc[a], y[a])
    errors.append(np.mean((model.predict(X.iloc[b]) - y[b]) ** 2))
    pred += model.predict(X_test) / 5      # average of 5 models
    print("part done")
print("Practice score:", np.sqrt(np.mean(errors)))

pd.DataFrame({"id": test["id"], "delivery_minutes": pred}).to_csv("submission4.csv", index=False)
print("Saved submission4.csv")

# download the file when running in Google Colab
try:
    from google.colab import files
    files.download("submission4.csv")
except ImportError:
    pass
