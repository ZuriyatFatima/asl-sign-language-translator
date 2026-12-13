# ------------------------------------------------------------
# 03  Build the 250-word dataset (this is the one used for the final project)
# Run in a Kaggle notebook with the competition attached. Takes about 10-12 minutes.
# Result: X.npy (94,477 videos x 32 frames x 224 numbers), y.npy, signer.npy, classes.json
# ------------------------------------------------------------
# ============================================================
# build the dataset (ALL 250 words, lips + hands + arms). Skips itself if the data is already there.
# Output: X.npy (videos x 32 frames x 224 numbers), y.npy, signer.npy, classes.json
# ============================================================
import pandas as pd, numpy as np, glob, os, json, time
from joblib import Parallel, delayed

FRAMES = 32
MIN_BYTES = 1_000_000_000                    # a complete X.npy is about 1.3 GB
data_ready = os.path.exists("X.npy") and os.path.getsize("X.npy") > MIN_BYTES \
             and all(os.path.exists(f) for f in ("y.npy", "signer.npy", "classes.json"))

csv_path = glob.glob("/kaggle/input/**/train.csv", recursive=True)[0]
root = os.path.dirname(csv_path)
df = pd.read_csv(csv_path)
classes = sorted(df.sign.unique())
cid = {s: i for i, s in enumerate(classes)}
print("videos:", len(df), "| signs:", len(classes), "| signers:", df.participant_id.nunique())

OFFSET = {"face": 0, "left_hand": 468, "pose": 489, "right_hand": 522}
LIPS = [61,185,40,39,37,0,267,269,270,409,291,146,91,181,84,17,314,405,321,375,
        78,191,80,81,82,13,312,311,310,415,95,88,178,87,14,317,402,318,324,308]   # 40 lip points
ARMS = [11, 12, 13, 14, 15, 16]          # shoulders, elbows, wrists

def load_one(rel):
    d = pd.read_parquet(os.path.join(root, rel), columns=["frame", "type", "landmark_index", "x", "y", "z"])
    frames = np.sort(d.frame.unique())
    arr = np.full((len(frames), 543, 3), np.nan, dtype=np.float32)
    fpos = np.searchsorted(frames, d.frame.values)
    off = d.type.map(OFFSET).values + d.landmark_index.values
    arr[fpos, off] = d[["x", "y", "z"]].values
    arr = arr[np.linspace(0, len(frames) - 1, FRAMES).round().astype(int)]      # 32 evenly spaced frames
    ls, rs = arr[:, 489 + 11], arr[:, 489 + 12]                                 # shoulders
    ok = ~np.isnan(ls).any(1) & ~np.isnan(rs).any(1)
    if ok.any():
        center = ((ls[ok] + rs[ok]) / 2).mean(axis=0)
        width = np.linalg.norm((ls[ok] - rs[ok])[:, :2], axis=1).mean()
        if width > 1e-6:
            arr = (arr - center) / width                                        # measure from the body, in shoulder widths
    lips = arr[:, LIPS, :2]                                                     # lips: x, y
    arms = arr[:, [489 + i for i in ARMS], :]                                   # arms: x, y, z
    lh, rh = arr[:, 468:489, :], arr[:, 522:543, :]                             # hands: x, y, z
    out = np.concatenate([p.reshape(FRAMES, -1) for p in (lips, arms, lh, rh)], axis=1)   # 80+18+63+63 = 224
    return np.nan_to_num(out, nan=0.0).astype(np.float16)

if data_ready:
    print("Data already built (X.npy is", round(os.path.getsize("X.npy") / 1e9, 2), "GB). Skipping the rebuild.")
else:
    t0 = time.time()
    res = Parallel(n_jobs=4, batch_size=128)(delayed(load_one)(p) for p in df.path)
    X = np.stack(res); y = df.sign.map(cid).values; signer = df.participant_id.values
    print(f"done in {(time.time()-t0)/60:.1f} min | X shape: {X.shape}")
    print("share of frames with lips:", round(float((np.abs(X[:, :, :80].astype('float32')).sum(2) > 0).mean()), 2),
          "| left hand:", round(float((np.abs(X[:, :, 98:161].astype('float32')).sum(2) > 0).mean()), 2),
          "| right hand:", round(float((np.abs(X[:, :, 161:224].astype('float32')).sum(2) > 0).mean()), 2))
    np.save("X.npy", X); np.save("y.npy", y); np.save("signer.npy", signer)
    json.dump(classes, open("classes.json", "w"))
    print("saved X.npy, y.npy, signer.npy, classes.json")
