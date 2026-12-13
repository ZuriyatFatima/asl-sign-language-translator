# ============================================================
# 01  Build the 50-word dataset (used only for the first model comparison, file 02)
# Input : Google "Isolated Sign Language Recognition" landmarks (Kaggle competition asl-signs)
# Output: X50.npy (videos x 30 frames x 225 numbers), y50.npy, signer50.npy, classes50.json
# Run in a Kaggle notebook with the competition attached.
# ============================================================
import pandas as pd, numpy as np, glob, os, json, time
from joblib import Parallel, delayed

# ---- settings ----
NSIGNS = 50          # how many words to use (the 50 with the most videos)
FRAMES = 30          # frames kept per video

# ---- find the data ----
csv_path = glob.glob("/kaggle/input/**/train.csv", recursive=True)[0]
root = os.path.dirname(csv_path)
df = pd.read_csv(csv_path)
print("columns:", df.columns.tolist())
print("videos:", len(df), "| signs:", df.sign.nunique(), "| signers:", df.participant_id.nunique())

top = df.sign.value_counts().head(NSIGNS).index.tolist()
df = df[df.sign.isin(top)].reset_index(drop=True)
classes = sorted(top)
cid = {s: i for i, s in enumerate(classes)}
print("using", len(classes), "signs,", len(df), "videos,", df.participant_id.nunique(), "signers")

# where each body part sits inside the 543 landmarks of one frame
OFFSET = {"face": 0, "left_hand": 468, "pose": 489, "right_hand": 522}

def load_one(rel):
    d = pd.read_parquet(os.path.join(root, rel), columns=["frame", "type", "landmark_index", "x", "y", "z"])
    frames = np.sort(d.frame.unique())
    arr = np.full((len(frames), 543, 3), np.nan, dtype=np.float32)
    fpos = np.searchsorted(frames, d.frame.values)
    off = d.type.map(OFFSET).values + d.landmark_index.values
    arr[fpos, off] = d[["x", "y", "z"]].values
    arr = arr[np.linspace(0, len(frames) - 1, FRAMES).round().astype(int)]      # 30 evenly spaced frames
    pose, lh, rh = arr[:, 489:522], arr[:, 468:489], arr[:, 522:543]
    ls, rs = pose[:, 11], pose[:, 12]                                           # shoulders
    ok = ~np.isnan(ls).any(1) & ~np.isnan(rs).any(1)
    shoulders_ok = bool(ok.any())
    if shoulders_ok:
        center = ((ls[ok] + rs[ok]) / 2).mean(axis=0)
        width = np.linalg.norm((ls[ok] - rs[ok])[:, :2], axis=1).mean()
        if width < 1e-6:
            shoulders_ok = False
    if shoulders_ok:
        pose, lh, rh = [(p - center) / width for p in (pose, lh, rh)]
    out = np.concatenate([p.reshape(FRAMES, -1) for p in (pose, lh, rh)], axis=1)
    return np.nan_to_num(out, nan=0.0).astype(np.float32), shoulders_ok

t0 = time.time()
res = Parallel(n_jobs=4, batch_size=64)(delayed(load_one)(p) for p in df.path)
X = np.stack([r[0] for r in res]); ok_flags = np.array([r[1] for r in res])
y = df.sign.map(cid).values; signer = df.participant_id.values
print(f"done in {(time.time()-t0)/60:.1f} min | X shape: {X.shape} | videos without usable shoulders: {(~ok_flags).sum()}")
print("share of frames with a left hand:", round(float((np.abs(X[:, :, 99:162]).sum(2) > 0).mean()), 2),
      "| right hand:", round(float((np.abs(X[:, :, 162:225]).sum(2) > 0).mean()), 2))

np.save("X50.npy", X); np.save("y50.npy", y); np.save("signer50.npy", signer)
json.dump(classes, open("classes50.json", "w"))
print("saved X50.npy, y50.npy, signer50.npy, classes50.json")
