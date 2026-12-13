# ============================================================
# ASL sign recognition demo
# Loads the 3 trained models, predicts signs for test videos (signers the models never saw),
# prints the top-3 guesses next to the true word, and draws the signing skeleton.
# Run:  python demo.py            (or: python demo.py --n 20 --seed 5)
# Put this file in the same folder as: model_final_s10/11/12.keras, classes.json, demo_samples.npz
# ============================================================
import argparse, glob, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow import keras

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=12, help="how many example videos to print")
ap.add_argument("--seed", type=int, default=0, help="which random examples to pick")
args = ap.parse_args()
here = Path(__file__).parent

# ---- load everything ----
data = np.load(here / "demo_samples.npz")
X, y, signer, classes = data["X"].astype("float32"), data["y"], data["signer"], [str(c) for c in data["classes"]]
paths = sorted(glob.glob(str(here / "model_final_s*.keras")))
assert paths, "no model_final_s*.keras files found next to demo.py"
models = [keras.models.load_model(p) for p in paths]
print(f"loaded {len(models)} models and {len(X)} test videos from {len(set(signer))} signers the models never saw\n")

# ---- predict: add the time channel, average the models' probabilities ----
t = np.broadcast_to(np.linspace(0, 1, 32, dtype="float32")[None, :, None], (len(X), 32, 1))
inp = np.concatenate([X, t], axis=-1)
probs = np.mean([m.predict(inp, verbose=0) for m in models], axis=0)
top3 = np.argsort(probs, axis=1)[:, ::-1][:, :3]
hit1 = top3[:, 0] == y
hit3 = np.array([y[i] in top3[i] for i in range(len(y))])
print(f"accuracy on these {len(X)} videos:  top-1 {hit1.mean()*100:.1f}%  |  top-3 {hit3.mean()*100:.1f}%")
for s in np.unique(signer):
    m = signer == s
    print(f"   signer {s}: top-1 {hit1[m].mean()*100:.1f}% on {m.sum()} videos")

# ---- show examples ----
rng = np.random.RandomState(args.seed)
pick = rng.choice(len(X), min(args.n, len(X)), replace=False)
print(f"\n{'true word':<18}{'guess 1':<24}{'guess 2':<24}{'guess 3':<24}")
for i in pick:
    cells = [f"{classes[k]} ({probs[i, k]*100:.0f}%)" for k in top3[i]]
    print(f"{classes[y[i]]:<18}{cells[0]:<24}{cells[1]:<24}{cells[2]:<24}{'  OK' if hit1[i] else ('  top-3' if hit3[i] else '  miss')}")

# ---- draw the signing skeleton for 3 examples (hands, arms, lips; origin = middle of the shoulders) ----
HAND = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]
def draw(ax, v):
    lips = v[:80].reshape(40, 2); arms = v[80:98].reshape(6, 3); lh = v[98:161].reshape(21, 3); rh = v[161:224].reshape(21, 3)
    ok = lambda p: abs(p[0]) + abs(p[1]) > 0
    ax.scatter([p[0] for p in lips if ok(p)], [p[1] for p in lips if ok(p)], s=3, c="crimson")
    for a, b in [(0,1),(0,2),(2,4),(1,3),(3,5)]:                         # shoulders and arms
        if ok(arms[a]) and ok(arms[b]): ax.plot([arms[a][0], arms[b][0]], [arms[a][1], arms[b][1]], c="gray", lw=2)
    for hand, col in ((lh, "tab:blue"), (rh, "tab:green")):
        for a, b in HAND:
            if ok(hand[a]) and ok(hand[b]): ax.plot([hand[a][0], hand[b][0]], [hand[a][1], hand[b][1]], c=col, lw=1.5)
frames = np.linspace(0, 31, 6).astype(int)
show = pick[:3]
fig, axes = plt.subplots(len(show), len(frames), figsize=(2.2 * len(frames), 2.4 * len(show)))
axes = np.atleast_2d(axes)
for r, i in enumerate(show):
    for c, f in enumerate(frames):
        ax = axes[r, c]; draw(ax, X[i, f]); ax.set_xlim(-2.5, 2.5); ax.set_ylim(2.5, -2.5); ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.set_title(f"frame {f}", fontsize=8)
    axes[r, 0].set_ylabel(f"true: {classes[y[i]]}\nguess: {classes[top3[i][0]]}", fontsize=8)
plt.tight_layout(); out = here / "demo_examples.png"; plt.savefig(out, dpi=130)
print(f"\nsaved the skeleton pictures to {out}")
