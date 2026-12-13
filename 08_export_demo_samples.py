import numpy as np, json
X = np.load("X.npy", mmap_mode="r"); y = np.load("y.npy"); signer = np.load("signer.npy")
classes = json.load(open("classes.json"))
signers = np.unique(signer); np.random.RandomState(42).shuffle(signers)
test_idx = np.flatnonzero(np.isin(signer, signers[:4]))               # the 4 signers the models never saw
pick = np.sort(np.random.RandomState(0).choice(test_idx, min(400, len(test_idx)), replace=False))
np.savez_compressed("demo_samples.npz", X=np.asarray(X[pick]), y=y[pick], signer=signer[pick], classes=np.array(classes))
import os
print("saved demo_samples.npz:", len(pick), "test videos,", round(os.path.getsize("demo_samples.npz") / 1e6, 1), "MB")
d = np.load("demo_samples.npz")                                       # check it loads back
print("reload check:", d["X"].shape, d["y"].shape, d["classes"][:3])
