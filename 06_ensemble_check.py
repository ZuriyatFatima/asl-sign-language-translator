import numpy as np, itertools
signer = np.load("signer.npy"); y = np.load("y.npy")
signers = np.unique(signer); np.random.RandomState(42).shuffle(signers)
va, te = np.isin(signer, signers[4:7]), np.isin(signer, signers[:4])
yv, yt = y[va], y[te]
tags = ["A", "B", "C", "D"]
pv = {t: np.load(f"probs_val_{t}.npy") for t in tags}; pt = {t: np.load(f"probs_test_{t}.npy") for t in tags}
top1 = lambda p, t: (p.argmax(1) == t).mean()
top3 = lambda p, t: np.mean([t[i] in np.argsort(p[i])[-3:] for i in range(len(t))])
for t in tags:
    print(f"single {t}: val {top1(pv[t], yv)*100:.1f}% | test {top1(pt[t], yt)*100:.1f}% | test top-3 {top3(pt[t], yt)*100:.1f}%")
for r in (2, 3, 4):
    for combo in itertools.combinations(tags, r):
        ev = np.mean([pv[t] for t in combo], axis=0); et = np.mean([pt[t] for t in combo], axis=0)
        print(f"ensemble {'+'.join(combo):8s}: val {top1(ev, yv)*100:.1f}% | test {top1(et, yt)*100:.1f}% | test top-3 {top3(et, yt)*100:.1f}%")
