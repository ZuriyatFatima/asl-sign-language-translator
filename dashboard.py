# ============================================================
# ASL sign recognition - dashboard for presenting the project
# Run (from this folder):   .\asl_env\Scripts\python.exe -m pip install streamlit
#                           .\asl_env\Scripts\python.exe -m streamlit run dashboard.py
# Needs next to it: model_final_s10/11/12.keras and demo_samples.npz  (same as demo.py)
# ============================================================
import glob, io, tempfile, os
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

st.set_page_config(page_title="ASL Sign Recognition", layout="wide")
here = Path(__file__).parent

# ---------- load models + data once, predict all 400 videos once ----------
@st.cache_resource(show_spinner="Loading the 3 models and predicting 400 videos (first time only)...")
def load_all():
    from tensorflow import keras
    d = np.load(here / "demo_samples.npz")
    X, y, signer = d["X"].astype("float32"), d["y"], d["signer"]
    classes = [str(c) for c in d["classes"]]
    paths = sorted(glob.glob(str(here / "model_final_s*.keras")))
    assert paths, "no model_final_s*.keras files found next to dashboard.py"
    models = [keras.models.load_model(p) for p in paths]
    t = np.broadcast_to(np.linspace(0, 1, 32, dtype="float32")[None, :, None], (len(X), 32, 1))
    inp = np.concatenate([X, t], axis=-1)
    single = [m.predict(inp, verbose=0) for m in models]          # each model on its own
    probs = np.mean(single, axis=0)                                 # the ensemble = average
    return X, y, signer, classes, probs, single

X, y, signer, classes, probs, single = load_all()
top3 = np.argsort(probs, axis=1)[:, ::-1][:, :3]
hit1 = top3[:, 0] == y
hit3 = np.array([y[i] in top3[i] for i in range(len(y))])

# ---------- skeleton drawing ----------
HAND = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]
def draw(ax, v):
    lips = v[:80].reshape(40, 2); arms = v[80:98].reshape(6, 3); lh = v[98:161].reshape(21, 3); rh = v[161:224].reshape(21, 3)
    ok = lambda p: abs(p[0]) + abs(p[1]) > 0
    pts = [p for p in lips if ok(p)]
    if pts: ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=6, c="crimson")
    for a, b in [(0,1),(0,2),(2,4),(1,3),(3,5)]:
        if ok(arms[a]) and ok(arms[b]): ax.plot([arms[a][0], arms[b][0]], [arms[a][1], arms[b][1]], c="gray", lw=4)
    for hand, col in ((lh, "tab:blue"), (rh, "tab:green")):
        for a, b in HAND:
            if ok(hand[a]) and ok(hand[b]): ax.plot([hand[a][0], hand[b][0]], [hand[a][1], hand[b][1]], c=col, lw=3)

@st.cache_data(show_spinner=False)
def make_gif(i):
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    def upd(f):
        ax.clear(); draw(ax, X[i, f]); ax.set_xlim(-1.7, 1.7); ax.set_ylim(1.5, -1.9)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"frame {f + 1} / 32", fontsize=9)
    anim = FuncAnimation(fig, upd, frames=32)
    fd, tmp = tempfile.mkstemp(suffix=".gif"); os.close(fd)
    anim.save(tmp, writer=PillowWriter(fps=8)); plt.close(fig)
    data = Path(tmp).read_bytes(); os.remove(tmp)
    return data

# ---------- header ----------
st.title("Video-based ASL Sign Recognition")
st.caption("250 words | landmarks (lips, arms, both hands) -> Conv1D + Transformer | ensemble of 3 models | "
           "every video below belongs to a signer the models never saw in training")
c = st.columns(4)
c[0].metric("Top-1 accuracy (these 400 videos)", f"{hit1.mean()*100:.1f}%")
c[1].metric("Top-3 accuracy", f"{hit3.mean()*100:.1f}%")
c[2].metric("Unseen signers", len(np.unique(signer)))
c[3].metric("Words", len(classes))
st.caption("Full test set (all videos of the 4 unseen signers) gave 70.4% top-1 / 84.1% top-3 on Kaggle; "
           "this dashboard uses a random sample of 400 of them, so its number differs slightly.")

tab1, tab2, tab3 = st.tabs(["Try a video", "How good is it?", "How it works"])

# ---------- tab 1 ----------
with tab1:
    left, right = st.columns([1, 1])
    with left:
        mode = st.radio("Choose the video", ["Random", "By signer and word"], horizontal=True)
        if mode == "Random":
            if "rand_i" not in st.session_state: st.session_state.rand_i = int(np.random.randint(len(X)))
            if st.button("Pick another random video"): st.session_state.rand_i = int(np.random.randint(len(X)))
            i = st.session_state.rand_i
        else:
            s = st.selectbox("Signer", sorted(np.unique(signer).tolist()))
            words = sorted({classes[k] for k in y[signer == s]})
            w = st.selectbox("Word", words)
            idx = np.where((signer == s) & (np.array(classes)[y] == w))[0]
            n = st.number_input(f"Video (this signer has {len(idx)} of '{w}')", 1, len(idx), 1) if len(idx) > 1 else 1
            i = int(idx[int(n) - 1])
        st.image(make_gif(i), caption="The signing as the model sees it: lips red, arms grey, left hand blue, right hand green")
    with right:
        st.subheader(f"Signer {signer[i]} signed:  {classes[y[i]].upper()}")
        df = pd.DataFrame({"word": [classes[k] for k in top3[i]], "confidence %": [round(float(probs[i, k]) * 100, 1) for k in top3[i]]})
        st.write("**The model's top-3 guesses**")
        st.vega_lite_chart(df, {"mark": {"type": "bar", "color": "#6C8EBF"},
                                "encoding": {"y": {"field": "word", "type": "nominal", "sort": None, "title": None},
                                             "x": {"field": "confidence %", "type": "quantitative", "scale": {"domain": [0, 100]}, "title": "confidence (%)"}}},
                           use_container_width=True)
        if hit1[i]: st.success(f"Correct: first guess is '{classes[top3[i][0]]}'.")
        elif hit3[i]: st.warning(f"Not first guess ('{classes[top3[i][0]]}'), but the right word is in the top 3.")
        else: st.error(f"Wrong: guessed '{classes[top3[i][0]]}'. The model can be confidently wrong.")
        st.write("**Each of the 3 models alone**")
        st.table(pd.DataFrame({f"model {k+1}": [f"{classes[int(np.argmax(p[i]))]} ({p[i].max()*100:.0f}%)"] for k, p in enumerate(single)}))

# ---------- tab 2 ----------
with tab2:
    a, b = st.columns(2)
    with a:
        st.write("**Accuracy per signer (top-1 %)**")
        per = pd.DataFrame({"signer": [str(s) for s in np.unique(signer)],
                            "top-1 %": [round(hit1[signer == s].mean() * 100, 1) for s in np.unique(signer)]}).set_index("signer")
        st.bar_chart(per)
        st.caption("Signer 4718 is much worse than the others; the reason is not known.")
        st.write("**Single models vs ensemble (top-1 % on these 400 videos)**")
        comp = {f"model {k+1}": float((p.argmax(1) == y).mean() * 100) for k, p in enumerate(single)}
        comp["ensemble of 3"] = float(hit1.mean() * 100)
        st.bar_chart(pd.Series(comp).round(1))
    with b:
        st.write("**Most confused word pairs (true -> guessed)**")
        wrong = [(classes[y[k]], classes[top3[k][0]]) for k in range(len(y)) if not hit1[k]]
        pairs = pd.Series(wrong).value_counts().head(8)
        st.table(pd.DataFrame({"true -> guessed": [f"{t} -> {g}" for t, g in pairs.index], "times": pairs.values}))
        st.write("**Words the model gets right most / least often** (words with 3+ videos here)")
        rows = []
        for k in np.unique(y):
            m = y == k
            if m.sum() >= 3: rows.append((classes[k], hit1[m].mean() * 100, int(m.sum())))
        r = pd.DataFrame(rows, columns=["word", "top-1 %", "videos"]).sort_values("top-1 %")
        st.table(pd.concat([r.head(5), r.tail(5)]).round(0).astype({"top-1 %": int}).reset_index(drop=True))

# ---------- tab 3 ----------
with tab3:
    st.markdown("""
**Pipeline**
1. Google's isolated-sign dataset: 94,477 videos, 250 words, 21 signers. MediaPipe had already turned each video into landmark points.
2. Each video is cut to 32 frames. Positions are measured from the middle of the shoulders and scaled by shoulder width, so camera distance does not matter.
3. 224 numbers per frame: lips, arms, left hand, right hand (plus a 0 to 1 time channel).
4. Model: Conv1D layers (local motion) -> 3 Transformer blocks (which frames matter) -> average -> 250 word probabilities. About 1.28 million parameters.
5. Training: AdamW, cosine learning rate, label smoothing, augmentation (time crop, mirror, rotation, stretch, scale, noise).
6. Three models with different random seeds are averaged (ensemble).

**Results on 4 signers never seen in training**
| Experiment | Top-1 |
|---|---|
| 50 words: GRU / LSTM / 1D-CNN | 49.2% / 57.9% / 62.3% |
| 250 words, Conv1D + Transformer | about 64% |
| + augmentation | 66.4% |
| trained on 17 signers | 68-69% |
| ensemble of 3 (final) | 70.4% (top-3 84.1%) |

**Limits**: only 4 test signers; isolated words, not sentences; a live webcam would likely score lower because its landmarks come from a different extraction.
""")
