# ============================================================
# ASL sign recognition - presentation dashboard
# Run (from this folder):   .\asl_env\Scripts\python.exe -m streamlit run dashboard.py
# Needs next to it: model_final_s10/11/12.keras, demo_samples.npz, and the folder .streamlit (theme)
# ============================================================
import glob, tempfile, os
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

NAVY, TEAL, GREEN, AMBER, RED, GREY = "#14213D", "#1F8FA8", "#2E9E6B", "#D99A1E", "#C8453B", "#9AA8C4"
st.set_page_config(page_title="ASL Sign Recognition", page_icon="🤟", layout="wide")
here = Path(__file__).parent

st.markdown(f"""
<style>
.block-container {{max-width: 1180px; padding-top: 1.2rem; padding-bottom: 2rem;}}
.hero {{background: linear-gradient(100deg, {NAVY} 0%, #1d3557 70%, {TEAL} 140%); color: #fff; padding: 26px 32px; border-radius: 14px; margin-bottom: 18px;}}
.hero h1 {{color: #fff; font-size: 2.0rem; margin: 0 0 4px 0; padding: 0;}}
.hero p {{color: #D5DEEE; margin: 0; font-size: 1.0rem;}}
.kpi {{background: #F1F4F9; border-radius: 12px; padding: 14px 18px; border-left: 5px solid {TEAL};}}
.kpi .v {{font-size: 2.0rem; font-weight: 700; color: {NAVY}; line-height: 1.1;}}
.kpi .l {{font-size: 0.85rem; color: #5A6684; margin-top: 2px;}}
.card {{background: #fff; border: 1px solid #DDE3EE; border-radius: 12px; padding: 16px 20px; margin-bottom: 12px;}}
.truth {{font-size: 0.85rem; color: #5A6684; text-transform: uppercase; letter-spacing: .06em;}}
.word {{font-size: 2.1rem; font-weight: 700; color: {NAVY}; margin: 0 0 6px 0;}}
.pill {{display: inline-block; padding: 5px 14px; border-radius: 999px; font-weight: 600; font-size: 0.95rem; color: #fff;}}
.note {{color: #5A6684; font-size: 0.85rem;}}
.footer {{color: #7A859F; font-size: 0.8rem; text-align: center; margin-top: 26px; border-top: 1px solid #E3E8F1; padding-top: 12px;}}
button[data-baseweb="tab"] {{font-size: 1.0rem; font-weight: 600;}}
</style>
""", unsafe_allow_html=True)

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
    single = [m.predict(inp, verbose=0) for m in models]
    return X, y, signer, classes, np.mean(single, axis=0), single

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
    if pts: ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=7, c="#D1495B")
    for a, b in [(0,1),(0,2),(2,4),(1,3),(3,5)]:
        if ok(arms[a]) and ok(arms[b]): ax.plot([arms[a][0], arms[b][0]], [arms[a][1], arms[b][1]], c="#6B7280", lw=4, solid_capstyle="round")
    for hand, col in ((lh, "#2563EB"), (rh, "#16A34A")):
        for a, b in HAND:
            if ok(hand[a]) and ok(hand[b]): ax.plot([hand[a][0], hand[b][0]], [hand[a][1], hand[b][1]], c=col, lw=3, solid_capstyle="round")

@st.cache_data(show_spinner=False)
def make_gif(i):
    fig, ax = plt.subplots(figsize=(3.2, 3.4), dpi=100)
    def upd(f):
        ax.clear(); draw(ax, X[i, f]); ax.set_xlim(-1.7, 1.7); ax.set_ylim(1.5, -1.9)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_color("#DDE3EE")
        ax.set_title(f"frame {f + 1} / 32", fontsize=9, color="#5A6684")
    anim = FuncAnimation(fig, upd, frames=32)
    fd, tmp = tempfile.mkstemp(suffix=".gif"); os.close(fd)
    anim.save(tmp, writer=PillowWriter(fps=8)); plt.close(fig)
    data = Path(tmp).read_bytes(); os.remove(tmp)
    return data

def bars(df, xfield, yfield, color_field=None, horizontal=True, height=150, colors=None):
    enc_x = {"field": xfield, "type": "quantitative", "scale": {"domain": [0, 100]}, "title": None, "axis": {"grid": True}}
    enc_y = {"field": yfield, "type": "nominal", "sort": None, "title": None, "axis": {"labelFontSize": 13}}
    if not horizontal: enc_x, enc_y = enc_y, {**enc_x, "axis": {"grid": True}}
    color = {"value": TEAL}
    if color_field: color = {"field": color_field, "type": "nominal", "legend": None, "scale": {"domain": list(colors), "range": list(colors.values())}}
    spec = {"height": height, "layer": [
        {"mark": {"type": "bar", "cornerRadiusEnd": 4, "size": 22 if horizontal else 48}, "encoding": {"x": enc_x, "y": enc_y, "color": color}},
        {"mark": {"type": "text", "align": "left" if horizontal else "center", "baseline": "middle" if horizontal else "bottom", "dx": 6 if horizontal else 0, "dy": 0 if horizontal else -4, "fontSize": 12, "color": NAVY},
         "encoding": {"x": enc_x, "y": enc_y, "text": {"field": "label"}}}]}
    st.vega_lite_chart(df, spec, use_container_width=True)

# ---------- header ----------
st.markdown(f"""<div class="hero"><h1>Video-based ASL Sign Recognition</h1>
<p>250 words from lip, arm and hand landmarks &nbsp;|&nbsp; Conv1D + Transformer ensemble of 3 models &nbsp;|&nbsp; every video belongs to a signer the models never saw in training</p></div>""", unsafe_allow_html=True)
k = st.columns(4)
for col, (v, l) in zip(k, [(f"{hit1.mean()*100:.1f}%", "Top-1 accuracy (these 400 videos)"), (f"{hit3.mean()*100:.1f}%", "Top-3 accuracy"),
                           (str(len(np.unique(signer))), "Unseen test signers"), (str(len(classes)), "Words (classes)")]):
    col.markdown(f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>', unsafe_allow_html=True)
st.markdown('<p class="note" style="margin-top:8px">Full test set (all videos of the 4 unseen signers): 70.4% top-1 / 84.1% top-3. This page uses a random sample of 400 of them, so its numbers differ slightly.</p>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Try a video", "How good is it?", "How it works"])

# ---------- tab 1 ----------
with tab1:
    left, right = st.columns([5, 7], gap="large")
    with left:
        mode = st.radio("Choose the video", ["Random", "By signer and word"], horizontal=True)
        if mode == "Random":
            if "rand_i" not in st.session_state: st.session_state.rand_i = int(np.random.randint(len(X)))
            if st.button("Pick another random video", type="primary"): st.session_state.rand_i = int(np.random.randint(len(X)))
            i = st.session_state.rand_i
        else:
            s = st.selectbox("Signer", sorted(np.unique(signer).tolist()))
            w = st.selectbox("Word", sorted({classes[k2] for k2 in y[signer == s]}))
            idx = np.where((signer == s) & (np.array(classes)[y] == w))[0]
            n = st.number_input(f"Video (this signer has {len(idx)} of '{w}')", 1, len(idx), 1) if len(idx) > 1 else 1
            i = int(idx[int(n) - 1])
        st.image(make_gif(i), width=320)
        st.markdown('<p class="note">What the model sees: <b style="color:#D1495B">lips</b>, <b style="color:#6B7280">arms</b>, <b style="color:#2563EB">left hand</b>, <b style="color:#16A34A">right hand</b>.</p>', unsafe_allow_html=True)
    with right:
        if hit1[i]: pill = f'<span class="pill" style="background:{GREEN}">Correct</span>'
        elif hit3[i]: pill = f'<span class="pill" style="background:{AMBER}">Right word is in the top 3</span>'
        else: pill = f'<span class="pill" style="background:{RED}">Wrong</span>'
        st.markdown(f'<div class="card"><div class="truth">Signer {signer[i]} signed</div><div class="word">{classes[y[i]].upper()}</div>{pill}</div>', unsafe_allow_html=True)
        st.markdown("**The model's top-3 guesses** (green = the true word)")
        df = pd.DataFrame({"word": [classes[k2] for k2 in top3[i]], "confidence": [round(float(probs[i, k2]) * 100, 1) for k2 in top3[i]],
                           "kind": ["true word" if k2 == y[i] else "other" for k2 in top3[i]]})
        df["label"] = df["confidence"].map(lambda v: f"{v:.0f}%")
        bars(df, "confidence", "word", "kind", True, 130, {"true word": GREEN, "other": GREY})
        if not hit1[i] and not hit3[i]: st.caption("The model can be confidently wrong. This is one of its misses.")
        st.markdown("**Each of the 3 models alone**")
        st.dataframe(pd.DataFrame({f"model {k2+1}": [f"{classes[int(np.argmax(p[i]))]} ({p[i].max()*100:.0f}%)"] for k2, p in enumerate(single)}),
                     hide_index=True, use_container_width=True)

# ---------- tab 2 ----------
with tab2:
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**Accuracy for each unseen signer** (top-1 %)")
        sg = np.unique(signer); vals = [hit1[signer == s].mean() * 100 for s in sg]
        per = pd.DataFrame({"signer": [f"Signer {s}" for s in sg], "acc": [round(v, 1) for v in vals], "kind": ["weakest" if v == min(vals) else "other" for v in vals]})
        per["label"] = per["acc"].map(lambda v: f"{v:.0f}%")
        bars(per.rename(columns={"acc": "top-1"}), "top-1", "signer", "kind", True, 190, {"weakest": AMBER, "other": TEAL})
        st.caption("The weakest signer is far below the others. The reason is not known.")
        st.markdown("**Single models vs the ensemble** (top-1 % on these videos)")
        comp = [(f"Model {k2+1}", float((p.argmax(1) == y).mean() * 100), "single") for k2, p in enumerate(single)] + [("Ensemble of 3", float(hit1.mean() * 100), "ensemble")]
        cdf = pd.DataFrame(comp, columns=["model", "top-1", "kind"]); cdf["label"] = cdf["top-1"].map(lambda v: f"{v:.1f}%")
        bars(cdf, "top-1", "model", "kind", True, 190, {"single": GREY, "ensemble": TEAL})
    with b:
        st.markdown("**Most confused word pairs**")
        wrong = [(classes[y[k2]], classes[top3[k2][0]]) for k2 in range(len(y)) if not hit1[k2]]
        pairs = pd.Series(wrong).value_counts().head(8)
        st.dataframe(pd.DataFrame({"true word": [t for t, g in pairs.index], "guessed": [g for t, g in pairs.index], "times": pairs.values}), hide_index=True, use_container_width=True)
        st.markdown("**Best and worst words** (words with 3 or more videos here)")
        rows = [(classes[k2], int(round(hit1[y == k2].mean() * 100)), int((y == k2).sum())) for k2 in np.unique(y) if (y == k2).sum() >= 3]
        r = pd.DataFrame(rows, columns=["word", "top-1 %", "videos"]).sort_values("top-1 %")
        out = pd.concat([r.head(5), r.tail(5)]).reset_index(drop=True)
        st.dataframe(out, hide_index=True, use_container_width=True)

# ---------- tab 3 ----------
with tab3:
    c1, c2 = st.columns([6, 5], gap="large")
    with c1:
        st.markdown("""
**Pipeline**
1. Google's isolated-sign dataset: 94,477 videos, 250 words, 21 signers. MediaPipe had already turned each video into landmark points.
2. Each video is cut to 32 frames. Positions are measured from the middle of the shoulders and scaled by shoulder width, so camera distance does not matter.
3. 224 numbers per frame: lips, arms, left hand, right hand (plus a 0 to 1 time channel).
4. Model: Conv1D layers (local motion), then 3 Transformer blocks (which frames matter), then average pooling to 250 word probabilities. About 1.28 million parameters.
5. Training: AdamW, cosine learning rate, label smoothing, and augmentation (time crop, mirror, rotation, stretch, scale, noise).
6. Three models with different random seeds are averaged (ensemble).
""")
        st.markdown('<p class="note"><b>Limits:</b> only 4 test signers; isolated words, not sentences; a live webcam would likely score lower because its landmarks come from a different extraction.</p>', unsafe_allow_html=True)
    with c2:
        st.markdown("**Results on 4 signers never seen in training**")
        st.dataframe(pd.DataFrame({"Experiment": ["50 words: GRU", "50 words: LSTM", "50 words: 1D-CNN", "250 words: Conv1D + Transformer", "+ augmentation", "17 training signers (single model)", "Ensemble of 3 (final)"],
                                   "Top-1": ["49.2%", "57.9%", "62.3%", "about 64%", "66.4%", "68-69%", "70.4%"]}), hide_index=True, use_container_width=True)

st.markdown('<div class="footer">Group 10, BAI-7 &nbsp;|&nbsp; Zuriyat Fatima, Maryam Yaqoob, Dur Muhammad Khan &nbsp;|&nbsp; COMSATS University Islamabad &nbsp;|&nbsp; Artificial Neural Networks</div>', unsafe_allow_html=True)
