# ============================================================
# EXPERIMENTS: 4 versions of the model on the SAME split (14 train / 3 validation / 4 test signers)
# Needs only X.npy, y.npy, signer.npy, classes.json. Prints a comparison table at the end.
# ============================================================
import numpy as np, json, time, os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("GPU found:", tf.config.list_physical_devices("GPU"))
X = np.load("X.npy"); y = np.load("y.npy"); signer = np.load("signer.npy")
classes = json.load(open("classes.json")); n_classes = len(classes)
EPOCHS, BATCH = 40, 256

signers = np.unique(signer); np.random.RandomState(42).shuffle(signers)
test_s, val_s, train_s = signers[:4], signers[4:7], signers[7:]
tr, va, te = (np.isin(signer, s) for s in (train_s, val_s, test_s))
yv, yt = y[va], y[te]
print("train:", tr.sum(), "| validation:", va.sum(), "| test:", te.sum(), "videos")

# ---- "new signer" augmentation: mirror, rotation, stretch, crop, noise ----
LIPS = [61,185,40,39,37,0,267,269,270,409,291,146,91,181,84,17,314,405,321,375,
        78,191,80,81,82,13,312,311,310,415,95,88,178,87,14,317,402,318,324,308]
LIP_PAIR = {61:291, 185:409, 40:270, 39:269, 37:267, 0:0, 146:375, 91:321, 181:405, 84:314, 17:17,
            78:308, 191:415, 80:310, 81:311, 82:312, 13:13, 95:324, 88:318, 178:402, 87:317, 14:14}
LIP_PAIR.update({v: k for k, v in list(LIP_PAIR.items())})
points = []
for k, idx in enumerate(LIPS):   points.append((2 * k, 2, LIPS.index(LIP_PAIR[idx])))
for k in range(6):               points.append((80 + 3 * k, 3, 40 + (k ^ 1)))
for k in range(21):              points.append((98 + 3 * k, 3, 40 + 6 + 21 + k))
for k in range(21):              points.append((161 + 3 * k, 3, 40 + 6 + k))
D = 224
M = np.zeros((D, D), np.float32); Dxy = np.zeros(D, np.float32); mx = np.zeros(D, np.float32); my = np.zeros(D, np.float32)
J = np.zeros((D, D), np.float32)
for col, n, partner in points:
    pcol = points[partner][0]
    M[col, pcol] = -1.0; M[col + 1, pcol + 1] = 1.0
    if n == 3: M[col + 2, pcol + 2] = 1.0
    Dxy[col] = Dxy[col + 1] = 1.0; mx[col] = 1.0; my[col + 1] = 1.0
    J[col, col + 1] = 1.0; J[col + 1, col] = -1.0
assert np.allclose(M @ M, np.eye(D))
LH = np.zeros(D, np.float32); LH[98:161] = 1.0
RH = np.zeros(D, np.float32); RH[161:224] = 1.0
M_tf, Dxy_tf, mx_tf, my_tf, J_tf, LH_tf, RH_tf = [tf.constant(a) for a in (M, Dxy, mx, my, J, LH, RH)]
I_tf = tf.eye(D)

def make_augment(hand_drop):
    def aug(x, label):
        x = tf.cast(x, tf.float32)
        span = tf.random.uniform([], 0.8, 1.0) * 31.0
        start = tf.random.uniform([], 0.0, 31.0 - span)
        x = tf.gather(x, tf.cast(tf.round(start + tf.linspace(0.0, span, 32)), tf.int32))
        x = tf.where(tf.random.uniform([]) < 0.5, tf.matmul(x, M_tf), x)
        th = tf.random.uniform([], -0.21, 0.21)
        x = tf.matmul(x, I_tf + (tf.cos(th) - 1.0) * tf.linalg.diag(Dxy_tf) + tf.sin(th) * J_tf)
        ax, ay = tf.random.uniform([], 0.9, 1.1), tf.random.uniform([], 0.9, 1.1)
        x = x * (1.0 + (ax - 1.0) * mx_tf + (ay - 1.0) * my_tf)
        x = x * tf.random.uniform([], 0.9, 1.1)
        x = x + tf.random.normal(tf.shape(x), stddev=0.02) * tf.cast(x != 0, tf.float32)
        if hand_drop > 0:                                            # randomly "lose" a hand in some frames
            keep_l = tf.cast(tf.random.uniform([32, 1]) > hand_drop, tf.float32)
            keep_r = tf.cast(tf.random.uniform([32, 1]) > hand_drop, tf.float32)
            x = x * (1.0 + (keep_l - 1.0) * LH_tf + (keep_r - 1.0) * RH_tf)
        return x, label
    return aug

def add_feats(x, motion):                                            # time channel (+ optional motion channels)
    t = tf.broadcast_to(tf.linspace(0.0, 1.0, 32)[None, :, None], [tf.shape(x)[0], 32, 1])
    parts = [x]
    if motion:
        both = tf.cast(tf.logical_and(x[:, 1:] != 0, x[:, :-1] != 0), tf.float32)
        parts.append(tf.pad((x[:, 1:] - x[:, :-1]) * both * 3.0, [[0, 0], [1, 0], [0, 0]]))
    return tf.concat(parts + [t], axis=-1)

def plain_ds(arr, labels, motion):
    ds = tf.data.Dataset.from_tensor_slices((arr, labels)).map(lambda x, l: (tf.cast(x, tf.float32), l))
    return ds.batch(BATCH).map(lambda x, l: (add_feats(x, motion), tf.one_hot(l, n_classes))).prefetch(tf.data.AUTOTUNE)

def build(in_dim, d):                                                # d = dropout strength (1.0 = normal)
    inp = layers.Input((32, in_dim))
    x = layers.Dense(192)(inp)
    for k in (3, 5):
        x = layers.Conv1D(192, k, padding="same")(x)
        x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x); x = layers.Dropout(0.1 * d)(x)
    for _ in range(3):
        a = layers.LayerNormalization()(x)
        a = layers.MultiHeadAttention(num_heads=4, key_dim=48, dropout=0.1 * d)(a, a)
        x = layers.Add()([x, a])
        f = layers.LayerNormalization()(x)
        f = layers.Dense(384, activation="gelu")(f); f = layers.Dropout(0.2 * d)(f); f = layers.Dense(192)(f)
        x = layers.Add()([x, f])
    x = layers.LayerNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3 * d)(x)
    return keras.Model(inp, layers.Dense(n_classes, activation="softmax")(x))

top1 = lambda p, t: (p.argmax(1) == t).mean()
top3 = lambda p, t: np.mean([t[i] in np.argsort(p[i])[-3:] for i in range(len(t))])

VARIANTS = {   # name: (hand_drop, motion, dropout strength, weight decay)
    "A control":          (0.0,  False, 1.0, 0.01),
    "B + hand dropout":   (0.15, False, 1.0, 0.01),
    "C + motion":         (0.0,  True,  1.0, 0.01),
    "D + regularisation": (0.0,  False, 1.5, 0.05),
}
Xv_m, Xt_m = (X[va].astype("float32") @ M).astype("float16"), (X[te].astype("float32") @ M).astype("float16")   # mirrored copies
steps = EPOCHS * int(np.ceil(tr.sum() / BATCH)); warm = 2 * int(np.ceil(tr.sum() / BATCH))
rows = []
for name, (hd, motion, drop, wd) in VARIANTS.items():
    SEED = 1; tag = name.split()[0]
    ds = tf.data.Dataset.from_tensor_slices((X[tr], y[tr])).shuffle(10000, seed=SEED).map(make_augment(hd), num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = ds.batch(BATCH).map(lambda x, l: (add_feats(x, motion), tf.one_hot(l, n_classes))).prefetch(tf.data.AUTOTUNE)
    val_ds, test_ds = plain_ds(X[va], yv, motion), plain_ds(X[te], yt, motion)
    keras.utils.set_random_seed(SEED)
    m = build(449 if motion else 225, drop)
    lr = keras.optimizers.schedules.CosineDecay(0.0, decay_steps=steps - warm, warmup_target=1e-3, warmup_steps=warm)
    m.compile(optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=wd),
              loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1), metrics=["accuracy"])
    ck = keras.callbacks.ModelCheckpoint(f"exp_{tag}.weights.h5", monitor="val_accuracy", mode="max", save_best_only=True, save_weights_only=True)
    t0 = time.time(); m.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, verbose=0, callbacks=[ck])
    m.load_weights(f"exp_{tag}.weights.h5")
    pv, pt = m.predict(val_ds, verbose=0), m.predict(test_ds, verbose=0)
    pv_m, pt_m = m.predict(plain_ds(Xv_m, yv, motion), verbose=0), m.predict(plain_ds(Xt_m, yt, motion), verbose=0)
    pv2, pt2 = (pv + pv_m) / 2, (pt + pt_m) / 2                      # average the video and its mirror image
    np.save(f"probs_val_{tag}.npy", pv); np.save(f"probs_test_{tag}.npy", pt)
    rows.append((name, top1(pv, yv), top1(pt, yt), top3(pt, yt), top1(pv2, yv), top1(pt2, yt)))
    print(f"{name:20s} | {(time.time()-t0)/60:4.1f} min | val {rows[-1][1]*100:.1f}% | test {rows[-1][2]*100:.1f}% | test top-3 {rows[-1][3]*100:.1f}% | with mirror averaging: val {rows[-1][4]*100:.1f}% test {rows[-1][5]*100:.1f}%", flush=True)

print("\n=== SUMMARY (A is the control; differences under about 1 point are noise) ===")
base = rows[0]
for r in rows:
    print(f"{r[0]:20s} val {r[1]*100:5.1f}% ({(r[1]-base[1])*100:+.1f}) | test {r[2]*100:5.1f}% ({(r[2]-base[2])*100:+.1f}) | mirror-avg test {r[5]*100:5.1f}%")
