# ============================================================
# CELL 4 (standalone): FINAL MODEL = ensemble of 3 augmented models trained on 17 signers
# Works after a session restart: it only needs X.npy, y.npy, signer.npy, classes.json in /kaggle/working.
# Each model is saved when finished; re-running the cell skips models that already exist.
# ============================================================
import numpy as np, json, time, os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("GPU found:", tf.config.list_physical_devices("GPU"))
X = np.load("X.npy"); y = np.load("y.npy"); signer = np.load("signer.npy")
classes = json.load(open("classes.json")); n_classes = len(classes)
EPOCHS, BATCH = 40, 256
SEEDS = [10, 11, 12]

# ---- same signer split as before: 14 train / 3 validation / 4 test ----
signers = np.unique(signer); np.random.RandomState(42).shuffle(signers)
test_s, val_s, train_s = signers[:4], signers[4:7], signers[7:]
tr, va, te = (np.isin(signer, s) for s in (train_s, val_s, test_s))
trva = tr | va
yt = y[te]
print("training on", trva.sum(), "videos from", len(np.unique(signer[trva])), "signers | test:", te.sum(), "videos")

# ---- the "new signer" augmentation (mirror, rotation, stretch, crop, noise) ----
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
assert np.allclose(M @ M, np.eye(D)), "mirror must undo itself"
M_tf, Dxy_tf, mx_tf, my_tf, J_tf = [tf.constant(a) for a in (M, Dxy, mx, my, J)]
I_tf = tf.eye(D)

def augment2(x, label):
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
    return x, label

def add_time(x):                                                  # tell the model which frame is which (0 -> 1)
    t = tf.broadcast_to(tf.linspace(0.0, 1.0, 32)[None, :, None], [tf.shape(x)[0], 32, 1])
    return tf.concat([x, t], axis=-1)

test_ds = (tf.data.Dataset.from_tensor_slices((X[te], y[te])).map(lambda x, l: (tf.cast(x, tf.float32), l))
           .batch(BATCH).map(lambda x, l: (add_time(x), tf.one_hot(l, n_classes))).prefetch(tf.data.AUTOTUNE))

# ---- the Conv1D + Transformer model (identical to Cell 2) ----
def build():
    inp = layers.Input((32, 225))
    x = layers.Dense(192)(inp)
    for k in (3, 5):
        x = layers.Conv1D(192, k, padding="same")(x)
        x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x); x = layers.Dropout(0.1)(x)
    for _ in range(3):
        a = layers.LayerNormalization()(x)
        a = layers.MultiHeadAttention(num_heads=4, key_dim=48, dropout=0.1)(a, a)
        x = layers.Add()([x, a])
        f = layers.LayerNormalization()(x)
        f = layers.Dense(384, activation="gelu")(f); f = layers.Dropout(0.2)(f); f = layers.Dense(192)(f)
        x = layers.Add()([x, f])
    x = layers.LayerNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    return keras.Model(inp, layers.Dense(n_classes, activation="softmax")(x))

top1 = lambda p, t: (p.argmax(1) == t).mean()
top3 = lambda p, t: np.mean([t[i] in np.argsort(p[i])[-3:] for i in range(len(t))])

# ---- train the 3 final models ----
final_steps = EPOCHS * int(np.ceil(trva.sum() / BATCH)); final_warm = 2 * int(np.ceil(trva.sum() / BATCH))
test_probs = []
for s in SEEDS:
    path = f"model_final_s{s}.keras"
    if os.path.exists(path):
        print("seed", s, "already trained, loading", path); m = keras.models.load_model(path)
    else:
        ds = tf.data.Dataset.from_tensor_slices((X[trva], y[trva])).shuffle(10000, seed=s).map(augment2, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(BATCH).map(lambda x, l: (add_time(x), tf.one_hot(l, n_classes))).prefetch(tf.data.AUTOTUNE)
        keras.utils.set_random_seed(s)
        m = build()
        lr_s = keras.optimizers.schedules.CosineDecay(0.0, decay_steps=final_steps - final_warm, warmup_target=1e-3, warmup_steps=final_warm)
        m.compile(optimizer=keras.optimizers.AdamW(learning_rate=lr_s, weight_decay=0.01),
                  loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1), metrics=["accuracy"])
        t0 = time.time()
        m.fit(ds, epochs=EPOCHS, verbose=0)
        m.save(path); print(f"seed {s} trained in {(time.time()-t0)/60:.1f} min and saved to {path}")
    p = m.predict(test_ds, verbose=0); test_probs.append(p)
    print(f"  seed {s}: test top-1 {top1(p, yt)*100:.1f}% | top-3 {top3(p, yt)*100:.1f}%")

ens = np.mean(test_probs, axis=0)
print(f"\nFINAL ENSEMBLE of {len(SEEDS)} models on 4 unseen signers: top-1 {top1(ens, yt)*100:.1f}% | top-3 {top3(ens, yt)*100:.1f}%")
for sg in test_s:
    mk = signer[te] == sg
    xs = X[te][mk].astype("float32")
    hands = (np.abs(xs[:, :, 98:161]).sum(2) > 0).mean(), (np.abs(xs[:, :, 161:224]).sum(2) > 0).mean()
    print(f"  signer {sg}: top-1 {top1(ens[mk], yt[mk])*100:.1f}% | frames with left hand {hands[0]*100:.0f}%, right hand {hands[1]*100:.0f}%")
np.save("test_probs_final.npy", ens)
