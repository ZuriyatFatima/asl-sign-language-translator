# ------------------------------------------------------------
# 04  Conv1D + Transformer on all 250 words, then the same model with "new signer" augmentation.
# Needs X.npy, y.npy, signer.npy, classes.json from file 03.  Run in a Kaggle notebook with a GPU (about 25 minutes).
# Results we got (test, 4 unseen signers): Transformer 63.4% -> with augmentation 66.4% (top-3 79.2% -> 81.3%)
# ------------------------------------------------------------
import numpy as np, json, time
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

print("GPU found:", tf.config.list_physical_devices("GPU"))
X = np.load("X.npy"); y = np.load("y.npy"); signer = np.load("signer.npy")
classes = json.load(open("classes.json")); n_classes = len(classes)
EPOCHS, BATCH, SEED = 40, 256, 0

signers = np.unique(signer); np.random.RandomState(42).shuffle(signers)
test_s, val_s, train_s = signers[:4], signers[4:7], signers[7:]
tr, va, te = (np.isin(signer, s) for s in (train_s, val_s, test_s))
print("videos  train:", tr.sum(), "| validation:", va.sum(), "| test:", te.sum())

def augment(x, label):
    x = tf.cast(x, tf.float32)
    span = tf.random.uniform([], 0.8, 1.0) * 31.0
    start = tf.random.uniform([], 0.0, 31.0 - span)
    pos = start + tf.linspace(0.0, span, 32)
    x = tf.gather(x, tf.cast(tf.round(pos), tf.int32))
    x = x * tf.random.uniform([], 0.9, 1.1)
    x = x + tf.random.normal(tf.shape(x), stddev=0.02) * tf.cast(x != 0, tf.float32)
    return x, label

def add_time(x):
    t = tf.broadcast_to(tf.linspace(0.0, 1.0, 32)[None, :, None], [tf.shape(x)[0], 32, 1])
    return tf.concat([x, t], axis=-1)

def make_ds(idx, train):
    ds = tf.data.Dataset.from_tensor_slices((X[idx], y[idx]))
    if train:
        ds = ds.shuffle(10000, seed=SEED).map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda x, l: (tf.cast(x, tf.float32), l))
    return ds.batch(BATCH).map(lambda x, l: (add_time(x), tf.one_hot(l, n_classes))).prefetch(tf.data.AUTOTUNE)

train_ds, val_ds, test_ds = make_ds(tr, True), make_ds(va, False), make_ds(te, False)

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

keras.utils.set_random_seed(SEED)
model = build()
steps = EPOCHS * int(np.ceil(tr.sum() / BATCH)); warm = 2 * int(np.ceil(tr.sum() / BATCH))
lr = keras.optimizers.schedules.CosineDecay(0.0, decay_steps=steps - warm, warmup_target=1e-3, warmup_steps=warm)
model.compile(optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=0.01),
              loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1), metrics=["accuracy"])
print("parameters:", f"{model.count_params():,}")

ckpt = keras.callbacks.ModelCheckpoint("best_seed0.weights.h5", monitor="val_accuracy", mode="max",
                                       save_best_only=True, save_weights_only=True)
t0 = time.time()
hist = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, verbose=2, callbacks=[ckpt])
print(f"training time: {(time.time()-t0)/60:.1f} min")

model.load_weights("best_seed0.weights.h5")
val_p = model.predict(val_ds, verbose=0); test_p = model.predict(test_ds, verbose=0)
yv, yt = y[va], y[te]
top1 = lambda p, t: (p.argmax(1) == t).mean()
top3 = lambda p, t: np.mean([t[i] in np.argsort(p[i])[-3:] for i in range(len(t))])
print(f"\nvalidation top-1: {top1(val_p, yv)*100:.1f}%")
print(f"TEST (4 unseen signers)  top-1: {top1(test_p, yt)*100:.1f}% | top-3: {top3(test_p, yt)*100:.1f}%")
for s in test_s:
    m = signer[te] == s
    print(f"  test signer {s}: top-1 {top1(test_p[m], yt[m])*100:.1f}% on {m.sum()} videos")

model.save("model_seed0.keras"); np.save("val_probs_seed0.npy", val_p); np.save("test_probs_seed0.npy", test_p)
print("saved model_seed0.keras, val_probs_seed0.npy, test_probs_seed0.npy")

plt.plot(hist.history["accuracy"], label="train"); plt.plot(hist.history["val_accuracy"], label="validation (unseen signers)")
plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.title("Conv1D + Transformer, 250 words"); plt.legend(); plt.show()

# ======== part 2: the same model with augmentation (needs the variables from part 1) ========
# ============================================================
# CELL 3: same model, but with "new signer" augmentation (mirror, rotation, stretch)
# Uses variables from Cell 2 (X, y, signer, tr, va, te, build, add_time, ...). Run it in the same session.
# ============================================================
LIPS = [61,185,40,39,37,0,267,269,270,409,291,146,91,181,84,17,314,405,321,375,
        78,191,80,81,82,13,312,311,310,415,95,88,178,87,14,317,402,318,324,308]
LIP_PAIR = {61:291, 185:409, 40:270, 39:269, 37:267, 0:0, 146:375, 91:321, 181:405, 84:314, 17:17,
            78:308, 191:415, 80:310, 81:311, 82:312, 13:13, 95:324, 88:318, 178:402, 87:317, 14:14}
LIP_PAIR.update({v: k for k, v in list(LIP_PAIR.items())})

# list every body point with its first column and its mirror partner
points = []                                                   # (first column, number of values, partner index in this list)
for k, idx in enumerate(LIPS):   points.append((2 * k, 2, LIPS.index(LIP_PAIR[idx])))       # 40 lip points (x, y)
for k in range(6):               points.append((80 + 3 * k, 3, 40 + (k ^ 1)))                # arms: 11<->12, 13<->14, 15<->16
for k in range(21):              points.append((98 + 3 * k, 3, 40 + 6 + 21 + k))             # left hand  <-> right hand
for k in range(21):              points.append((161 + 3 * k, 3, 40 + 6 + k))                 # right hand <-> left hand

D = 224
M = np.zeros((D, D), np.float32)          # mirror: x -> -x and swap each point with its partner
Dxy = np.zeros(D, np.float32); mx = np.zeros(D, np.float32); my = np.zeros(D, np.float32)
J = np.zeros((D, D), np.float32)          # helper for rotation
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
    span = tf.random.uniform([], 0.8, 1.0) * 31.0                         # random time crop, as before
    start = tf.random.uniform([], 0.0, 31.0 - span)
    x = tf.gather(x, tf.cast(tf.round(start + tf.linspace(0.0, span, 32)), tf.int32))
    x = tf.where(tf.random.uniform([]) < 0.5, tf.matmul(x, M_tf), x)      # mirror (left-handed signer)
    th = tf.random.uniform([], -0.21, 0.21)                               # rotation, about +-12 degrees
    x = tf.matmul(x, I_tf + (tf.cos(th) - 1.0) * tf.linalg.diag(Dxy_tf) + tf.sin(th) * J_tf)
    ax, ay = tf.random.uniform([], 0.9, 1.1), tf.random.uniform([], 0.9, 1.1)
    x = x * (1.0 + (ax - 1.0) * mx_tf + (ay - 1.0) * my_tf)               # stretch x and y separately
    x = x * tf.random.uniform([], 0.9, 1.1)                               # overall size
    x = x + tf.random.normal(tf.shape(x), stddev=0.02) * tf.cast(x != 0, tf.float32)
    return x, label

SEED2 = 1
ds2 = tf.data.Dataset.from_tensor_slices((X[tr], y[tr])).shuffle(10000, seed=SEED2).map(augment2, num_parallel_calls=tf.data.AUTOTUNE)
train_ds2 = ds2.batch(BATCH).map(lambda x, l: (add_time(x), tf.one_hot(l, n_classes))).prefetch(tf.data.AUTOTUNE)

keras.utils.set_random_seed(SEED2)
model2 = build()
lr2 = keras.optimizers.schedules.CosineDecay(0.0, decay_steps=steps - warm, warmup_target=1e-3, warmup_steps=warm)
model2.compile(optimizer=keras.optimizers.AdamW(learning_rate=lr2, weight_decay=0.01),
               loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1), metrics=["accuracy"])
ckpt2 = keras.callbacks.ModelCheckpoint("best_aug.weights.h5", monitor="val_accuracy", mode="max",
                                        save_best_only=True, save_weights_only=True)
t0 = time.time()
hist2 = model2.fit(train_ds2, validation_data=val_ds, epochs=EPOCHS, verbose=2, callbacks=[ckpt2])
print(f"training time: {(time.time()-t0)/60:.1f} min")

model2.load_weights("best_aug.weights.h5")
val_p2 = model2.predict(val_ds, verbose=0); test_p2 = model2.predict(test_ds, verbose=0)
print(f"\nBEFORE (Cell 2)  validation: {top1(val_p, yv)*100:.1f}% | test top-1: {top1(test_p, yt)*100:.1f}% | test top-3: {top3(test_p, yt)*100:.1f}%")
print(f"AFTER  (augment) validation: {top1(val_p2, yv)*100:.1f}% | test top-1: {top1(test_p2, yt)*100:.1f}% | test top-3: {top3(test_p2, yt)*100:.1f}%")
for s in test_s:
    m = signer[te] == s
    print(f"  test signer {s}: before {top1(test_p[m], yt[m])*100:.1f}% -> after {top1(test_p2[m], yt[m])*100:.1f}%")
ev, et = (val_p + val_p2) / 2, (test_p + test_p2) / 2
print(f"ENSEMBLE of both  validation: {top1(ev, yv)*100:.1f}% | test top-1: {top1(et, yt)*100:.1f}% | test top-3: {top3(et, yt)*100:.1f}%")

model2.save("model_aug.keras"); np.save("val_probs_aug.npy", val_p2); np.save("test_probs_aug.npy", test_p2)
print("saved model_aug.keras, val_probs_aug.npy, test_probs_aug.npy")
