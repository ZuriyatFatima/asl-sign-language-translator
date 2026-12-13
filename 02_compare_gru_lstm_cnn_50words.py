# ============================================================
# 02  Compare GRU, LSTM and 1D-CNN on the 50-word data; split by SIGNER (14 train / 3 validation / 4 test)
# Needs: X50.npy, y50.npy, signer50.npy, classes50.json from file 01.   Run in a Kaggle notebook (GPU optional).
# Result we got (test, 4 unseen signers): GRU 49.2%, LSTM 57.9%, 1D-CNN 62.3% (best)
# ============================================================
import numpy as np, random, json
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, GRU, LSTM, Dense, Dropout, Conv1D, MaxPooling1D, GlobalAveragePooling1D
from tensorflow.keras.callbacks import EarlyStopping

X = np.load("X50.npy"); y = np.load("y50.npy"); signer = np.load("signer50.npy")
classes = json.load(open("classes50.json")); n_classes = len(classes)
MAX_EPOCHS, COPIES = 25, 1

# ---- 1. split by signer: 14 train / 3 validation / 4 test ----
signers = np.unique(signer)
np.random.RandomState(42).shuffle(signers)
test_s, val_s, train_s = signers[:4], signers[4:7], signers[7:]
tr, va, te = (np.isin(signer, s) for s in (train_s, val_s, test_s))
print("videos  train:", tr.sum(), "| validation:", va.sum(), "| test:", te.sum())

# ---- 2. augmentation (training videos only) ----
def augment(seq):
    seq = seq.copy()
    seq = seq + np.random.normal(0, 0.02, seq.shape) * (seq != 0)     # small noise on real points
    seq = seq * random.uniform(0.9, 1.1)                              # slightly bigger / smaller
    n = int(30 * random.uniform(0.8, 1.0))                            # random 80-100% of the video...
    start = random.randint(0, 30 - n)
    idx = np.linspace(0, n - 1, 30).astype(int)                       # ...stretched back to 30 frames
    return seq[start:start + n][idx]

random.seed(0); np.random.seed(0)
Xtr, ytr = list(X[tr]), list(y[tr])
for seq, label in zip(X[tr], y[tr]):
    for _ in range(COPIES):
        Xtr.append(augment(seq)); ytr.append(label)
Xtr, ytr = np.array(Xtr), np.array(ytr)

# ---- 3. the three models ----
def gru():
    return Sequential([Input(shape=(30, 225)), GRU(64, return_sequences=True), GRU(32),
                       Dense(64, activation="relu"), Dropout(0.3), Dense(n_classes, activation="softmax")])
def lstm():
    return Sequential([Input(shape=(30, 225)), LSTM(64, return_sequences=True), LSTM(32),
                       Dense(64, activation="relu"), Dropout(0.3), Dense(n_classes, activation="softmax")])
def cnn():
    return Sequential([Input(shape=(30, 225)), Conv1D(64, 3, padding="same", activation="relu"), MaxPooling1D(2),
                       Conv1D(128, 3, padding="same", activation="relu"), GlobalAveragePooling1D(),
                       Dense(64, activation="relu"), Dropout(0.3), Dense(n_classes, activation="softmax")])

results, models, histories = {}, {}, {}
for name, build in [("GRU", gru), ("LSTM", lstm), ("1D-CNN", cnn)]:
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(0)
    m = build()
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    stop = EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True)   # keeps the BEST weights
    h = m.fit(Xtr, ytr, validation_data=(X[va], y[va]), epochs=MAX_EPOCHS, batch_size=64, verbose=0, callbacks=[stop])
    val_acc = max(h.history["val_accuracy"])
    test_acc = m.evaluate(X[te], y[te], verbose=0)[1]
    results[name] = (val_acc, test_acc); models[name] = m; histories[name] = h
    print(f"{name:7s} | epochs run: {len(h.history['loss']):2d} | validation acc: {val_acc*100:.1f}% | test acc (unseen signers): {test_acc*100:.1f}%")

# ---- 4. pick the winner by VALIDATION accuracy, then report its TEST accuracy ----
best = max(results, key=lambda k: results[k][0])
print(f"\nBest model: {best} | final test accuracy on 4 unseen signers: {results[best][1]*100:.1f}%")
models[best].save("best_model_50words.keras")
print("saved best_model_50words.keras")

h = histories[best].history
plt.plot(h["accuracy"], label="train"); plt.plot(h["val_accuracy"], label="validation (unseen signers)")
plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.title(best); plt.legend(); plt.show()
