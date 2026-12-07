import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.utils.class_weight import compute_class_weight

from src.config import (
    PROCESSED_DIR, DATASET_FILE, SPLIT_FILE, MODEL_FILE, HISTORY_FILE,
    GLOBAL_BINS, LOCAL_BINS, RANDOM_SEED,
)

EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 1e-4


def load_data():
    d = np.load(PROCESSED_DIR / DATASET_FILE)
    G = d["global_view"][..., None].astype("float32")
    L = d["local_view"][..., None].astype("float32")
    return G, L, d["label"]


# scaled down version of astronet's cnn columns and approach
def tower(x, filters_list, kernel=5, pool=5, stride=2):
    for f in filters_list:
        x = layers.Conv1D(f, kernel, padding="same", activation="relu")(x)
        x = layers.Conv1D(f, kernel, padding="same", activation="relu")(x)
        x = layers.MaxPooling1D(pool, strides=stride)(x)
    return layers.Flatten()(x)


def build_model():
    g_in = layers.Input((GLOBAL_BINS, 1), name="global")
    l_in = layers.Input((LOCAL_BINS, 1), name="local")

    x = layers.Concatenate()([tower(g_in, [16, 32, 64, 128]),
                              tower(l_in, [16, 32])])
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)

    model = Model([g_in, l_in], out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.AUC(name="auc"),
                 tf.keras.metrics.AUC(curve="PR", name="auc_pr"),
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")],
    )
    return model

def make_train_dataset(G, L, y, sample_weight, batch_size, seed):
    # training data where each sample's views are randomly reversed in time
    ds = tf.data.Dataset.from_tensor_slices(
        ({"global": G, "local": L}, y, sample_weight)
    )
    ds = ds.shuffle(len(y), seed=seed, reshuffle_each_iteration=True)

    # same random time reversal as astronet's dataset_ops.py
    def flip(x, label, w):
        # one coin flip per sample thats applied to both views together
        do_flip = tf.random.uniform([]) < 0.5
        g = tf.cond(do_flip, lambda: tf.reverse(x["global"], axis=[0]), lambda: x["global"])
        l = tf.cond(do_flip, lambda: tf.reverse(x["local"], axis=[0]), lambda: x["local"])
        return {"global": g, "local": l}, label, w

    return ds.map(flip, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def main():
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    G, L, y = load_data()
    s = np.load(PROCESSED_DIR / SPLIT_FILE)
    train_i, val_i = s["train"], s["val"]

    classes = np.unique(y[train_i])
    weights = compute_class_weight("balanced", classes=classes, y=y[train_i])
    class_weight = dict(zip(classes.tolist(), weights))

    # tf.data pipelines take per-sample weights instead of class_weight
    sample_weight = np.array([class_weight[int(c)] for c in y[train_i]], dtype="float32")

    train_ds = make_train_dataset(G[train_i], L[train_i], y[train_i],
                                  sample_weight, BATCH_SIZE, RANDOM_SEED)

    model = build_model()
    model.summary()

    history = model.fit(
        train_ds,
        validation_data=([G[val_i], L[val_i]], y[val_i]),
        epochs=EPOCHS,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_auc_pr", mode="max", patience=10,
            restore_best_weights=True)],
    )

    model.save(PROCESSED_DIR / MODEL_FILE)
    np.savez(PROCESSED_DIR / HISTORY_FILE, **history.history)
    print("saved", PROCESSED_DIR / MODEL_FILE)


if __name__ == "__main__":
    main()