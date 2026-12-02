import os, numpy as np, tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, accuracy_score, f1_score

color_dir = "/kaggle/input/datasets/abdallahalidev/plantvillage-dataset/color"
WORK = "/kaggle/working"

class_names = sorted(os.listdir(color_dir))
class_to_idx = {c: i for i, c in enumerate(class_names)}
NUM_CLASSES = len(class_names)

paths, labels = [], []
for c in class_names:
    for f in sorted(os.listdir(os.path.join(color_dir, c))):
        paths.append(os.path.join(color_dir, c, f))
        labels.append(class_to_idx[c])
paths, labels = np.array(paths), np.array(labels)

train_p, temp_p, train_y, temp_y = train_test_split(
    paths, labels, test_size=0.30, stratify=labels, random_state=42)
val_p, test_p, val_y, test_y = train_test_split(
    temp_p, temp_y, test_size=0.50, stratify=temp_y, random_state=42)
np.savez(f"{WORK}/split_38.npz", train_p=train_p, train_y=train_y,
         val_p=val_p, val_y=val_y, test_p=test_p, test_y=test_y)
print("Classes:", NUM_CLASSES, "| Train:", len(train_p), "| Val:", len(val_p), "| Test:", len(test_p))

IMG_SIZE, BATCH, AUTOTUNE = (224, 224), 32, tf.data.AUTOTUNE

def load_image(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    return tf.image.resize(img, IMG_SIZE), label

augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.1),
])

def make_ds(p, y, training=False):
    ds = tf.data.Dataset.from_tensor_slices((p, y))
    if training:
        ds = ds.shuffle(len(p), seed=42)
    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE).batch(BATCH)
    if training:
        ds = ds.map(lambda x, y: (augment(x, training=True), y),
                    num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)

train_ds = make_ds(train_p, train_y, training=True)
val_ds = make_ds(val_p, val_y)
test_ds = make_ds(test_p, test_y)

w = compute_class_weight("balanced", classes=np.unique(train_y), y=train_y)
class_weights = dict(enumerate(w))

base = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3), include_top=False, weights="imagenet")
base.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))
x = layers.Rescaling(1/127.5, offset=-1)(inputs)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
model = Model(inputs, outputs)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])

cb1 = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1),
]
model.fit(train_ds, validation_data=val_ds, epochs=6,
          class_weight=class_weights, callbacks=cb1)
model.save(f"{WORK}/model38_phase1.keras")
print("Saved phase 1")

base.trainable = True
for layer in base.layers[:-80]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(2e-5),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])

cb2 = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1),
]
model.fit(train_ds, validation_data=val_ds, epochs=12,
          class_weight=class_weights, callbacks=cb2)
model.save(f"{WORK}/model38_final.keras")
print("Saved final model")

probs = model.predict(test_ds, verbose=0)
pred = np.argmax(probs, axis=1)
short = [c for c in class_names]
report = classification_report(test_y, pred, target_names=short, digits=3)
print(report)
print("Test accuracy:", round(accuracy_score(test_y, pred), 4))
print("Test macro F1:", round(f1_score(test_y, pred, average="macro"), 4))
np.save(f"{WORK}/test_pred_38.npy", pred)
with open(f"{WORK}/classification_report_38.txt", "w") as f:
    f.write(report)