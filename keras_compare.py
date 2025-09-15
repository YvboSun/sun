import os, argparse, math, json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models

# ----------------------------
# Models
# ----------------------------
def build_alexnet(num_classes, input_shape=(224,224,3)):
    inputs = keras.Input(shape=input_shape)
    x = layers.Conv2D(96, (11,11), strides=4, activation='relu', padding='valid')(inputs)
    x = layers.MaxPool2D((3,3), strides=2)(x)
    x = layers.Conv2D(256, (5,5), padding='same', activation='relu')(x)
    x = layers.MaxPool2D((3,3), strides=2)(x)
    x = layers.Conv2D(384, (3,3), padding='same', activation='relu')(x)
    x = layers.Conv2D(384, (3,3), padding='same', activation='relu')(x)
    x = layers.Conv2D(256, (3,3), padding='same', activation='relu')(x)
    x = layers.MaxPool2D((3,3), strides=2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(4096, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(4096, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inputs, outputs, name="AlexNet")

def conv_block(x, filters, stride=1):
    y = layers.Conv2D(filters, 3, strides=stride, padding='same', use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.ReLU()(y)
    y = layers.Conv2D(filters, 3, strides=1, padding='same', use_bias=False)(y)
    y = layers.BatchNormalization()(y)
    if stride != 1 or x.shape[-1] != filters:
        x = layers.Conv2D(filters, 1, strides=stride, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x)
    y = layers.Add()([x, y])
    y = layers.ReLU()(y)
    return y

def build_resnet18(num_classes, input_shape=(224,224,3)):
    inputs = keras.Input(shape=input_shape)
    x = layers.Conv2D(64, 7, strides=2, padding='same', use_bias=False)(inputs)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = layers.MaxPool2D(3, strides=2, padding='same')(x)
    # 2,2,2,2 blocks
    for _ in range(2): x = conv_block(x, 64, stride=1)
    x = conv_block(x, 128, stride=2); x = conv_block(x, 128, stride=1)
    x = conv_block(x, 256, stride=2); x = conv_block(x, 256, stride=1)
    x = conv_block(x, 512, stride=2); x = conv_block(x, 512, stride=1)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inputs, outputs, name="ResNet18")

def build_vgg16(num_classes, input_shape=(224,224,3), pretrained=True, freeze=False):
    base = keras.applications.VGG16(include_top=False, weights='imagenet' if pretrained else None,
                                    input_shape=input_shape)
    if freeze:
        base.trainable = False
    inputs = keras.Input(shape=input_shape)
    x = keras.applications.vgg16.preprocess_input(inputs)
    x = base(x, training=not freeze)
    x = layers.Flatten()(x)
    x = layers.Dense(4096, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(4096, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inputs, outputs, name="VGG16")

# ----------------------------
# Data
# ----------------------------
def make_datasets(data_root, img_size, batch_size, val_subdir='val'):
    train_ds = keras.preprocessing.image_dataset_from_directory(
        os.path.join(data_root, "train"), image_size=(img_size, img_size),
        batch_size=batch_size, label_mode="int", shuffle=True)
    val_ds = keras.preprocessing.image_dataset_from_directory(
        os.path.join(data_root, val_subdir), image_size=(img_size, img_size),
        batch_size=batch_size, label_mode="int", shuffle=False)
    class_names = train_ds.class_names
    AUTOTUNE = tf.data.AUTOTUNE
    norm = keras.layers.Rescaling(1./255)
    aug  = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomBrightness(factor=0.1),
        layers.RandomContrast(0.1),
    ])
    train_ds = train_ds.map(lambda x,y: (aug(norm(tf.cast(x, tf.float32))), y)).cache().shuffle(1000).prefetch(AUTOTUNE)
    val_ds   = val_ds.map(lambda x,y: (norm(tf.cast(x, tf.float32)), y)).cache().prefetch(AUTOTUNE)
    return train_ds, val_ds, class_names

# ----------------------------
# Metrics (macro)
# ----------------------------
def macro_metrics(model, ds, num_classes):
    y_true, y_pred = [], []
    for xb, yb in ds:
        pb = model.predict(xb, verbose=0)
        y_true.append(yb.numpy()); y_pred.append(np.argmax(pb, axis=1))
    y_true = np.concatenate(y_true); y_pred = np.concatenate(y_pred)

    cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=num_classes).numpy()
    # per-class metrics
    precisions, recalls, specs, f1s = [], [], [], []
    for i in range(num_classes):
        TP = cm[i,i]
        FP = cm[:,i].sum() - TP
        FN = cm[i,:].sum() - TP
        TN = cm.sum() - (TP+FP+FN)
        prec = TP / (TP+FP) if (TP+FP)>0 else 0.0
        rec  = TP / (TP+FN) if (TP+FN)>0 else 0.0
        spe  = TN / (TN+FP) if (TN+FP)>0 else 0.0
        f1   = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0.0
        precisions.append(prec); recalls.append(rec); specs.append(spe); f1s.append(f1)
    acc = (np.trace(cm) / cm.sum()) if cm.sum()>0 else 0.0
    return {
        "Pre": 100*float(np.mean(precisions)),
        "Sen": 100*float(np.mean(recalls)),
        "Spe": 100*float(np.mean(specs)),
        "F1":  100*float(np.mean(f1s)),
        "Acc": 100*float(acc)
    }

# ----------------------------
# Train/Eval
# ----------------------------
def compile_fit(model, train_ds, val_ds, epochs, lr, class_weights=None):
    model.compile(optimizer=keras.optimizers.AdamW(lr),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    cb = [
        keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.3, verbose=1),
        keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True, verbose=1)
    ]
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                     class_weight=class_weights, callbacks=cb, verbose=2)
    return hist

def param_count(model):
    return int(np.sum([np.prod(v.shape) for v in model.trainable_weights + model.non_trainable_weights]))

# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--models", nargs="+", default=["alexnet","vgg16","resnet18"])
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--use_imagenet_on_vgg16", action="store_true")
    ap.add_argument("--freeze_vgg16", action="store_true")
    ap.add_argument("--val_subdir", default="val")
    ap.add_argument("--use_class_weights", action="store_true", help="类别不均衡时启用")
    ap.add_argument("--outdir", default="./tf_runs")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    train_ds, val_ds, class_names = make_datasets(args.data_root, args.img_size, args.batch_size, args.val_subdir)
    num_classes = len(class_names)

    # class weights (optional, for imbalance)
    class_weights = None
    if args.use_class_weights:
        counts = np.zeros(num_classes, dtype=np.int64)
        for _, yb in train_ds.unbatch().map(lambda x,y:y).as_numpy_iterator():
            counts[yb] += 1
        weights = counts.sum() / (counts + 1e-6) / num_classes
        class_weights = {i: float(w) for i,w in enumerate(weights)}

    summary = []
    for name in args.models:
        name = name.lower()
        if name == "alexnet":
            model = build_alexnet(num_classes, (args.img_size, args.img_size, 3))
        elif name == "resnet18":
            model = build_resnet18(num_classes, (args.img_size, args.img_size, 3))
        elif name == "vgg16":
            model = build_vgg16(num_classes, (args.img_size, args.img_size, 3),
                                pretrained=args.use_imagenet_on_vgg16,
                                freeze=args.freeze_vgg16)
        else:
            raise ValueError(f"Unknown model: {name}")

        compile_fit(model, train_ds, val_ds, args.epochs, args.lr, class_weights)
        mets = macro_metrics(model, val_ds, num_classes)
        params_m = round(param_count(model)/1e6, 2)
        print(f"{name}: Params(M)={params_m} | Pre={mets['Pre']:.2f} Sen={mets['Sen']:.2f} Spe={mets['Spe']:.2f} F1={mets['F1']:.2f} Acc={mets['Acc']:.2f}")

        # save
        model.save(os.path.join(args.outdir, f"{name}.keras"))
        with open(os.path.join(args.outdir, f"{name}_metrics.json"), "w", encoding="utf-8") as f:
            json.dump({"model": name, "params_m": params_m, **mets}, f, ensure_ascii=False, indent=2)
        summary.append({"Model": name, "Params(M)": params_m, **mets})

    # CSV summary
    import csv
    csv_path = os.path.join(args.outdir, "summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Model","Params(M)","Pre","Sen","Spe","F1","Acc"])
        w.writeheader()
        for row in summary:
            w.writerow(row)
    print(f"Saved summary to {csv_path}")
    print("Classes:", class_names)

if __name__ == "__main__":
    main()
