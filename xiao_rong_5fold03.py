# 5fold_freq_only_cv_with_CI_and_resources.py
# -*- coding: utf-8 -*-
"""
5-Fold CV for Frequency-only model
Outputs per-fold metrics (accuracy/precision/recall/f1/roc_auc),
five headline metrics (Pre%, Sen%, Spe%, F1_weighted, Acc%),
per-class sens/spec, Params/MACs/FLOPs/latency,
and prints/saves mean ± std ± 95% CI (t, df=4).
"""
import os, time
from math import sqrt
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from scipy.signal import welch
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score, average_precision_score,
                             precision_recall_curve, roc_curve, auc)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

# ---- config ----
DATA_PATH = "/mnt/f/Cardiac project/Cardiac project_new_PhysioNet 2015_08/Cardiac_PPG_10s_segmented.pkl"
BASE_DIR = "results_freq_only_5fold"
os.makedirs(BASE_DIR, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5
EPOCHS = 60
BATCH_SIZE = 60
LR = 5e-4
SAVE_PLOTS = True

# ---- GPU configure (optional) ----
def configure_gpu():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for g in gpus:
                tf.config.experimental.set_memory_growth(g, True)
            tf.config.set_visible_devices(gpus[0], 'GPU')
            print("Using GPU:", gpus[0])
        except RuntimeError as e:
            print(e)
    else:
        print("No GPU detected, using CPU.")
configure_gpu()
tf.keras.backend.clear_session()

# ---- helper metrics ----
def sens_spec_macro(y_true, y_pred, num_classes=4):
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
    sens_list, spec_list = [], []
    total = cm.sum()
    for i in range(num_classes):
        TP = cm[i, i]
        FN = cm[i, :].sum() - TP
        FP = cm[:, i].sum() - TP
        TN = total - TP - FN - FP
        sens = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        spec = TN / (TN + FP) if (TN + FP) > 0 else 0.0
        sens_list.append(sens); spec_list.append(spec)
    return float(np.mean(sens_list)), float(np.mean(spec_list)), sens_list, spec_list

def compute_five_metrics(y_true_classes, y_pred_classes):
    pre_macro = precision_score(y_true_classes, y_pred_classes, average='macro', zero_division=0)
    sen_macro, spe_macro, _, _ = sens_spec_macro(y_true_classes, y_pred_classes, num_classes=4)
    f1_w = f1_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
    acc = accuracy_score(y_true_classes, y_pred_classes)
    return {
        "Pre_percent":  pre_macro * 100.0,
        "Sen_percent":  sen_macro * 100.0,
        "Spe_percent":  spe_macro * 100.0,
        "F1_weighted":  f1_w,
        "Acc_percent":  acc * 100.0
    }

def mean_std_ci(x, t_crit=2.776):
    x = np.asarray(x, dtype=float)
    n = x.size
    mean = x.mean()
    std = x.std(ddof=1) if n>1 else 0.0
    se = std / sqrt(n) if n>0 else 0.0
    ci = t_crit * se
    return mean, std, ci

# ---- approximate resource estimator (rough) ----
def rough_flops_1d(model):
    macs = 0
    for l in model.layers:
        try:
            # Conv1D
            from tensorflow.keras.layers import Conv1D, Dense, LSTM, Bidirectional, MultiHeadAttention
            if isinstance(l, Conv1D):
                K = l.kernel_size[0]
                Cin = int(l.input_shape[-1])
                Cout = int(l.filters)
                T_out = int(l.output_shape[1])
                macs += T_out * K * Cin * Cout
            elif isinstance(l, Dense):
                Din = int(l.input_shape[-1])
                Dout = int(l.units)
                macs += Din * Dout
            elif isinstance(l, LSTM):
                T = int(l.input_shape[1])
                D = int(l.input_shape[-1])
                H = int(l.units)
                macs += T * 4 * (D * H + H * H)
            elif isinstance(l, tf.keras.layers.Bidirectional):
                T = int(l.input_shape[1])
                D = int(l.input_shape[-1])
                H = int(l.layer.units)
                macs += 2 * T * 4 * (D * H + H * H)
            elif isinstance(l, tf.keras.layers.MultiHeadAttention) or type(l).__name__ == "MultiHeadAttention":
                cfg = l.get_config()
                heads = int(cfg.get('num_heads', 4))
                d_k = int(cfg.get('key_dim', 32))
                T = None
                try:
                    T = int(l.output_shape[1])
                except Exception:
                    T = 128
                d_model = heads * d_k
                macs += (T * T * d_k * heads) + (T * d_model * d_model)
        except Exception:
            continue
    flops = 2 * macs
    return int(macs), int(flops)

@tf.function
def _warm_infer(model, inputs):
    return model(inputs, training=False)

def measure_latency(model, example_input, warmup=6, iters=20):
    # example_input is a numpy array or tf tensor shaped (1, ...).
    inp = tf.convert_to_tensor(example_input)
    for _ in range(warmup):
        _ = _warm_infer(model, inp)
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = _warm_infer(model, inp)
    t1 = time.perf_counter()
    return (t1 - t0) / iters

# ---- data load and PSD ----
print("Loading data:", DATA_PATH)
data = pd.read_pickle(DATA_PATH)
signals = [np.array(s) for s in data['signals']]
labels = data['output_label']
label_to_int = {'Bradycardia':0,'Ventricular_Flutter_Fib':1,'Tachycardia':2,'Ventricular_Tachycardia':3}
y_all_int = np.array([label_to_int[l] for l in labels])
y_all_onehot = to_categorical(y_all_int, num_classes=4)
seq_len = 2500
time_domain_data = np.array([np.array(s) for s in signals])[..., np.newaxis]

def compute_psd(segments, fs=250, nperseg=512, noverlap=256):
    psds = []
    for seg in segments:
        f, Pxx = welch(seg, fs=fs, nperseg=nperseg, noverlap=noverlap)
        psds.append(Pxx)
    return np.stack(psds), f

psds, freqs = compute_psd([s.squeeze() for s in time_domain_data], fs=250, nperseg=512, noverlap=256)
frequency_domain_data = np.log1p(psds)[..., np.newaxis]   # shape (N, F, 1)
print("[ALL] time:", time_domain_data.shape, "freq:", frequency_domain_data.shape)

# ---- build frequency-only model (reuse your architecture) ----
from tensorflow.keras.layers import Input, Conv1D, BatchNormalization, MaxPooling1D, Dropout, Activation, Add, \
    Dense, Flatten, LayerNormalization, Bidirectional, LSTM, MultiHeadAttention, Reshape, GlobalAveragePooling1D

def build_frequency_model(input_shape, num_classes=4, d_model=128, num_heads=4, dropout_rate=0.2):
    inputs = Input(shape=input_shape)
    x = tf.keras.layers.Lambda(lambda x: tf.math.atan(x))(inputs)
    ssm = tf.keras.layers.Lambda(lambda x: tf.matmul(x, x, transpose_b=True))(x)

    # Initial Conv1D and Residual Blocks
    x = Conv1D(64, kernel_size=10, padding='causal', activation='relu')(ssm)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=4)(x)
    x = Dropout(0.2)(x)

    # First Residual Block
    residual = Conv1D(64, kernel_size=10, padding='same')(x)
    residual = BatchNormalization()(residual)
    residual = Activation('relu')(residual)
    residual = Conv1D(64, kernel_size=10, padding='same')(residual)
    residual = BatchNormalization()(residual)
    x = Add()([x, residual])  # Residual connection

    x = Conv1D(64, kernel_size=10, padding='causal', activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=4)(x)
    x = Dropout(0.2)(x)

    # Second Residual Block
    residual = Conv1D(64, kernel_size=10, padding='same')(x)
    residual = BatchNormalization()(residual)
    residual = Activation('relu')(residual)
    residual = Conv1D(64, kernel_size=10, padding='same')(residual)
    residual = BatchNormalization()(residual)
    x = Add()([x, residual])  # Residual connection

    x = Conv1D(64, kernel_size=10, padding='causal', activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=4)(x)
    x = Dropout(0.2)(x)

    attention_out = MultiHeadAttention(num_heads=num_heads, key_dim=d_model)(x, x)
    x = LayerNormalization()(attention_out + x)
    x = Conv1D(128, kernel_size=1, activation='relu')(x)
    x = Bidirectional(LSTM(64, return_sequences=True))(x)
    x = Dropout(dropout_rate)(x)
    x = Bidirectional(LSTM(32, return_sequences=False))(x)
    x = Dense(d_model, activation='relu')(x)
    x = Dropout(dropout_rate)(x)
    logits = Dense(num_classes, activation='softmax')(x)
    model = tf.keras.models.Model(inputs=inputs, outputs=logits)
    model.compile(optimizer=Adam(LR), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# ---- 5-fold CV ----
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
fold_results = []
all_fold_preds = []
all_fold_trues = []

for fold_idx, (train_val_idx, test_idx) in enumerate(skf.split(frequency_domain_data, y_all_int), start=1):
    print(f"\n===== Fold {fold_idx}/{N_SPLITS} =====")
    # create internal val from train_val
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    tr_idx_sub, va_idx_sub = next(sss_val.split(train_val_idx, y_all_int[train_val_idx]))
    train_idx = train_val_idx[tr_idx_sub]
    val_idx = train_val_idx[va_idx_sub]

    Xtr = frequency_domain_data[train_idx]; Xva = frequency_domain_data[val_idx]; Xte = frequency_domain_data[test_idx]
    ytr = to_categorical(y_all_int[train_idx], num_classes=4)
    yva = to_categorical(y_all_int[val_idx], num_classes=4)
    yte = to_categorical(y_all_int[test_idx], num_classes=4)

    # class weights (from train)
    from sklearn.utils.class_weight import compute_class_weight
    cls = np.unique(y_all_int[train_idx])
    cw = compute_class_weight('balanced', classes=cls, y=y_all_int[train_idx])
    class_weights_dict = {int(c): float(w) for c,w in zip(cls, cw)}

    fold_dir = os.path.join(BASE_DIR, f"fold_{fold_idx}")
    os.makedirs(fold_dir, exist_ok=True)

    model = build_frequency_model(Xtr.shape[1:])
    # warm build (ensure input shapes ready for rough flops)
    _ = model(tf.zeros((1,)+Xtr.shape[1:], dtype=tf.float32), training=False)

    # callbacks
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=10, mode='min')
    ckpt_path = os.path.join(fold_dir, "best.h5")
    checkpoint = tf.keras.callbacks.ModelCheckpoint(ckpt_path, monitor='val_accuracy', save_best_only=True, mode='max')
    early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', mode='min', patience=15, restore_best_weights=True)

    hist = model.fit(Xtr, ytr,
                     validation_data=(Xva, yva),
                     epochs=EPOCHS, batch_size=BATCH_SIZE,
                     class_weight=class_weights_dict,
                     callbacks=[reduce_lr, early_stop, checkpoint],
                     verbose=1)

    # load best
    try:
        model.load_weights(ckpt_path)
    except Exception:
        pass

    # evaluate
    test_loss, test_acc = model.evaluate(Xte, yte, verbose=0)
    y_pred = model.predict(Xte, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(yte, axis=1)

    # metrics
    acc = accuracy_score(y_true_classes, y_pred_classes)
    prec = precision_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
    rec = recall_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
    f1v = f1_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
    try:
        aucw = roc_auc_score(yte, y_pred, average='weighted', multi_class='ovr')
    except Exception:
        aucw = np.nan

    sens_list, spec_list, macro_sens, macro_spec = sens_spec_macro(y_true_classes, y_pred_classes, 4)
    five = compute_five_metrics(y_true_classes, y_pred_classes)

    P = model.count_params()
    macs, flops = rough_flops_1d(model)
    # latency measure on single sample
    example_input = Xte[:1]
    lat = measure_latency(model, example_input, warmup=6, iters=20)

    # save metrics for this fold
    row = {
        "fold": fold_idx,
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1v, "roc_auc": aucw,
        "macro_sensitivity": macro_sens, "macro_specificity": macro_spec,
        "params": int(P), "macs": int(macs), "flops": int(flops), "latency_sec": float(lat),
        "Pre_percent": five["Pre_percent"], "Sen_percent": five["Sen_percent"],
        "Spe_percent": five["Spe_percent"], "F1_weighted": five["F1_weighted"], "Acc_percent": five["Acc_percent"],
        "sens_per_class": sens_list, "spec_per_class": spec_list
    }
    fold_results.append(row)
    all_fold_preds.append(y_pred_classes)
    all_fold_trues.append(y_true_classes)

    # save per-fold csv & plots
    pd.DataFrame([row]).to_csv(os.path.join(fold_dir, "fold_metrics.csv"), index=False)

    if SAVE_PLOTS:
        # save training curves
        plt.figure(figsize=(10,4))
        plt.subplot(1,2,1)
        plt.plot(hist.history.get('accuracy', []), label='train_acc')
        plt.plot(hist.history.get('val_accuracy', []), label='val_acc')
        plt.legend(); plt.title('Accuracy')
        plt.subplot(1,2,2)
        plt.plot(hist.history.get('loss', []), label='train_loss')
        plt.plot(hist.history.get('val_loss', []), label='val_loss')
        plt.legend(); plt.title('Loss')
        plt.tight_layout()
        plt.savefig(os.path.join(fold_dir, "train_val_curves.png"), dpi=300, bbox_inches='tight')
        plt.close()

        # confusion matrix
        cm = confusion_matrix(y_true_classes, y_pred_classes)
        disp = tf.compat.v1.keras.utils.plot_model if False else None  # placeholder no-op
        fig, ax = plt.subplots(figsize=(5,5))
        from sklearn.metrics import ConfusionMatrixDisplay
        ConfusionMatrixDisplay(cm, display_labels=['Brady','V_F','Tachy','V_T']).plot(ax=ax)
        plt.title(f"Confusion (fold {fold_idx})")
        fig.savefig(os.path.join(fold_dir, "confusion_matrix.png"), dpi=300, bbox_inches='tight')
        plt.close(fig)

    # clear session to avoid memory growth
    tf.keras.backend.clear_session()

# ---- after folds: aggregate ----
df = pd.DataFrame(fold_results)
df.to_csv(os.path.join(BASE_DIR, "per_fold_metrics.csv"), index=False)

# compute mean/std/95%CI for headline metrics
print("\n==== 5-Fold Summary ====\n")
headline_keys = ["accuracy","precision","recall","f1","roc_auc","macro_sensitivity","macro_specificity",
                 "Pre_percent","Sen_percent","Spe_percent","F1_weighted","Acc_percent"]
summary_rows = []
for k in headline_keys:
    vals = df[k].dropna().values
    mean, std, ci = mean_std_ci(vals)
    low, high = mean - ci, mean + ci
    print(f"{k:<18}: {mean:.4f} ± {std:.4f} | 95% CI [{low:.4f}, {high:.4f}] (±{ci:.4f})")
    summary_rows.append({
        "metric": k, "mean": float(mean), "std": float(std), "95CI_low": float(low), "95CI_high": float(high), "ci_halfwidth": float(ci)
    })

# params/mac/flops/lat means
for k in ["params","macs","flops","latency_sec"]:
    vals = df[k].values
    mean, std, ci = mean_std_ci(vals)
    print(f"{k:<18}: {mean:.1f} ± {std:.1f} | 95% CI [{mean-ci:.1f}, {mean+ci:.1f}] (±{ci:.1f})")
    summary_rows.append({"metric":k, "mean":float(mean), "std":float(std), "95CI_low":float(mean-ci),"95CI_high":float(mean+ci),"ci_halfwidth":float(ci)})

# per-class sens/spec summary
class_names = ['Bradycardia','Ventricular_Flutter_Fib','Tachycardia','Ventricular_Tachycardia']
sens_by_class = {n: [] for n in class_names}
spec_by_class = {n: [] for n in class_names}
for r in fold_results:
    s = r["sens_per_class"]; sp = r["spec_per_class"]
    for i, n in enumerate(class_names):
        sens_by_class[n].append(s[i]); spec_by_class[n].append(sp[i])

for n in class_names:
    mean, std, ci = mean_std_ci(np.array(sens_by_class[n]))
    print(f"Sensitivity[{n}]: {mean:.4f} ± {std:.4f} | 95% CI [{mean-ci:.4f}, {mean+ci:.4f}] (±{ci:.4f})")
    summary_rows.append({"metric":f"sens_{n}", "mean":float(mean), "std":float(std), "95CI_low":float(mean-ci), "95CI_high":float(mean+ci)})
    mean, std, ci = mean_std_ci(np.array(spec_by_class[n]))
    print(f"Specificity[{n}]: {mean:.4f} ± {std:.4f} | 95% CI [{mean-ci:.4f}, {mean+ci:.4f}] (±{ci:.4f})")
    summary_rows.append({"metric":f"spec_{n}", "mean":float(mean), "std":float(std), "95CI_low":float(mean-ci), "95CI_high":float(mean+ci)})

# merge preds/trues into global confusion matrix (all test splits)
all_preds = np.concatenate(all_fold_preds, axis=0)
all_trues = np.concatenate(all_fold_trues, axis=0)
cm_all = confusion_matrix(all_trues, all_preds)
fig, ax = plt.subplots(figsize=(6,6))
from sklearn.metrics import ConfusionMatrixDisplay
ConfusionMatrixDisplay(cm_all, display_labels=['Brady','V_F','Tachy','V_T']).plot(ax=ax)
plt.title("Confusion Matrix (all test splits)")
fig.savefig(os.path.join(BASE_DIR, "confusion_matrix_5fold_all.png"), dpi=600, bbox_inches='tight')
plt.close(fig)

# save summary table
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(BASE_DIR, "summary_5fold_metrics.csv"), index=False)
print(f"\nSaved per-fold and summary results under {BASE_DIR}")
