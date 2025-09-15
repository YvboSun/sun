


import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay,
                             roc_auc_score, average_precision_score,
                             precision_recall_curve, roc_curve, auc)
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, Model
from tensorflow.keras.layers import (Input, Conv1D, BatchNormalization, MaxPooling1D, Dropout, Activation,
                                     Bidirectional, LSTM, Dense, Add, GlobalAveragePooling1D, Flatten,
                                     LayerNormalization, MultiHeadAttention, Reshape, SpatialDropout1D,
                                     AveragePooling1D, Cropping1D, Concatenate, Multiply, TimeDistributed)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint



DATA_PATH = "/mnt/f/Cardiac project/Cardiac project_new_PhysioNet 2015_08/Cardiac_PPG_10s_segmented.pkl"
OUTDIR = "tf_runs"
RUN_SINGLE_INPUT = True   #
RUN_TWO_INPUT = False     #
EPOCHS = 89
BATCH_SIZE = 80
LR = 5e-4
RANDOM_STATE = 42

# ==========================
# GPU 设置
# ==========================
def configure_gpu():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            tf.config.set_visible_devices(gpus[0], 'GPU')
            print(f"使用GPU设备: {gpus[0]}")
        except RuntimeError as e:
            print(e)
    else:
        print("警告: 未检测到可用GPU，将使用CPU")

tf.keras.backend.clear_session()
configure_gpu()

# ==========================
# 数据读取
# ==========================
os.makedirs(OUTDIR, exist_ok=True)
data = pd.read_pickle(DATA_PATH)
signals = data['signals']
labels  = data['output_label']

# 标签映射 & 一些常量
label_to_int = {'Bradycardia': 0, 'Ventricular_Flutter_Fib': 1, 'Tachycardia': 2, 'Ventricular_Tachycardia': 3}
CLASS_NAMES = ['Bradycardia', 'Ventricular_Flutter_Fib', 'Tachycardia', 'Ventricular_Tachycardia']
NUM_CLASSES = 4
SEQ_LEN = 2500

# ==========================
# 函数：准备数据（与你原版一致）
# ==========================
def prepare_data(dataset, seq_len, test_prop=0.2, val_prop=0.2, random_state=42):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_prop, random_state=random_state)
    train_index1, test_index = next(sss.split(dataset['signals'], dataset['output_label']))
    train_set, test_set = dataset.iloc[train_index1], dataset.iloc[test_index]

    val_prop_adjusted = val_prop / (1 - test_prop)
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_prop_adjusted, random_state=random_state)
    train_index2, val_index2 = next(sss_val.split(train_set['signals'], train_set['output_label']))
    train_set, val_set = train_set.iloc[train_index2], train_set.iloc[val_index2]

    train_index = train_index1[train_index2]
    val_index   = train_index1[val_index2]

    train_set.reset_index(drop=True, inplace=True)
    test_set.reset_index(drop=True, inplace=True)
    val_set.reset_index(drop=True, inplace=True)

    X_train = train_set['signals']
    X_test  = test_set['signals']
    X_val   = val_set['signals']

    Y_train = np.array([label_to_int[label] for label in train_set['output_label']])
    Y_test  = np.array([label_to_int[label] for label in test_set['output_label']])
    Y_val   = np.array([label_to_int[label] for label in val_set['output_label']])

    Y_train = to_categorical(Y_train, num_classes=NUM_CLASSES)
    Y_test  = to_categorical(Y_test,  num_classes=NUM_CLASSES)
    Y_val   = to_categorical(Y_val,   num_classes=NUM_CLASSES)

    input_train = np.array([x for x in X_train]).reshape((len(X_train), seq_len, 1))
    input_test  = np.array([x for x in X_test]).reshape((len(X_test), seq_len, 1))
    input_val   = np.array([x for x in X_val]).reshape((len(X_val), seq_len, 1))

    return (input_train, Y_train, input_test, Y_test, input_val, Y_val, train_index, test_index, val_index)

# ==========================
# 简单 PSD 频域特征（与你原版一致）
# ==========================
from scipy.signal import welch
def compute_psd(segments, fs=250, nperseg=512, noverlap=256):
    psds = []
    for seg in segments:
        f, Pxx = welch(seg, fs=fs, nperseg=nperseg, noverlap=noverlap)
        psds.append(Pxx)
    return np.stack(psds), f

def normalize_psd(psds):
    return np.log1p(psds)

# ==========================
# 1D 基线模型
# ==========================
def AlexNet1D(input_shape=(SEQ_LEN,1), num_classes=NUM_CLASSES):
    inp = Input(shape=input_shape)
    x = Conv1D(96, 11, strides=4, padding='valid', activation='relu')(inp)
    x = MaxPooling1D(3, strides=2)(x)
    x = Conv1D(256, 5, padding='same', activation='relu')(x)
    x = MaxPooling1D(3, strides=2)(x)
    x = Conv1D(384, 3, padding='same', activation='relu')(x)
    x = Conv1D(384, 3, padding='same', activation='relu')(x)
    x = Conv1D(256, 3, padding='same', activation='relu')(x)
    x = MaxPooling1D(3, strides=2)(x)
    x = Flatten()(x)
    x = Dense(4096, activation='relu')(x); x = Dropout(0.5)(x)
    x = Dense(4096, activation='relu')(x); x = Dropout(0.5)(x)
    out = Dense(num_classes, activation='softmax')(x)
    return Model(inp, out, name="AlexNet1D")

def VGG16_1D(input_shape=(SEQ_LEN,1), num_classes=NUM_CLASSES):
    inp = Input(shape=input_shape)
    x = inp
    # block1
    x = Conv1D(64,3,padding='same',activation='relu')(x)
    x = Conv1D(64,3,padding='same',activation='relu')(x)
    x = MaxPooling1D(2)(x)
    # block2
    x = Conv1D(128,3,padding='same',activation='relu')(x)
    x = Conv1D(128,3,padding='same',activation='relu')(x)
    x = MaxPooling1D(2)(x)
    # block3
    x = Conv1D(256,3,padding='same',activation='relu')(x)
    x = Conv1D(256,3,padding='same',activation='relu')(x)
    x = Conv1D(256,3,padding='same',activation='relu')(x)
    x = MaxPooling1D(2)(x)
    # block4
    x = Conv1D(512,3,padding='same',activation='relu')(x)
    x = Conv1D(512,3,padding='same',activation='relu')(x)
    x = Conv1D(512,3,padding='same',activation='relu')(x)
    x = MaxPooling1D(2)(x)
    # block5
    x = Conv1D(512,3,padding='same',activation='relu')(x)
    x = Conv1D(512,3,padding='same',activation='relu')(x)
    x = Conv1D(512,3,padding='same',activation='relu')(x)
    x = MaxPooling1D(2)(x)
    x = Flatten()(x)
    x = Dense(4096, activation='relu')(x); x = Dropout(0.5)(x)
    x = Dense(4096, activation='relu')(x); x = Dropout(0.5)(x)
    out = Dense(num_classes, activation='softmax')(x)
    return Model(inp, out, name="VGG16_1D")

def ResNet18_1D(input_shape=(SEQ_LEN,1), num_classes=NUM_CLASSES):
    inp = Input(shape=input_shape)

    def block(x, filters, stride=1):
        y = Conv1D(filters, 3, strides=stride, padding='same', use_bias=False)(x)
        y = BatchNormalization()(y); y = Activation('relu')(y)
        y = Conv1D(filters, 3, padding='same', use_bias=False)(y)
        y = BatchNormalization()(y)
        if stride != 1 or x.shape[-1] != filters:
            x = Conv1D(filters, 1, strides=stride, padding='same', use_bias=False)(x)
            x = BatchNormalization()(x)
        y = Add()([x, y]); y = Activation('relu')(y)
        return y

    x = Conv1D(64, 7, strides=2, padding='same', use_bias=False)(inp)
    x = BatchNormalization()(x); x = Activation('relu')(x)
    x = MaxPooling1D(3, strides=2, padding='same')(x)
    # 2,2,2,2
    x = block(x, 64, 1);  x = block(x, 64, 1)
    x = block(x, 128, 2); x = block(x, 128, 1)
    x = block(x, 256, 2); x = block(x, 256, 1)
    x = block(x, 512, 2); x = block(x, 512, 1)
    x = GlobalAveragePooling1D()(x)
    out = Dense(num_classes, activation='softmax')(x)
    return Model(inp, out, name="ResNet18_1D")

# ==========================
# 简单的双输入融合包装（可选，保证公平对比）
# ==========================
def make_two_input_baseline(backbone_name, time_shape, freq_shape, num_classes=NUM_CLASSES):
    # 时域主干：用一个轻量特征头，避免强耦合（公平性）
    time_in = Input(shape=time_shape)
    x_t = Conv1D(64, 5, padding='same', activation='relu')(time_in)
    x_t = MaxPooling1D(2)(x_t)
    x_t = Conv1D(128, 3, padding='same', activation='relu')(x_t)
    x_t = GlobalAveragePooling1D()(x_t)
    x_t = Dense(256, activation='relu')(x_t)

    # 频域支路：轻量
    freq_in = Input(shape=freq_shape)
    x_f = Conv1D(64,3,padding='same',activation='relu')(freq_in)
    x_f = MaxPooling1D(2)(x_f)
    x_f = Conv1D(128,3,padding='same',activation='relu')(x_f)
    x_f = GlobalAveragePooling1D()(x_f)
    x_f = Dense(128, activation='relu')(x_f)

    z = Concatenate()([x_t, x_f])
    z = Dense(128, activation='relu')(z)
    z = Dropout(0.3)(z)
    out = Dense(num_classes, activation='softmax')(z)
    return Model([time_in, freq_in], out, name=f"{backbone_name}_twoinput")

# ==========================
# 评测与作图（封装）
# ==========================
def evaluate_and_plots(y_test, y_pred, name_prefix, outdir=OUTDIR):
    os.makedirs(outdir, exist_ok=True)
    y_true_classes = np.argmax(y_test, axis=1)
    y_pred_classes = np.argmax(y_pred, axis=1)

    acc = accuracy_score(y_true_classes, y_pred_classes)
    pre_w = precision_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
    rec_w = recall_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
    f1_w  = f1_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)

    # 混淆矩阵
    cm = confusion_matrix(y_true_classes, y_pred_classes, labels=range(NUM_CLASSES))
    fig_cm, ax_cm = plt.subplots(figsize=(6,6))
    disp = ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax_cm, values_format='d')
    plt.title(f"Confusion Matrix - {name_prefix}")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{name_prefix}_confusion_matrix.png"), dpi=300)
    plt.close(fig_cm)

    # per-class 指标 & specificity
    precisions = precision_score(y_true_classes, y_pred_classes, labels=range(NUM_CLASSES), average=None, zero_division=0)
    recalls    = recall_score(   y_true_classes, y_pred_classes, labels=range(NUM_CLASSES), average=None, zero_division=0)
    f1s        = f1_score(       y_true_classes, y_pred_classes, labels=range(NUM_CLASSES), average=None, zero_division=0)
    total = cm.sum()
    specificities, class_accs = [], []
    for i in range(NUM_CLASSES):
        TP = cm[i,i]
        FN = cm[i,:].sum() - TP
        FP = cm[:,i].sum() - TP
        TN = total - TP - FP - FN
        spec = TN / (TN + FP) if (TN + FP) > 0 else 0.0
        acc_i = (TP + TN) / total if total > 0 else 0.0
        specificities.append(spec); class_accs.append(acc_i)

    # ROC/PR
    try:
        roc_auc = roc_auc_score(y_test, y_pred, average='weighted', multi_class='ovr')
    except Exception:
        roc_auc = np.nan

    # 多类 ROC
    plt.figure(figsize=(10,8))
    for i, nm in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_true_classes, y_pred[:, i], pos_label=i)
        auc_i = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{nm} (AUC={auc_i:.2f})')
    plt.plot([0,1], [0,1], color='gray', linestyle='--')
    plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title(f'ROC - {name_prefix}')
    plt.legend(loc='lower right'); plt.grid(True, ls=':')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{name_prefix}_roc.png"), dpi=300)
    plt.close()

    # PR 曲线
    plt.figure(figsize=(10,8))
    for i, nm in enumerate(CLASS_NAMES):
        precision_i, recall_i, _ = precision_recall_curve(y_test[:, i], y_pred[:, i])
        ap_i = average_precision_score(y_test[:, i], y_pred[:, i])
        plt.plot(recall_i, precision_i, lw=2, label=f'{nm} (AP={ap_i:.2f})')
    y_true_ravel = y_test.ravel(); y_pred_ravel = y_pred.ravel()
    precision_micro, recall_micro, _ = precision_recall_curve(y_true_ravel, y_pred_ravel)
    ap_micro = average_precision_score(y_test, y_pred, average='micro')
    plt.plot(recall_micro, precision_micro, linestyle='--', lw=2, label=f'micro-average (AP={ap_micro:.2f})')
    plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title(f'PR - {name_prefix}')
    plt.legend(loc='best'); plt.grid(True, ls=':')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{name_prefix}_pr.png"), dpi=300)
    plt.close()


    print(f"[{name_prefix}] Acc={acc:.4f} | Pre(w)={pre_w:.4f} | Sen/Rec(w)={rec_w:.4f} | F1(w)={f1_w:.4f} | ROC-AUC(w)={roc_auc:.4f}")
    for i, nm in enumerate(CLASS_NAMES):
        print(f"  {nm:>25s} | Pre={precisions[i]*100:.2f}% Rec={recalls[i]*100:.2f}% Spec={specificities[i]*100:.2f}% F1={f1s[i]*100:.2f}%")


    return {
        "Acc":acc, "Pre_w":pre_w, "Sen_w":rec_w, "F1_w":f1_w, "ROC_AUC_w":roc_auc,
        "Pre_cls":precisions.tolist(), "Rec_cls":recalls.tolist(),
        "Spec_cls":specificities, "F1_cls":f1s.tolist()
    }


def main():
    # ---- 时域 numpy ----
    time_domain_data = np.array([np.array(signal) for signal in signals])
    time_domain_data = time_domain_data[..., np.newaxis]  # (N, L, 1)
    df_for_split = pd.DataFrame({'signals': list(time_domain_data.squeeze()), 'output_label': labels})

    X_train_time, y_train, X_test_time, y_test, X_val_time, y_val, train_index, test_index, val_index = \
        prepare_data(df_for_split, SEQ_LEN, random_state=RANDOM_STATE)

    print("Time shapes:", X_train_time.shape, X_val_time.shape, X_test_time.shape)

    # ---- 频域 numpy ----
    psds, freqs = compute_psd(time_domain_data.squeeze(), fs=250, nperseg=512, noverlap=256)
    psds_norm = normalize_psd(psds)
    frequency_domain_data = psds_norm[..., np.newaxis]  # (N, n_bins, 1)
    X_train_freq = frequency_domain_data[train_index]
    X_test_freq  = frequency_domain_data[test_index]
    X_val_freq   = frequency_domain_data[val_index]
    print("Freq shapes:", X_train_freq.shape, X_val_freq.shape, X_test_freq.shape)

    # ---- 类权重 ----
    class_labels = np.argmax(y_train, axis=1)
    cw = compute_class_weight('balanced', classes=np.unique(class_labels), y=class_labels)
    class_weights_dict = {i: float(w) for i, w in enumerate(cw)}


    print("class weights:", class_weights_dict)

    # ---- callbacks ----
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=30, mode='min', verbose=1)
    early_stop = EarlyStopping(monitor='val_loss', mode='min', patience=25, min_delta=1e-5,
                               restore_best_weights=True, verbose=1)
    os.makedirs(os.path.join(OUTDIR, "ckpts"), exist_ok=True)
    ckpt_tmpl = os.path.join(
        OUTDIR, "ckpts",
        "{name}.epoch_{{epoch:02d}}.VL_{{val_loss:.4f}}.VA_{{val_accuracy:.4f}}.keras"
    )
    # ---- 要跑的模型集合 ----
    baselines_single = {
       # "alexnet1d":  AlexNet1D((SEQ_LEN,1), NUM_CLASSES),
       "vgg16_1d":   VGG16_1D((SEQ_LEN,1),  NUM_CLASSES),
       # "resnet18_1d":ResNet18_1D((SEQ_LEN,1), NUM_CLASSES),
    }

    summary_rows = []

    if RUN_SINGLE_INPUT:
        for name, model in baselines_single.items():
            print("\n" + "="*15 + f" {name} (single-input time) " + "="*15)
            model.compile(optimizer=Adam(LR), loss="categorical_crossentropy", metrics=['accuracy'])
            model.summary()

            mc = ModelCheckpoint(ckpt_tmpl.format(name=name), monitor='val_accuracy', mode='max',
                                 save_best_only=True, save_weights_only=False, verbose=1)

            hist = model.fit(X_train_time, y_train,
                             validation_data=(X_val_time, y_val),
                             class_weight=class_weights_dict,
                             epochs=EPOCHS, batch_size=BATCH_SIZE,
                             callbacks=[reduce_lr, early_stop, mc], verbose=2)


            plt.figure(figsize=(12,4))
            plt.subplot(1,2,1); plt.plot(hist.history['accuracy'], label='train'); plt.plot(hist.history['val_accuracy'], label='val')
            plt.title(f'Acc - {name}'); plt.legend()
            plt.subplot(1,2,2); plt.plot(hist.history['loss'], label='train'); plt.plot(hist.history['val_loss'], label='val')
            plt.title(f'Loss - {name}'); plt.legend()
            plt.tight_layout(); plt.savefig(os.path.join(OUTDIR, f"{name}_acc_loss.png"), dpi=300); plt.close()


            y_pred = model.predict(X_test_time, verbose=0)
            mets = evaluate_and_plots(y_test, y_pred, name_prefix=name, outdir=OUTDIR)


            model.save(os.path.join(OUTDIR, f"{name}.keras"))
            summary_rows.append({"Model": name, **mets})

    if RUN_TWO_INPUT:
        time_shape = (SEQ_LEN,1)
        freq_shape = (X_train_freq.shape[1], 1)
        for name in ["alexnet1d", "vgg16_1d", "resnet18_1d"]:
            two_in = make_two_input_baseline(name, time_shape, freq_shape, NUM_CLASSES)
            print("\n" + "="*15 + f" {name} (two-input time+freq) " + "="*15)
            two_in.compile(optimizer=Adam(LR), loss="categorical_crossentropy", metrics=['accuracy'])
            two_in.summary()

            mc = ModelCheckpoint(ckpt_tmpl.format(name=name+"_twoinput"), monitor='val_accuracy', mode='max',
                                 save_best_only=True, save_weights_only=False, verbose=1)

            hist = two_in.fit([X_train_time, X_train_freq], y_train,
                              validation_data=([X_val_time, X_val_freq], y_val),
                              class_weight=class_weights_dict,
                              epochs=EPOCHS, batch_size=BATCH_SIZE,
                              callbacks=[reduce_lr, early_stop, mc], verbose=2)

            plt.figure(figsize=(12,4))
            plt.subplot(1,2,1); plt.plot(hist.history['accuracy'], label='train'); plt.plot(hist.history['val_accuracy'], label='val')
            plt.title(f'Acc - {name}_twoinput'); plt.legend()
            plt.subplot(1,2,2); plt.plot(hist.history['loss'], label='train'); plt.plot(hist.history['val_loss'], label='val')
            plt.title(f'Loss - {name}_twoinput'); plt.legend()
            plt.tight_layout(); plt.savefig(os.path.join(OUTDIR, f"{name}_twoinput_acc_loss.png"), dpi=300); plt.close()

            y_pred = two_in.predict([X_test_time, X_test_freq], verbose=0)
            mets = evaluate_and_plots(y_test, y_pred, name_prefix=name+"_twoinput", outdir=OUTDIR)

            two_in.save(os.path.join(OUTDIR, f"{name}_twoinput.keras"))
            summary_rows.append({"Model": name+"_twoinput", **mets})


    import csv, json
    csv_path = os.path.join(OUTDIR, "summary.csv")
    if summary_rows:
        keys = ["Model","Acc","Pre_w","Sen_w","F1_w","ROC_AUC_w"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in summary_rows:
                w.writerow({k: (r.get(k, "") if not isinstance(r.get(k, ""), (list, dict)) else "")
                            for k in keys})

        with open(os.path.join(OUTDIR, "summary_details.json"), "w", encoding="utf-8") as f:
            json.dump(summary_rows, f, ensure_ascii=False, indent=2)
        print(f"\n保存汇总到: {csv_path}")

if __name__ == "__main__":
    main()
