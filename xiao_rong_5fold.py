#

import os, time
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from math import sqrt
from scipy.signal import welch
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay,
                             roc_auc_score, average_precision_score,
                             precision_recall_curve, roc_curve, auc)
from tensorflow.keras import backend as K
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import (
    Input, Conv1D, BatchNormalization, MaxPooling1D, Dropout, Activation, Add,
    Dense, Flatten, GlobalAveragePooling1D, LayerNormalization, MultiHeadAttention,
    Bidirectional, LSTM, GRU, AveragePooling1D, Cropping1D, Concatenate,
    Multiply, TimeDistributed, Lambda, Reshape
)

# ======================
# Config
# ======================
SAVE_PLOTS = True
RANDOM_STATE = 42
N_SPLITS = 5
EPOCHS = 160
BATCH_SIZE = 60
LR = 5e-4
BASE_DIR = "Training_models/PPG_10s/Model_4nd_order_windows_5flod"


DATA_PATH = "/mnt/f/Cardiac project/Cardiac project_new_PhysioNet 2015_08/Cardiac_PPG_10s_segmented.pkl"



# -------- Metrics helpers (参数计算工具) --------
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix

def sens_spec_macro(y_true, y_pred, num_classes=4):
    """返回 (sensitivity_macro, specificity_macro, sens_per_class, spec_per_class)"""
    cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
    sens_list, spec_list = [], []
    total = cm.sum()
    for i in range(num_classes):
        TP = cm[i, i]
        FN = cm[i, :].sum() - TP
        FP = cm[:, i].sum() - TP
        TN = total - TP - FN - FP
        sens = TP / (TP + FN) if (TP + FN) > 0 else 0.0  # = recall of class i
        spec = TN / (TN + FP) if (TN + FP) > 0 else 0.0
        sens_list.append(sens)
        spec_list.append(spec)
    return float(np.mean(sens_list)), float(np.mean(spec_list)), sens_list, spec_list

def compute_five_metrics(y_true_classes, y_pred_classes):
    """
    计算并返回：
      Pre_macro(%)、Sen_macro(%)、Spe_macro(%)、F1_weighted、Acc(%)
    注意：F1 这里返回原始 0~1 值，如果你也想要百分数，把乘100即可。
    """
    pre_macro = precision_score(y_true_classes, y_pred_classes, average='macro', zero_division=0)
    sen_macro, spe_macro, _, _ = sens_spec_macro(y_true_classes, y_pred_classes, num_classes=4)
    f1_w = f1_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
    acc = accuracy_score(y_true_classes, y_pred_classes)
    # 百分数形式
    return {
        "Pre_percent":  pre_macro * 100.0,
        "Sen_percent":  sen_macro * 100.0,
        "Spe_percent":  spe_macro * 100.0,
        "F1_weighted":  f1_w,
        "Acc_percent":  acc * 100.0
    }




def configure_gpu():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            tf.config.set_visible_devices(gpus[0], 'GPU')
            print(f"Using GPU: {gpus[0]}")
        except RuntimeError as e:
            print(e)
    else:
        print("Warning: No GPU detected; running on CPU.")

configure_gpu()
tf.keras.backend.clear_session()

# ======================
# 数据加载与预处理
# ======================
print("Loading data:", DATA_PATH)
data = pd.read_pickle(DATA_PATH)
signals = data['signals']
labels  = data['output_label']
label_to_int = {'Bradycardia': 0, 'Ventricular_Flutter_Fib': 1,
                'Tachycardia': 2, 'Ventricular_Tachycardia': 3}
y_all_int = np.array([label_to_int[y] for y in labels])
y_all_onehot = to_categorical(y_all_int, num_classes=4)

seq_len = 2500
time_domain_data = np.array([np.array(s) for s in signals])[..., np.newaxis]  # (N, 2500, 1)

def compute_psd(segments, fs=250, nperseg=512, noverlap=256):
    psds = []
    for seg in segments:
        f, Pxx = welch(seg, fs=fs, nperseg=nperseg, noverlap=noverlap)
        psds.append(Pxx)
    return np.stack(psds), f

def normalize_psd(psds):
    return np.log1p(psds)

psds, freqs = compute_psd(time_domain_data.squeeze(), fs=250, nperseg=512, noverlap=256)
frequency_domain_data = normalize_psd(psds)[..., np.newaxis]  # (N, F, 1)

time_input_shape = (seq_len, 1)
freq_steps = frequency_domain_data.shape[1]
frequency_input_shape = (freq_steps, 1)

os.makedirs(BASE_DIR, exist_ok=True)
print("[ALL] time:", time_domain_data.shape, "freq:", frequency_domain_data.shape)

# ======================

# ======================
def mean_std_ci(x, t_crit=2.776):  # n=5 -> df=4
    x = np.asarray(x, dtype=float)
    n = x.size
    mu = x.mean()
    sd = x.std(ddof=1)
    se = sd / sqrt(n)
    ci = t_crit * se
    return mu, sd, ci

def calc_sens_spec(y_true, y_pred, num_classes=4):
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
    return sens_list, spec_list, float(np.mean(sens_list)), float(np.mean(spec_list))

def count_params_keras(model): return model.count_params()

@tf.function
def _warm_infer(model, inputs): return model(inputs, training=False)

def measure_latency(model, inputs, warmup=8, iters=20):
    for _ in range(warmup): _ = _warm_infer(model, inputs)
    t0 = time.perf_counter()
    for _ in range(iters): _ = _warm_infer(model, inputs)
    t1 = time.perf_counter()
    return (t1 - t0) / iters

def rough_flops_1d(model):

    macs = 0
    for l in model.layers:
        try:
            if isinstance(l, Conv1D):
                # shapes: (B, T_out, Cout)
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
                # wrapper 是 LSTM 本身（非双向）
                T = int(l.input_shape[1])
                D = int(l.input_shape[-1])
                H = int(l.units)
                macs += T * 4 * (D * H + H * H)

            elif isinstance(l, tf.keras.layers.Bidirectional):
                # 只用 wrapper 的 input_shape；H 用子层 units
                T = int(l.input_shape[1])
                D = int(l.input_shape[-1])
                H = int(l.layer.units)  # units 在子层是有的
                # 双向两次
                macs += 2 * T * 4 * (D * H + H * H)

            elif isinstance(l, MultiHeadAttention):
                # 尽量从配置里拿，拿不到就退回默认
                cfg = l.get_config()
                heads = int(cfg.get('num_heads', 4))
                d_k   = int(cfg.get('key_dim', 32))
                # 尝试用 output_shape 推测 T；拿不到就保守假设一个 T
                T = None
                try:
                    # l._build_from_signature 不是公共 API，尽量不用；退路用 output_shape
                    T = int(l.output_shape[1])
                except Exception:
                    pass
                if T is None:
                    T = 128  # fallback
                d_model = heads * d_k
                # 非严格估算：QK^T + 注意力加权 + 三个投影
                macs += (T * T * d_k * heads) + (T * d_model * d_model)

        except Exception:
            # 某层形状拿不到就跳过，不阻塞整体
            continue

    flops = 2 * macs  # 乘加近似换算
    return int(macs), int(flops)


# ======================
# 组件：通道注意力（与你原始一致）
# ======================
class ChannelAttention(tf.keras.layers.Layer):
    def __init__(self, reduction_ratio=8, activation='relu', **kwargs):
        super(ChannelAttention, self).__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
        self.activation = activation

    def build(self, input_shape):
        ch = input_shape[-1]
        self.dense_reduce = Dense(ch // self.reduction_ratio, activation=self.activation, kernel_initializer='he_normal')
        self.dense_expand = Dense(ch, activation='sigmoid', kernel_initializer='he_normal')
        self.global_pool = GlobalAveragePooling1D(keepdims=True)
        super().build(input_shape)

    def call(self, inputs):
        w = self.global_pool(inputs)
        w = self.dense_reduce(w)
        w = self.dense_expand(w)
        if K.ndim(inputs) == 2:
            w = K.expand_dims(w, axis=1)
        return Multiply()([inputs, w])

# ======================
# Baseline 分支（与你原始模型一致）
# ======================
def time_domain_branch(input_shape):
    inp = Input(shape=input_shape)
    x = Conv1D(64, 10, padding='causal', activation='relu')(inp)
    x = BatchNormalization()(x); x = MaxPooling1D(4)(x); x = Dropout(0.2)(x)

    res = Conv1D(64, 10, padding='same')(x); res = BatchNormalization()(res); res = Activation('relu')(res)
    res = Conv1D(64, 10, padding='same')(res); res = BatchNormalization()(res)
    x = Add()([x, res])

    x = Conv1D(64, 10, padding='causal', activation='relu')(x)
    x = BatchNormalization()(x); x = MaxPooling1D(4)(x); x = Dropout(0.2)(x)

    res = Conv1D(64, 10, padding='same')(x); res = BatchNormalization()(res); res = Activation('relu')(res)
    res = Conv1D(64, 10, padding='same')(res); res = BatchNormalization()(res)
    x = Add()([x, res])

    x = Conv1D(64, 10, padding='causal', activation='relu')(x)
    x = BatchNormalization()(x); x = MaxPooling1D(4)(x); x = Dropout(0.2)(x)

    adj = Conv1D(64, 1, activation='relu')(inp)
    pooled = GlobalAveragePooling1D()(adj)
    T = x.shape[1]; F = pooled.shape[-1]
    rep = Dense(T * F, activation='relu')(pooled); rep = Reshape((T, F))(rep)

    attn = MultiHeadAttention(num_heads=4, key_dim=64)(query=x, key=x, value=rep)
    attn = LayerNormalization()(attn + x)

    x = Bidirectional(LSTM(64, activation="tanh", return_sequences=True))(attn)
    x = Dropout(0.2)(x)
    x = Bidirectional(LSTM(32, activation="tanh", return_sequences=True))(x)
    return Model(inputs=inp, outputs=x)

def frequency_domain_branch(input_shape):
    inp = Input(shape=input_shape)
    x = Lambda(lambda x: tf.math.atan(x))(inp)
    ssm = Lambda(lambda x: tf.matmul(x, x, transpose_b=True))(x)
    tr = MultiHeadAttention(num_heads=4, key_dim=64)(ssm, ssm)
    x = LayerNormalization()(tr + x)
    x = Conv1D(128, 1, activation='relu')(x)
    x = Bidirectional(LSTM(64, activation="tanh", return_sequences=True))(x)
    x = Dropout(0.2)(x)
    x = Bidirectional(LSTM(32, activation="tanh", return_sequences=True))(x)
    return Model(inputs=inp, outputs=x)

def make_model(time_shape, freq_shape):
    t = time_domain_branch(time_shape)
    f = frequency_domain_branch(freq_shape)
    t_out, f_out = t.output, f.output

    freq_down = AveragePooling1D(4, strides=6, padding='valid')(f_out)
    freq_aligned = Cropping1D((2,2))(freq_down)

    shared_projection = Dense(64, activation='linear', name='shared_projection')
    t_proj = shared_projection(t_out)
    f_proj = shared_projection(freq_aligned)

    attn_time = ChannelAttention()(t_proj)
    attn_freq = ChannelAttention()(f_proj)
    w_t = Multiply()([t_proj, attn_time])
    w_f = Multiply()([f_proj, attn_freq])
    attn_concat = Concatenate(axis=-1)([w_t, w_f])

    cross_att = MultiHeadAttention(num_heads=4, key_dim=32)(query=f_proj, value=t_proj, key=t_proj)
    cross_att = LayerNormalization()(cross_att + f_proj)

    self_att = MultiHeadAttention(num_heads=4, key_dim=32)(query=attn_concat, value=attn_concat, key=attn_concat)
    self_att1 = LayerNormalization()(self_att + attn_concat)
    self_att = TimeDistributed(Dense(64, activation='relu'), name='td_feature_reducer')(self_att1)

    gate = Dense(self_att.shape[-1], activation='sigmoid')(Concatenate()([cross_att, self_att]))
    fused = Add()([
        Multiply()([gate, cross_att]),
        Multiply()([Lambda(lambda x: 1 - x)(gate), self_att])
    ])

    out = Flatten()(fused)
    x = Dense(128, activation='relu')(out); x = Dropout(0.2)(x)
    logits = Dense(4, activation='softmax')(x)

    model = Model(inputs=[t.input, f.input], outputs=logits)
    model.compile(optimizer=Adam(LR), loss=tf.keras.losses.KLDivergence(), metrics=['accuracy'])
    return model

# ======================
# 受控消融：可缩放变体
# ======================
def _scale(v, alpha): return max(1, int(round(v * alpha)))

def time_branch_variant(input_shape, alpha=1.0, rnn='bilstm', use_res=True, use_csra=True):
    C = _scale(64, alpha); H1 = _scale(64, alpha); H2 = _scale(32, alpha)
    inp = Input(shape=input_shape)
    x = Conv1D(C, 10, padding='causal', activation='relu')(inp)
    x = BatchNormalization()(x); x = MaxPooling1D(4)(x); x = Dropout(0.2)(x)

    def res_block(x):
        res = Conv1D(C, 10, padding='same')(x); res = BatchNormalization()(res); res = Activation('relu')(res)
        res = Conv1D(C, 10, padding='same')(res); res = BatchNormalization()(res)
        return Add()([x, res])

    if use_res:
        x = res_block(x)
    x = Conv1D(C, 10, padding='causal', activation='relu')(x)
    x = BatchNormalization()(x); x = MaxPooling1D(4)(x); x = Dropout(0.2)(x)
    if use_res:
        x = res_block(x)
    x = Conv1D(C, 10, padding='causal', activation='relu')(x)
    x = BatchNormalization()(x); x = MaxPooling1D(4)(x); x = Dropout(0.2)(x)

    adj = Conv1D(C, 1, activation='relu')(inp)
    pooled = GlobalAveragePooling1D()(adj)
    T = x.shape[1]; F = pooled.shape[-1]
    rep = Dense(T * F, activation='relu')(pooled); rep = Reshape((T, F))(rep)

    if use_csra:
        a = MultiHeadAttention(num_heads=4, key_dim=_scale(64, alpha))(query=x, key=x, value=rep)
        x = LayerNormalization()(a + x)
    else:
        x = LayerNormalization()(x)

    if rnn == 'gru':
        x = Bidirectional(GRU(H1, activation="tanh", return_sequences=True))(x); x = Dropout(0.2)(x)
        x = Bidirectional(GRU(H2, activation="tanh", return_sequences=True))(x)
    else:
        x = Bidirectional(LSTM(H1, activation="tanh", return_sequences=True))(x); x = Dropout(0.2)(x)
        x = Bidirectional(LSTM(H2, activation="tanh", return_sequences=True))(x)
    return Model(inputs=inp, outputs=x)

def freq_branch_variant(input_shape, alpha=1.0, use_transformer=True):
    C1 = _scale(128, alpha); H1 = _scale(64, alpha); H2 = _scale(32, alpha)
    inp = Input(shape=input_shape)
    x = Lambda(lambda x: tf.math.atan(x))(inp)
    if use_transformer:
        ssm = Lambda(lambda x: tf.matmul(x, x, transpose_b=True))(x)
        tr = MultiHeadAttention(num_heads=4, key_dim=_scale(64, alpha))(ssm, ssm)
        x = LayerNormalization()(tr + x)
    x = Conv1D(C1, 1, activation='relu')(x)
    x = Bidirectional(LSTM(H1, activation="tanh", return_sequences=True))(x)
    x = Dropout(0.2)(x)
    x = Bidirectional(LSTM(H2, activation="tanh", return_sequences=True))(x)
    return Model(inputs=inp, outputs=x)

def make_model_variant(time_shape, freq_shape, alpha=1.0,
                       use_res=True, use_csra=True,
                       use_freq=True, use_transformer_in_freq=True,
                       rnn='bilstm', fusion='gate', cross_attn=True):
    t = time_branch_variant(time_shape, alpha=alpha, rnn=rnn, use_res=use_res, use_csra=use_csra)
    f = freq_branch_variant(freq_shape, alpha=alpha, use_transformer=use_transformer_in_freq)

    t_out, f_out = t.output, f.output
    freq_down = AveragePooling1D(4, strides=6, padding='valid')(f_out)
    freq_aligned = Cropping1D((2,2))(freq_down)

    proj_dim = _scale(64, alpha)
    shared_projection = Dense(proj_dim, activation='linear', name='shared_projection_variant')
    t_proj = shared_projection(t_out)
    f_proj = shared_projection(freq_aligned)
    if not use_freq:
        f_proj = Lambda(lambda x: tf.zeros_like(x))(t_proj)

    attn_time = ChannelAttention()(t_proj) if use_csra else Lambda(lambda x: x)(t_proj)
    attn_freq = ChannelAttention()(f_proj) if (use_csra and use_freq) else Lambda(lambda x: x)(f_proj)
    w_t = Multiply()([t_proj, attn_time])
    w_f = Multiply()([f_proj, attn_freq])
    attn_concat = Concatenate(axis=-1)([w_t, w_f])

    if cross_attn and use_freq:
        cross = MultiHeadAttention(num_heads=4, key_dim=_scale(32, alpha))(query=f_proj, value=t_proj, key=t_proj)
        cross = LayerNormalization()(cross + f_proj)
    else:
        cross = f_proj

    self_att = MultiHeadAttention(num_heads=4, key_dim=_scale(32, alpha))(query=attn_concat, value=attn_concat, key=attn_concat)
    self_att1 = LayerNormalization()(self_att + attn_concat)
    self_att = TimeDistributed(Dense(_scale(64, alpha), activation='relu'),
                               name='td_feature_reducer_variant')(self_att1)

    if fusion == 'gate':
        gate = Dense(self_att.shape[-1], activation='sigmoid')(Concatenate()([cross, self_att]))
        fused = Add()([
            Multiply()([gate, cross]),
            Multiply()([Lambda(lambda x: 1 - x)(gate), self_att])
        ])
    elif fusion == 'concat':
        fused = Concatenate()([cross, self_att])
        fused = Dense(self_att.shape[-1], activation='linear')(fused)
    else:  # sum
        fused = Add()([cross, self_att])

    out = Flatten()(fused)
    x = Dense(_scale(128, alpha), activation='relu')(out); x = Dropout(0.2)(x)
    logits = Dense(4, activation='softmax')(x)

    model = Model(inputs=[t.input, f.input], outputs=logits)
    model.compile(optimizer=Adam(LR), loss=tf.keras.losses.KLDivergence(), metrics=['accuracy'])
    return model

def make_model_freq_only(freq_shape, alpha=1.0):
    f = freq_branch_variant(freq_shape, alpha=alpha, use_transformer=True)
    f_out = f.output
    freq_down = AveragePooling1D(4, strides=6, padding='valid')(f_out)
    freq_aligned = Cropping1D((2,2))(freq_down)
    proj_dim = _scale(64, alpha)
    f_proj = Dense(proj_dim, activation='linear', name='shared_projection_freqonly')(freq_aligned)
    attn_freq = ChannelAttention()(f_proj)
    w_f = Multiply()([f_proj, attn_freq])
    self_att = MultiHeadAttention(num_heads=4, key_dim=_scale(32, alpha))(query=w_f, value=w_f, key=w_f)
    self_att = LayerNormalization()(self_att + w_f)
    self_att = TimeDistributed(Dense(_scale(64, alpha), activation='relu'),
                               name='td_feature_reducer_freqonly')(self_att)
    out = Flatten()(self_att)
    x = Dense(_scale(128, alpha), activation='relu')(out); x = Dropout(0.2)(x)
    logits = Dense(4, activation='softmax')(x)
    model = Model(inputs=[f.input], outputs=logits)
    model.compile(optimizer=Adam(LR), loss=tf.keras.losses.KLDivergence(), metrics=['accuracy'])
    return model

# ======================
# α 搜索：让 Params ≈ 目标（± tol）
# ======================
def find_alpha_for_params(target_params, time_shape, freq_shape, config,
                          lo=0.5, hi=2.0, tol=0.01, max_steps=18, freq_only=False):
    best = (1e9, 1.0, None)
    for _ in range(max_steps):
        mid = 0.5*(lo+hi)
        if freq_only:
            m = make_model_freq_only(freq_shape, alpha=mid)
        else:
            m = make_model_variant(time_shape, freq_shape, alpha=mid, **config)
        p = count_params_keras(m)
        rel = abs(p - target_params) / target_params
        if rel < best[0]: best = (rel, mid, p)
        tf.keras.backend.clear_session()
        if rel <= tol: return mid, p
        if p < target_params: lo = mid
        else: hi = mid
    return best[1], best[2]


def run_cv_two_inputs(build_fn, variant_name):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    fold_metrics = []
    for fold_idx, (train_val_idx, test_idx) in enumerate(skf.split(time_domain_data, y_all_int), start=1):
        print(f"\n[{variant_name}] ===== Fold {fold_idx}/{N_SPLITS} =====")
        sss_val = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
        train_idx, val_idx = next(sss_val.split(train_val_idx, y_all_int[train_val_idx]))
        train_indices = train_val_idx[train_idx]; val_indices = train_val_idx[val_idx]; test_indices = test_idx

        Xtr_t = time_domain_data[train_indices]; Xva_t = time_domain_data[val_indices]; Xte_t = time_domain_data[test_indices]
        Xtr_f = frequency_domain_data[train_indices]; Xva_f = frequency_domain_data[val_indices]; Xte_f = frequency_domain_data[test_indices]
        ytr = y_all_onehot[train_indices]; yva = y_all_onehot[val_indices]; yte = y_all_onehot[test_indices]

        fold_dir = os.path.join(BASE_DIR, f"{variant_name.replace(' ','_')}_fold_{fold_idx}")
        os.makedirs(fold_dir, exist_ok=True)
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=30, mode='min')
        ckpt_path = os.path.join(fold_dir, "best.h5")
        model_save = tf.keras.callbacks.ModelCheckpoint(ckpt_path, monitor='val_accuracy', save_best_only=True, mode='max')
        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',  # 或 'val_accuracy'（如果更关心准确率）
            mode='min',  # 若上面是 'val_accuracy' 则改成 'max'
            patience=25,  # EPOCHS=16 时可用 4；若用 160 则可用 20~30
            restore_best_weights=True,
            min_delta=1e-4  # 可选：对改进幅度设定一个下限
        )


        model = build_fn()
        hist = model.fit([Xtr_t, Xtr_f], ytr,
                         validation_data=([Xva_t, Xva_f], yva),
                         callbacks=[reduce_lr, early_stop, model_save],  # ← 加入 early_stop
                         class_weight=CLASS_WEIGHTS_FIXED,
                         epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)

        # test
        test_loss, test_acc = model.evaluate([Xte_t, Xte_f], yte, verbose=0)
        y_pred = model.predict([Xte_t, Xte_f], verbose=0)
        #####y_pc,y_tc代表y_pred_classes，y_true_classes
        y_pc = np.argmax(y_pred, axis=1); y_tc = np.argmax(yte, axis=1)

        acc = accuracy_score(y_tc, y_pc)
        prec = precision_score(y_tc, y_pc, average='weighted', zero_division=0)
        rec = recall_score(y_tc, y_pc, average='weighted', zero_division=0)
        f1v = f1_score(y_tc, y_pc, average='weighted', zero_division=0)
        try:
            aucw = roc_auc_score(yte, y_pred, average='weighted', multi_class='ovr')
        except Exception:
            aucw = np.nan

        sens_list, spec_list, macro_sens, macro_spec = calc_sens_spec(y_tc, y_pc, 4)

        P = count_params_keras(model); macs, flops = rough_flops_1d(model)
        lat = measure_latency(model, [tf.convert_to_tensor(Xte_t[:1]), tf.convert_to_tensor(Xte_f[:1])])
        five = compute_five_metrics(y_tc, y_pc)
        fold_metrics.append({
            "fold": fold_idx, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1v, "roc_auc": aucw,
            "macro_sensitivity": macro_sens, "macro_specificity": macro_spec,
            "params": int(P), "macs": int(macs), "flops": int(flops), "latency_sec": float(lat),

            # >>> 新增的五项（百分数或 0~1） <<<
            "Pre_percent": five["Pre_percent"],
            "Sen_percent": five["Sen_percent"],
            "Spe_percent": five["Spe_percent"],
            "F1_weighted": five["F1_weighted"],
            "Acc_percent": five["Acc_percent"],
        })

        if SAVE_PLOTS:
            # 混淆矩阵
            cm = confusion_matrix(y_tc, y_pc); disp = ConfusionMatrixDisplay(cm, display_labels=['Brady','V_F','Tachy','V_T'])
            fig_cm, ax_cm = plt.subplots(figsize=(6,6)); disp.plot(ax=ax_cm); ax_cm.set_title(f"CM (Fold {fold_idx})")
            fig_cm.savefig(os.path.join(fold_dir, "confusion_matrix.png"), dpi=400, bbox_inches='tight'); plt.close(fig_cm)
            # 训练曲线
            plt.figure(figsize=(12,4))
            plt.subplot(1,2,1); plt.plot(hist.history['accuracy']); plt.plot(hist.history['val_accuracy']); plt.title('Acc'); plt.legend(['train','val'])
            plt.subplot(1,2,2); plt.plot(hist.history['loss']); plt.plot(hist.history['val_loss']); plt.title('Loss'); plt.legend(['train','val'])
            plt.tight_layout(); plt.savefig(os.path.join(fold_dir, "acc_loss.png"), dpi=400, bbox_inches='tight'); plt.close()
            # PR
            plt.figure(figsize=(8,6))
            y_true_r = yte.ravel(); y_pred_r = y_pred.ravel()
            p_micro, r_micro, _ = precision_recall_curve(y_true_r, y_pred_r)
            ap_micro = average_precision_score(yte, y_pred, average='micro')
            plt.plot(r_micro, p_micro, linestyle='--', linewidth=2, label=f'micro (AP={ap_micro:.2f})')
            for i, name in enumerate(['Brady','V_F','Tachy','V_T']):
                p_i, r_i, _ = precision_recall_curve(yte[:, i], y_pred[:, i])
                ap_i = average_precision_score(yte[:, i], y_pred[:, i])
                plt.plot(r_i, p_i, label=f'{name} (AP={ap_i:.2f})')
            plt.legend(); plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title(f'PR (Fold {fold_idx})')
            plt.savefig(os.path.join(fold_dir, "pr.png"), dpi=400, bbox_inches='tight'); plt.close()
            # ROC
            plt.figure(figsize=(8,6))
            for i, name in enumerate(['Brady','V_F','Tachy','V_T']):
                fpr, tpr, _ = roc_curve(y_tc, y_pred[:, i], pos_label=i); roc_auc_i = auc(fpr, tpr)
                plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC={roc_auc_i:.2f})')
            plt.plot([0,1],[0,1],'--',color='gray'); plt.legend(loc='lower right'); plt.title(f'ROC (Fold {fold_idx})')
            plt.savefig(os.path.join(fold_dir, "roc.png"), dpi=400, bbox_inches='tight'); plt.close()

        tf.keras.backend.clear_session()

    df = pd.DataFrame(fold_metrics)
    print(f"\n==== [{variant_name}] 5-Fold Summary ====")
    for key in ["accuracy","precision","recall","f1","roc_auc","macro_sensitivity","macro_specificity"]:
        mu, sd, ci = mean_std_ci(df[key].values)
        print(f"{key:<18}: {mu:.4f} ± {sd:.4f} | 95% CI [{mu-ci:.4f}, {mu+ci:.4f}]")
    print(f"Params(mean)={int(df['params'].mean()):,} | MACs≈{int(df['macs'].mean()):,} | "
          f"FLOPs≈{int(df['flops'].mean()):,} | Lat≈{df['latency_sec'].mean()*1000:.2f} ms")
    return df

def run_cv_freq_only(build_fn, variant_name):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    fold_metrics = []
    for fold_idx, (train_val_idx, test_idx) in enumerate(skf.split(frequency_domain_data, y_all_int), start=1):
        print(f"\n[{variant_name}] ===== Fold {fold_idx}/{N_SPLITS} =====")
        sss_val = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
        train_idx, val_idx = next(sss_val.split(train_val_idx, y_all_int[train_val_idx]))
        train_indices = train_val_idx[train_idx]; val_indices = train_val_idx[val_idx]; test_indices = test_idx

        Xtr = frequency_domain_data[train_indices]; Xva = frequency_domain_data[val_indices]; Xte = frequency_domain_data[test_indices]
        ytr = y_all_onehot[train_indices]; yva = y_all_onehot[val_indices]; yte = y_all_onehot[test_indices]

        fold_dir = os.path.join(BASE_DIR, f"{variant_name.replace(' ','_')}_fold_{fold_idx}")
        os.makedirs(fold_dir, exist_ok=True)
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=30, mode='min')
        ckpt_path = os.path.join(fold_dir, "best.h5")
        model_save = tf.keras.callbacks.ModelCheckpoint(ckpt_path, monitor='val_accuracy', save_best_only=True, mode='max')

        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            mode='min',
            patience=25,
            restore_best_weights=True,
            min_delta=1e-4
        )


        model = build_fn()
        hist = model.fit(Xtr, ytr, validation_data=(Xva, yva),
                         callbacks=[reduce_lr, early_stop, model_save],  # ← 加入 early_stop
                         class_weight=CLASS_WEIGHTS_FIXED,
                         epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)

        test_loss, test_acc = model.evaluate(Xte, yte, verbose=0)
        y_pred = model.predict(Xte, verbose=0)
        y_pc = np.argmax(y_pred, axis=1); y_tc = np.argmax(yte, axis=1)

        acc = accuracy_score(y_tc, y_pc)
        prec = precision_score(y_tc, y_pc, average='weighted', zero_division=0)
        rec = recall_score(y_tc, y_pc, average='weighted', zero_division=0)
        f1v = f1_score(y_tc, y_pc, average='weighted', zero_division=0)
        try:
            aucw = roc_auc_score(yte, y_pred, average='weighted', multi_class='ovr')
        except Exception:
            aucw = np.nan

        sens_list, spec_list, macro_sens, macro_spec = calc_sens_spec(y_tc, y_pc, 4)

        P = count_params_keras(model); macs, flops = rough_flops_1d(model)
        lat = measure_latency(model, [tf.convert_to_tensor(Xte[:1])])

        five = compute_five_metrics(y_tc, y_pc)

        fold_metrics.append({
            "fold": fold_idx, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1v, "roc_auc": aucw,
            "macro_sensitivity": macro_sens, "macro_specificity": macro_spec,
            "params": int(P), "macs": int(macs), "flops": int(flops), "latency_sec": float(lat),

            # >>> （百分数或 0~1） <<<
            "Pre_percent": five["Pre_percent"],
            "Sen_percent": five["Sen_percent"],
            "Spe_percent": five["Spe_percent"],
            "F1_weighted": five["F1_weighted"],
            "Acc_percent": five["Acc_percent"],
        })

        if SAVE_PLOTS:
            cm = confusion_matrix(y_tc, y_pc); disp = ConfusionMatrixDisplay(cm, display_labels=['Brady','V_F','Tachy','V_T'])
            fig_cm, ax_cm = plt.subplots(figsize=(6,6)); disp.plot(ax=ax_cm); ax_cm.set_title(f"CM (Fold {fold_idx})")
            fig_cm.savefig(os.path.join(fold_dir, "confusion_matrix.png"), dpi=400, bbox_inches='tight'); plt.close(fig_cm)

        tf.keras.backend.clear_session()

    df = pd.DataFrame(fold_metrics)
    print(f"\n==== [{variant_name}] 5-Fold Summary ====")

    def _print_ci_block(df, col, name, is_percent=True):
        vals = df[col].values
        mu, sd, ci = mean_std_ci(vals)  # 你已有的 mean_std_ci
        unit = "%" if is_percent else ""
        print(f"{name:<18}: {mu:.2f}{unit} ± {sd:.2f}{unit} | 95% CI [{mu - ci:.2f}{unit}, {mu + ci:.2f}{unit}]")

    print("\n-- Five headline metrics --")
    _print_ci_block(df, "Pre_percent", "Pre (macro)")
    _print_ci_block(df, "Sen_percent", "Sen (macro)")
    _print_ci_block(df, "Spe_percent", "Spe (macro)")
    # F1_weighted 默认 0~1；若想以百分数展示，可在 compute_five_metrics 里 *100
    mu, sd, ci = mean_std_ci(df["F1_weighted"].values)
    print(f"{'F1-weighted':<18}: {mu:.4f} ± {sd:.4f} | 95% CI [{(mu - ci):.4f}, {(mu + ci):.4f}]")
    _print_ci_block(df, "Acc_percent", "Acc")


    for key in ["accuracy","precision","recall","f1","roc_auc","macro_sensitivity","macro_specificity"]:
        mu, sd, ci = mean_std_ci(df[key].values)
        print(f"{key:<18}: {mu:.4f} ± {sd:.4f} | 95% CI [{mu-ci:.4f}, {mu+ci:.4f}]")
    print(f"Params(mean)={int(df['params'].mean()):,} | MACs≈{int(df['macs'].mean()):,} | "
          f"FLOPs≈{int(df['flops'].mean()):,} | Lat≈{df['latency_sec'].mean()*1000:.2f} ms")
    return df


if __name__ == "__main__":

    base_model = make_model(time_input_shape, frequency_input_shape)


    _ = base_model([
        tf.zeros((1, *time_input_shape), dtype=tf.float32),
        tf.zeros((1, *frequency_input_shape), dtype=tf.float32)
    ], training=False)

    # 再去统计资源
    P0 = count_params_keras(base_model)
    macs0, flops0 = rough_flops_1d(base_model)
    lat0 = measure_latency(base_model, [tf.convert_to_tensor(time_domain_data[:1]),
                                        tf.convert_to_tensor(frequency_domain_data[:1])])
    print(f"[Baseline] Params={P0:,} | MACs≈{macs0:,} | FLOPs≈{flops0:,} | Lat≈{lat0*1000:.2f} ms")
    tf.keras.backend.clear_session()

    # 2) 定义受控消融列表
    RUN_ABLATIONS = [
        ("Baseline (as-is)",  {"use_res": False, "use_csra": False, "use_freq": False,
                              "use_transformer_in_freq": False, "rnn": "bilstm", "fusion": "concat", "cross_attn": False}),  # 使用 make_model
        ("+Res (controlled)", {"use_res": True, "use_csra": False, "use_freq": False,
                              "use_transformer_in_freq": False, "rnn": "bilstm", "fusion": "concat", "cross_attn": False}),
        ("+CSRA (controlled)", {"use_res": True, "use_csra": True, "use_freq": False,
                               "use_transformer_in_freq": False, "rnn": "bilstm", "fusion": "concat", "cross_attn": False}),
        ("freq-only (controlled)", "FREQ_ONLY"),
        ("+FREQ (no cross, controlled)", {"use_res": True, "use_csra": True, "use_freq": True,
                                         "use_transformer_in_freq": True, "rnn": "bilstm",
                                       "fusion": "concat", "cross_attn": False}),
        ("+XAttn (controlled)", {"use_res": True, "use_csra": True, "use_freq": True,
                              "use_transformer_in_freq": True, "rnn": "bilstm",
                               "fusion": "concat", "cross_attn": True}),
        ("+Gate (Fusion-DMA-Net)", {"use_res": True, "use_csra": True, "use_freq": True,
                                   "use_transformer_in_freq": True, "rnn": "bilstm",
                                  "fusion": "gate", "cross_attn": True}),
    ]

    results = {}

    # 2.1 Baseline 直接跑（把它隐去用于单分支测试）
    #results["Baseline (as-is)"] = run_cv_two_inputs(
    #    build_fn=lambda: make_model(time_input_shape, frequency_input_shape),
    #    variant_name="Baseline (as-is)"
    #)
    #results["Baseline (as-is)"].to_csv(os.path.join(BASE_DIR, "Baseline_as_is_results.csv"), index=False)
    # 2.2 其他受控：对齐 Params（±1%），再跑
    for name, cfg in RUN_ABLATIONS[0:]:
        if cfg == "FREQ_ONLY":
            alpha_star, params_star = find_alpha_for_params(P0, time_input_shape, frequency_input_shape,
                                                            config=None, freq_only=True)
            print(f"[{name}] alpha≈{alpha_star:.3f}, params≈{params_star:,} vs baseline {P0:,}")
            results[name] = run_cv_freq_only(
                build_fn=lambda a=alpha_star: make_model_freq_only(frequency_input_shape, alpha=a),
                variant_name=name
            )
            results[name].to_csv(os.path.join(BASE_DIR, f"{name.replace(' ', '_')}_results.csv"), index=False)

        else:
            alpha_star, params_star = find_alpha_for_params(P0, time_input_shape, frequency_input_shape, cfg)
            print(f"[{name}] alpha≈{alpha_star:.3f}, params≈{params_star:,} vs baseline {P0:,}")
            results[name] = run_cv_two_inputs(
                build_fn=lambda c=cfg, a=alpha_star: make_model_variant(
                    time_input_shape, frequency_input_shape, alpha=a, **c
                ),
                variant_name=name
            )
            results[name].to_csv(os.path.join(BASE_DIR, f"{name.replace(' ', '_')}_results.csv"), index=False)


    rows = []
    for variant_name, dfv in results.items():
        row = {"Variant": variant_name}


        for key in ["accuracy", "precision", "recall", "f1", "roc_auc",
                    "macro_sensitivity", "macro_specificity",
                    "params", "macs", "flops", "latency_sec"]:
            if key in dfv.columns:
                row[key] = float(dfv[key].mean())

        # 你的“五项抬头指标”（百分制或 0~1）
        for key in ["Pre_percent", "Sen_percent", "Spe_percent", "F1_weighted", "Acc_percent"]:
            if key in dfv.columns:
                row[key] = float(dfv[key].mean())

        rows.append(row)

    summary_df = pd.DataFrame(rows)

    # 可选：按你想要的列顺序显示/保存
    cols_order = ["Variant",
                  "accuracy", "precision", "recall", "f1", "roc_auc",
                  "macro_sensitivity", "macro_specificity",
                  "Pre_percent", "Sen_percent", "Spe_percent", "F1_weighted", "Acc_percent",
                  "params", "macs", "flops", "latency_sec"]
    summary_df = summary_df[[c for c in cols_order if c in summary_df.columns]]


    print("\n==== Controlled Ablation Summary (Mean over 5 folds) ====")
    with pd.option_context('display.max_colwidth', None, 'display.max_columns', None):
        print(summary_df.to_string(index=False))

    summary_path = os.path.join(BASE_DIR, "summary_across_variants.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved summary to: {summary_path}")