# =========================
# 五折交叉验证（保持原结构与参数）
# =========================
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_curve, roc_curve, auc)
from tensorflow.keras.layers import (
    Conv1D, Layer, Cropping1D, Multiply, TimeDistributed, Lambda   # ← 新增的几个
)
from tensorflow.keras import backend as K
import os
import tensorflow as tf
tf.keras.backend.clear_session()

import numpy as np
import pandas as pd
import pickle
import tensorflow as tf
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, \
    ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Conv1D, BatchNormalization, MaxPooling1D, Dropout, Activation, Bidirectional, LSTM, \
    Dense, Input, concatenate, LayerNormalization, MultiHeadAttention, Flatten, Add, GlobalAveragePooling1D, \
    Concatenate  # 使用平均池化将 1251 采样到 15Reshape
from tensorflow.keras.layers import AveragePooling1D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

from sklearn.utils import class_weight, compute_class_weight
# CNN残差链接定义层
from tensorflow.keras.layers import Reshape


# --------------------- GPU设备配置 ---------------------
def configure_gpu():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            # 设置显存按需增长（防止OOM）
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            # 显式指定GPU设备（多卡环境可选策略）
            tf.config.set_visible_devices(gpus[0], 'GPU')  # 选择第一块GPU
            print(f"使用GPU设备: {gpus[0]}")
        except RuntimeError as e:
            print(e)
    else:
        print("警告: 未检测到可用GPU，将使用CPU")


configure_gpu()  # 在模型构建前调用


data_path = "/mnt/f/Cardiac project/Cardiac project_new_PhysioNet 2015_08/Cardiac_PPG_10s_segmented.pkl"
data = pd.read_pickle(data_path)


class ChannelAttention(Layer):
    """通道注意力机制层(2024标准实现)

    参数：
        reduction_ratio: 特征压缩比例，默认8
        activation: 中间层激活函数，默认relu
    """

    def __init__(self, reduction_ratio=8, activation='relu', **kwargs):
        super(ChannelAttention, self).__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
        self.activation = activation

    def build(self, input_shape):
        self.channels = input_shape[-1]
        self.dense_reduce = Dense(self.channels // self.reduction_ratio,
                                  activation=self.activation,
                                  kernel_initializer='he_normal')
        self.dense_expand = Dense(self.channels,
                                  activation='sigmoid',
                                  kernel_initializer='he_normal')
        self.global_pool = GlobalAveragePooling1D(keepdims=True)
        super(ChannelAttention, self).build(input_shape)

    def call(self, inputs):
        # 特征压缩路径
        channel_weights = self.global_pool(inputs)
        channel_weights = self.dense_reduce(channel_weights)
        channel_weights = self.dense_expand(channel_weights)

        # 维度扩展匹配
        if K.ndim(inputs) == 2:  # 时序数据扩展
            channel_weights = K.expand_dims(channel_weights, axis=1)

        return Multiply()([inputs, channel_weights])

    def compute_output_shape(self, input_shape):
        return input_shape  # 保持输入输出形状一致

    def get_config(self):
        config = super().get_config()
        config.update({
            "reduction_ratio": self.reduction_ratio,
            "activation": self.activation
        })
        return config


# 自定义形变卷积的简单实现
class DeformableConv1D(tf.keras.layers.Layer):
    def __init__(self, filters, kernel_size, padding='same', activation=None, **kwargs):
        super(DeformableConv1D, self).__init__(**kwargs)
        self.conv = Conv1D(filters, kernel_size, padding=padding, activation=activation)
        self.filters = filters
        self.kernel_size = kernel_size
        self.padding = padding
        self.activation = activation

    def build(self, input_shape):
        # 打印输入形状以进行调试
        print(f"Input shape: {input_shape}")

        # 检查 input_shape 的长度，确保有足够的维度
        if len(input_shape) < 3:
            raise ValueError("Input shape must have at least 3 dimensions (batch_size, timesteps, features)")

        # 初始化偏移量，确保偏移量与输入的时间步和特征维度匹配
        self.offsets = self.add_weight(shape=(1, input_shape[1], input_shape[2]),  # 修改为 (1, timesteps, features) 以便广播
                                       initializer='zeros',
                                       trainable=True)

    def call(self, inputs):
        # 简单形变卷积的模拟: 偏移输入
        deformed_input = inputs + self.offsets
        return self.conv(deformed_input)


# Prepare data
def prepare_data(dataset, seq_len, test_prop=0.2, val_prop=0.2, random_state=42):
    # 分层划分训练集和测试集
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_prop, random_state=random_state)
    train_index1, test_index = next(sss.split(dataset['signals'], dataset['output_label']))
    train_set, test_set = dataset.iloc[train_index1], dataset.iloc[test_index]

    # 从剩余训练集中分层划分验证集
    val_prop_adjusted = val_prop / (1 - test_prop)  # Adjust validation proportion to consider already split test set
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_prop_adjusted, random_state=random_state)
    train_index2, val_index2 = next(sss_val.split(train_set['signals'], train_set['output_label']))
    train_set, val_set = train_set.iloc[train_index2], train_set.iloc[val_index2]

    # 映射到原始数据集的绝对行：
    train_index = train_index1[train_index2]
    val_index = train_index1[val_index2]

    train_set.reset_index(drop=True, inplace=True)
    test_set.reset_index(drop=True, inplace=True)
    val_set.reset_index(drop=True, inplace=True)

    X_train = train_set['signals']
    X_test = test_set['signals']
    X_val = val_set['signals']

    label_to_int = {'Bradycardia': 0, 'Ventricular_Flutter_Fib': 1, 'Tachycardia': 2, 'Ventricular_Tachycardia': 3}

    Y_train = np.array([label_to_int[label] for label in train_set['output_label']])
    Y_test = np.array([label_to_int[label] for label in test_set['output_label']])
    Y_val = np.array([label_to_int[label] for label in val_set['output_label']])

    Y_train = to_categorical(Y_train, num_classes=4)
    Y_test = to_categorical(Y_test, num_classes=4)
    Y_val = to_categorical(Y_val, num_classes=4)

    input_train = np.array([x for x in X_train]).reshape((len(X_train), seq_len, 1))
    input_test = np.array([x for x in X_test]).reshape((len(X_test), seq_len, 1))
    input_val = np.array([x for x in X_val]).reshape((len(X_val), seq_len, 1))

    # 返回数据和索引
    return (input_train, Y_train, input_test, Y_test, input_val, Y_val, train_index, test_index, val_index)


from scipy.signal import welch


def compute_psd(segments, fs=250, nperseg=512, noverlap=256):
    # 返回形状 (num_segments, nfft//2+1)
    psds = []
    for seg in segments:
        f, Pxx = welch(seg, fs=fs, nperseg=nperseg, noverlap=noverlap)
        psds.append(Pxx)
    return np.stack(psds), f


def normalize_psd(psds):
    # 对数
    return np.log1p(psds)
    # 或者 min-max
    # return (psds - psds.min(axis=1, keepdims=True)) / (psds.ptp(axis=1, keepdims=True))


def positional_encoding(seq_len, d_model, n=10000):
    """
    Generate sinusoidal positional encoding for a sequence.
    Args:
        seq_len: int, length of the sequence
        d_model: int, feature dimension (must be even)
    Returns:
        A tensor of shape (seq_len, d_model).
    """
    P = np.zeros((seq_len, d_model), dtype=np.float32)
    for k in range(seq_len):
        for i in range(d_model // 2):
            denom = n ** (2 * i / d_model)
            P[k, 2 * i] = np.sin(k / denom)
            P[k, 2 * i + 1] = np.cos(k / denom)
    return tf.constant(P)


class TransformerEncoder(tf.keras.layers.Layer):
    def __init__(self, num_heads, d_model, dff, dropout_rate):
        super(TransformerEncoder, self).__init__()

        self.multi_head_attention = tf.keras.layers.MultiHeadAttention(key_dim=d_model, num_heads=num_heads)
        self.dropout = tf.keras.layers.Dropout(dropout_rate)
        self.layer_norm = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.dense = tf.keras.layers.Dense(dff, activation='relu')

    def call(self, inputs, training=True):
        attention_output = self.multi_head_attention(inputs, inputs)
        attention_output = self.dropout(attention_output, training=training)
        attention_output = self.layer_norm(inputs + attention_output)

        ffn_output = self.dense(attention_output)
        ffn_output = self.dropout(ffn_output, training=training)
        encoder_output = self.layer_norm(attention_output + ffn_output)

        return encoder_output


# Time domain branch with attention mechanism added
def time_domain_branch(input_shape):
    input_layer = Input(shape=input_shape)

    # Initial Conv1D and Residual Blocks
    x = Conv1D(64, kernel_size=10, padding='causal', activation='relu')(input_layer)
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

    # Adjust input layer to match dimensions for attention mechanism
    adjusted_input = Conv1D(64, kernel_size=1, activation='relu')(input_layer)

    # Use pooling to match dimensions for attention
    pooled_input = GlobalAveragePooling1D()(adjusted_input)

    # Use Dense + Reshape to match the temporal dimension of x
    time_steps = x.shape[1]  # Get the temporal dimension from x
    feature_dim = pooled_input.shape[-1]  # Feature dimension after pooling

    # Use Dense to project pooled input into correct size and Reshape to match temporal length
    repeated_input = Dense(time_steps * feature_dim, activation='relu')(pooled_input)
    repeated_input = Reshape((time_steps, feature_dim))(repeated_input)

    # Attention mechanism
    attention_output = MultiHeadAttention(num_heads=4, key_dim=64)(query=x, key=x, value=repeated_input)
    attention_output = LayerNormalization()(attention_output + x)  # Residual connection with attention output

    # BiLSTM layers
    x = Bidirectional(LSTM(64, activation="tanh", return_sequences=True))(attention_output)
    x = Dropout(0.2)(x)
    x = Bidirectional(LSTM(32, activation="tanh", return_sequences=True))(x)

    return Model(inputs=input_layer, outputs=x)


# Frequency domain branch
def frequency_domain_branch(input_shape, d_model=64, num_heads=4, dff=256, dropout_rate=0.1):
    input_layer = Input(shape=input_shape)

    # Initial Conv1D and Residual Blocks
    x = Conv1D(64, kernel_size=10, padding='causal', activation='relu')(input_layer)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.2)(x)

    x = Conv1D(64, kernel_size=10, padding='causal', activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.2)(x)

    x = Conv1D(64, kernel_size=10, padding='causal', activation='relu')(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(pool_size=2)(x)
    x = Dropout(0.2)(x)

    # Adjust input layer to match dimensions for attention mechanism
    adjusted_input = Conv1D(64, kernel_size=1, activation='relu')(x)

    # Use pooling to match dimensions for attention
    pooled_input = GlobalAveragePooling1D()(adjusted_input)

    # Use Dense + Reshape to match the temporal dimension of x
    time_steps = x.shape[1]  # Get the temporal dimension from x
    feature_dim = pooled_input.shape[-1]  # Feature dimension after pooling

    # Use Dense to project pooled input into correct size and Reshape to match temporal length
    repeated_input = Dense(time_steps * feature_dim, activation='relu')(pooled_input)
    repeated_input = Reshape((time_steps, feature_dim))(repeated_input)

    # --- 展平到时序 + 加位置编码 --- #

    x = repeated_input

    # 如果通道维 != d_model，则先投影
    if feature_dim != d_model:
        x = Dense(d_model)(x)

    # 位置编码
    pos_enc = positional_encoding(seq_len=time_steps, d_model=d_model)
    x = x + tf.expand_dims(pos_enc, axis=0)

    # Transformer 层
    attn_out = MultiHeadAttention(num_heads=num_heads, key_dim=d_model)(x, x)
    attn_out = Dropout(dropout_rate)(attn_out)
    out1 = LayerNormalization(epsilon=1e-6)(x + attn_out)

    ffn = tf.keras.Sequential([
        Dense(dff, activation='relu'),
        Dense(d_model)
    ])
    ffn_out = ffn(out1)
    ffn_out = Dropout(dropout_rate)(ffn_out)
    x = LayerNormalization(epsilon=1e-6)(out1 + ffn_out)

    # BiLSTM
    # x = Bidirectional(LSTM(64, return_sequences=True))(x)
    # x = Dropout(0.2)(x)
    # x = Bidirectional(LSTM(32, return_sequences=True))(x)

    return Model(inputs=input_layer, outputs=x)


# Extract signals and labels
signals = data['signals']
labels = data['output_label']
seq_len = 2500  # Assuming signal length is 2500

# 将信号转换为 numpy 数组进行处理
time_domain_data = np.array([np.array(signal) for signal in signals])
time_domain_data = time_domain_data[..., np.newaxis]  # 添加通道维度
print(f"Time domain data shape: {time_domain_data.shape}")



# ------ 1) 准备“全量”的时域/频域数据与标签（与原脚本一致，只是一次性准备） ------
signals = data['signals']
labels = data['output_label']
seq_len = 2500  # 与原脚本一致

# 时域信号 -> (N, 2500, 1)
time_domain_data = np.array([np.array(signal) for signal in signals])
time_domain_data = time_domain_data[..., np.newaxis]

# 计算 PSD -> 频域特征 (N, n_freq_bins, 1)
psds, freqs = compute_psd(time_domain_data.squeeze(), fs=250, nperseg=512, noverlap=256)
psds_norm = normalize_psd(psds)
frequency_domain_data = psds_norm[..., np.newaxis]

print(f"[ALL] time_domain_data: {time_domain_data.shape}")
print(f"[ALL] frequency_domain_data: {frequency_domain_data.shape}")

# 标签映射 & one-hot（与原脚本一致）
label_to_int = {'Bradycardia': 0, 'Ventricular_Flutter_Fib': 1, 'Tachycardia': 2, 'Ventricular_Tachycardia': 3}
y_all_int = np.array([label_to_int[y] for y in labels])
y_all_onehot = to_categorical(y_all_int, num_classes=4)

# 频域输入 shape（与原脚本一致：动态从数据拿）
freq_steps = frequency_domain_data.shape[1]
time_input_shape = (seq_len, 1)
frequency_input_shape = (freq_steps, 1)

# 类别权重（训练折内再根据 y_train 重新估计，这里保留你给的固定权重版本）
# 如需折内自适应，请将 class_weights_dict_1 替换为每折的计算结果。
class_weights_dict_1 = {0: 0.9856887298747764, 1: 0.9376094276094277, 2: 1.4515267175572518, 3: 1.8}

# 结果保存目录
base_dir = "Training_models/PPG_10s/Model_4nd_order_windows"
os.makedirs(base_dir, exist_ok=True)

# ------ 2) 定义一个函数：按原脚本“逐行”构建同构模型（不改任何结构/超参） ------
def make_model(time_input_shape, frequency_input_shape):
    # 与原脚本完全一致的两分支
    time_model = time_domain_branch(time_input_shape)
    frequency_model = frequency_domain_branch(frequency_input_shape)

    # 以下为你原脚本从 time_output/frequency_output 开始的对齐与注意力融合，逐行照搬
    time_output = time_model.output
    frequency_output = frequency_model.output

    # 局部降采样 + 裁剪
    #freq_down = AveragePooling1D(pool_size=4, strides=6, padding='valid')(frequency_output)
    #freq_aligned = Cropping1D(cropping=(2, 2))(freq_down)

    from tensorflow.keras.layers import UpSampling1D, ZeroPadding1D
    # freq_projected shape = (None,19,64)
    freq_down = UpSampling1D(size=1)(frequency_output)
    # 19→38
    freq_aligned = ZeroPadding1D(padding=(0, 39 - 32))(freq_down)
    # 38→39

    # 共享投影层
    shared_projection = Dense(64, activation='linear', name='shared_projection')
    time_projected = shared_projection(time_output)
    freq_projected = shared_projection(freq_aligned)

    # 通道注意力（你自定义的 ChannelAttention）
    attn_time = ChannelAttention()(time_projected)
    attn_freq = ChannelAttention()(freq_projected)
    weighted_time = Multiply()([time_projected, attn_time])
    weighted_freq = Multiply()([freq_projected, attn_freq])
    attention_concat = Concatenate(axis=-1)([weighted_time, weighted_freq])

    # 交叉注意力
    cross_att = MultiHeadAttention(num_heads=4, key_dim=32)(
        query=freq_projected, value=time_projected, key=time_projected
    )
    cross_att = LayerNormalization()(cross_att + freq_projected)

    # 自注意力（融合后）
    self_att = MultiHeadAttention(num_heads=4, key_dim=32)(
        query=attention_concat, value=attention_concat, key=attention_concat
    )
    self_att1 = LayerNormalization()(self_att + attention_concat)

    # TimeDistributed 降维
    self_att = TimeDistributed(Dense(64, activation='relu'), name='td_feature_reducer')(self_att1)

    # 门控融合
    gate = Dense(self_att.shape[-1], activation='sigmoid')(Concatenate()([cross_att, self_att]))
    attention_output = Add()([
        Multiply()([gate, cross_att]),
        Multiply()([Lambda(lambda x: 1 - x)(gate), self_att])
    ])

    # 分类头
    attention_output = Flatten()(attention_output)
    x = Dense(128, activation='relu')(attention_output)
    x = Dropout(0.2)(x)
    output_layer = Dense(4, activation='softmax')(x)

    # 最终模型与编译（与原脚本一致）
    model = Model(inputs=[time_model.input, frequency_model.input], outputs=output_layer)
    adam_optimizer = Adam(learning_rate=0.0005)
    model.compile(optimizer=adam_optimizer,
                  loss=tf.keras.losses.KLDivergence(),
                  metrics=['accuracy'])
    return model

# ------ 3) 五折交叉验证主循环 ------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

fold_metrics = []  # 收集每折指标
all_fold_preds = []  # 若需要后续做整体混淆矩阵
all_fold_trues = []

for fold_idx, (train_val_idx, test_idx) in enumerate(skf.split(time_domain_data, y_all_int), start=1):
    print(f"\n====================== Fold {fold_idx} / 5 ======================")
    # 从训练+验证池中再分出验证集（与原脚本 val_prop=0.2 一致）
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, val_idx = next(sss_val.split(train_val_idx, y_all_int[train_val_idx]))
    # train_val_idx 的子索引 -> 映射回全局索引
    train_indices = train_val_idx[train_idx]
    val_indices = train_val_idx[val_idx]
    test_indices = test_idx

    # 切片时域/频域数据与标签（两支路严格对齐）
    X_train_time = time_domain_data[train_indices]
    X_val_time   = time_domain_data[val_indices]
    X_test_time  = time_domain_data[test_indices]

    X_train_freq = frequency_domain_data[train_indices]
    X_val_freq   = frequency_domain_data[val_indices]
    X_test_freq  = frequency_domain_data[test_indices]

    y_train = y_all_onehot[train_indices]
    y_val   = y_all_onehot[val_indices]
    y_test  = y_all_onehot[test_indices]

    print("Train shapes (time/freq/y):", X_train_time.shape, X_train_freq.shape, y_train.shape)
    print("Val   shapes (time/freq/y):", X_val_time.shape,   X_val_freq.shape,   y_val.shape)
    print("Test  shapes (time/freq/y):", X_test_time.shape,  X_test_freq.shape,  y_test.shape)

    # （可选）也可按折重新计算类别权重；此处保持你给的固定 class_weights_dict_1
    # class_labels_fold = np.argmax(y_train, axis=1)
    # cw = compute_class_weight('balanced', classes=np.unique(class_labels_fold), y=class_labels_fold)
    # class_weights_dict_fold = {i: w for i, w in enumerate(cw)}
    class_weights_used = class_weights_dict_1

    # 回调：每折独立保存
    fold_dir = os.path.join(base_dir, f"fold_{fold_idx}")
    os.makedirs(fold_dir, exist_ok=True)
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=30, mode='min')
    ckpt_path = os.path.join(fold_dir, "PPG.best_fold.h5")
    model_save = tf.keras.callbacks.ModelCheckpoint(ckpt_path, monitor='val_accuracy',
                                                    save_best_only=True, mode='max')

    # 构建 & 训练（与原超参一致）
    model = make_model(time_input_shape, frequency_input_shape)
    model.summary()  # 可保留

    history = model.fit(
        [X_train_time, X_train_freq], y_train,
        validation_data=([X_val_time, X_val_freq], y_val),
        callbacks=[reduce_lr, model_save],
        class_weight=class_weights_used,
        epochs=160,
        batch_size=60,
        verbose=1
    )

    # 保存最终模型（每折）
    final_model_path = os.path.join(fold_dir, "PPG.final_run.keras")
    model.save(final_model_path)

    # 测试集评估
    test_loss, test_accuracy = model.evaluate([X_test_time, X_test_freq], y_test, verbose=0)
    print(f"[Fold {fold_idx}] Test Accuracy: {test_accuracy:.4f} | Test Loss: {test_loss:.4f}")

    # 预测与各类指标
    y_pred = model.predict([X_test_time, X_test_freq], verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)

    # 混淆矩阵可视化（每折）
    class_labels_plot = ['Brady', 'V_F', 'Tachy', 'V_T']
    cm = confusion_matrix(y_true_classes, y_pred_classes)
    disp = ConfusionMatrixDisplay(cm, display_labels=class_labels_plot)
    fig_cm, ax_cm = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax_cm)
    ax_cm.set_title(f"Confusion Matrix (Fold {fold_idx})")
    fig_cm.tight_layout()
    fig_cm.savefig(os.path.join(fold_dir, f"confusion_matrix_fold{fold_idx}.png"), dpi=600, bbox_inches='tight')
    plt.close(fig_cm)

    # 训练/验证曲线（每折）
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epochs');
    plt.ylabel('Accuracy');
    plt.legend();
    plt.title(f'Acc (Fold {fold_idx})')
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epochs');
    plt.ylabel('Loss');
    plt.legend();
    plt.title(f'Loss (Fold {fold_idx})')
    plt.tight_layout()
    plt.savefig(os.path.join(fold_dir, f'acc_loss_plot_fold{fold_idx}.png'), dpi=600, bbox_inches='tight')
    plt.close()

    # 评估汇总
    accuracy = accuracy_score(y_true_classes, y_pred_classes)
    precision = precision_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
    recall = recall_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
    f1 = f1_score(y_true_classes, y_pred_classes, average='weighted', zero_division=0)
    try:
        roc_auc = roc_auc_score(y_test, y_pred, average='weighted', multi_class='ovr')
    except Exception:
        roc_auc = np.nan


    # ====== 新增：每折 灵敏度/特异性（宏平均 + 按类） ======
    def calc_sens_spec(y_true, y_pred, num_classes):
        """
        返回：per-class sensitivity(list)、per-class specificity(list)、
             macro_sens(float)、macro_spec(float)
        """
        cm_local = confusion_matrix(y_true, y_pred, labels=range(num_classes))
        sens_list, spec_list = [], []
        total = cm_local.sum()
        for i in range(num_classes):
            TP = cm_local[i, i]
            FN = cm_local[i, :].sum() - TP
            FP = cm_local[:, i].sum() - TP
            TN = total - TP - FN - FP
            sens = TP / (TP + FN) if (TP + FN) > 0 else 0.0  # 灵敏度=召回
            spec = TN / (TN + FP) if (TN + FP) > 0 else 0.0  # 特异性
            sens_list.append(sens)
            spec_list.append(spec)
        return sens_list, spec_list, float(np.mean(sens_list)), float(np.mean(spec_list))


    num_classes = 4
    sens_list, spec_list, macro_sens, macro_spec = calc_sens_spec(
        y_true_classes, y_pred_classes, num_classes
    )
    # ====== 新增结束 ======

    # PR 曲线图（每折，含 micro-average）
    class_labels_full = ['Bradycardia', 'Ventricular_Flutter_Fib', 'Tachycardia', 'Ventricular_Tachycardia']
    plt.figure(figsize=(8, 6))
    y_true_ravel = y_test.ravel()
    y_pred_ravel = y_pred.ravel()
    precision_micro, recall_micro, _ = precision_recall_curve(y_true_ravel, y_pred_ravel)
    ap_micro = average_precision_score(y_test, y_pred, average='micro')
    plt.plot(recall_micro, precision_micro, linestyle='--', linewidth=2,
             label=f'micro-average (AP={ap_micro:.2f})')
    for i, label in enumerate(class_labels_full):
        p_i, r_i, _ = precision_recall_curve(y_test[:, i], y_pred[:, i])
        ap_i = average_precision_score(y_test[:, i], y_pred[:, i])
        plt.plot(r_i, p_i, label=f'{label} (AP={ap_i:.2f})')
    plt.xlabel('Recall');
    plt.ylabel('Precision');
    plt.title(f'PR Curve (Fold {fold_idx})');
    plt.legend(loc='best')
    plt.grid(True)
    plt.savefig(os.path.join(fold_dir, f'pr_curves_fold{fold_idx}.png'), dpi=600, bbox_inches='tight')
    plt.close()

    # ROC 曲线（每折，逐类）
    plt.figure(figsize=(10, 8))
    for i, name in enumerate(class_labels_full):
        fpr, tpr, _ = roc_curve(y_true_classes, y_pred[:, i], pos_label=i)
        roc_auc_i = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC={roc_auc_i:.2f})')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.xlabel('FPR');
    plt.ylabel('TPR');
    plt.title(f'ROC (Fold {fold_idx})');
    plt.legend(loc='lower right')
    plt.savefig(os.path.join(fold_dir, f'roc_curves_fold{fold_idx}.png'), dpi=600, bbox_inches='tight')
    plt.close()

    # —— 把本折所有指标一次性写入 ——（新增了灵敏度/特异性字段）
    fold_metrics.append({
        "fold": fold_idx,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "macro_sensitivity": macro_sens,  # 新增
        "macro_specificity": macro_spec,  # 新增
        "sens_per_class": sens_list,  # 新增（可选：用于按类汇总）
        "spec_per_class": spec_list  # 新增（可选：用于按类汇总）
    })
    all_fold_preds.append(y_pred_classes)
    all_fold_trues.append(y_true_classes)

# ------ 4) 五折结果汇总 ------
metrics_df = pd.DataFrame(fold_metrics)
print("\n===== 5-Fold CV Metrics =====")
print(metrics_df)


def _mean_std(col):
    return f"{metrics_df[col].mean():.4f} ± {metrics_df[col].std():.4f}"


print("\nAveraged over 5 folds:")
print(f"Accuracy : {_mean_std('accuracy')}")
print(f"Precision: {_mean_std('precision')}")
print(f"Recall   : {_mean_std('recall')}")
print(f"F1-score : {_mean_std('f1')}")
print(f"ROC-AUC  : {_mean_std('roc_auc')}")
print(f"Macro Sensitivity: {_mean_std('macro_sensitivity')}")  # 新增
print(f"Macro Specificity: {_mean_std('macro_specificity')}")  # 新增

# ===== 在 5-Fold 汇总后追加：标准差 ± 95% CI 输出 =====
from math import sqrt


def mean_std_ci(x, t_crit=2.776):  # df=5-1=4, 95% 双侧 ⇒ t=2.776
    x = np.asarray(x, dtype=float)
    n = x.size
    mean = x.mean()
    std = x.std(ddof=1)  # 无偏标准差
    se = std / sqrt(n)  # 标准误
    ci = t_crit * se  # 95% CI 半宽
    return mean, std, ci


def print_metric_with_ci(name, values):
    mean, std, ci = mean_std_ci(values)
    low, high = mean - ci, mean + ci
    print(f"{name:<20}: {mean:.4f} ± {std:.4f}  |  95% CI: [{low:.4f}, {high:.4f}] (±{ci:.4f})")


print("\nWith Standard Deviation and 95% Confidence Intervals (t-distribution, n=5):")
print_metric_with_ci("Accuracy", metrics_df["accuracy"].values)
print_metric_with_ci("Precision", metrics_df["precision"].values)
print_metric_with_ci("Recall", metrics_df["recall"].values)
print_metric_with_ci("F1-score", metrics_df["f1"].values)
# ROC-AUC 可能有 NaN（若某折失败），先过滤
roc_vals = metrics_df["roc_auc"].dropna().values
if roc_vals.size >= 2:  # 至少两个样本才有意义
    print_metric_with_ci("ROC-AUC", roc_vals)
else:
    print("ROC-AUC            : insufficient valid folds to compute CI.")

# ===== 新增：灵敏度/特异性的 CI 汇总（宏平均 + 按类） =====
print_metric_with_ci("Macro Sensitivity", metrics_df["macro_sensitivity"].values)
print_metric_with_ci("Macro Specificity", metrics_df["macro_specificity"].values)

# ----- 按“类别”聚合并打印（基于 fold_metrics 中保存的 per-class 列表） -----
class_names = ['Bradycardia', 'Ventricular_Flutter_Fib', 'Tachycardia', 'Ventricular_Tachycardia']
sens_by_class = [[] for _ in range(len(class_names))]
spec_by_class = [[] for _ in range(len(class_names))]
for row in fold_metrics:
    for i in range(len(class_names)):
        sens_by_class[i].append(row["sens_per_class"][i])
        spec_by_class[i].append(row["spec_per_class"][i])

print("\n=== Per-class Sensitivity (5-fold) ===")
for i, name in enumerate(class_names):
    print_metric_with_ci(f"Sensitivity[{name}]", np.array(sens_by_class[i]))

print("\n=== Per-class Specificity (5-fold) ===")
for i, name in enumerate(class_names):
    print_metric_with_ci(f"Specificity[{name}]", np.array(spec_by_class[i]))

# （可选）整体混淆矩阵（把五折测试集合并）
all_fold_preds = np.concatenate(all_fold_preds, axis=0)
all_fold_trues = np.concatenate(all_fold_trues, axis=0)
cm_all = confusion_matrix(all_fold_trues, all_fold_preds)
disp_all = ConfusionMatrixDisplay(cm_all, display_labels=['Brady', 'V_F', 'Tachy', 'V_T'])
fig_all, ax_all = plt.subplots(figsize=(6, 6))
disp_all.plot(ax=ax_all)
ax_all.set_title("Confusion Matrix (All Test Splits of 5-Fold)")
fig_all.tight_layout()
fig_all.savefig(os.path.join(base_dir, "confusion_matrix_5fold_all.png"), dpi=600, bbox_inches='tight')
plt.close(fig_all)
