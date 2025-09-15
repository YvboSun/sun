# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from scipy.signal import welch, find_peaks


FS = 250  #
W = 2500  #
S_REF = 250
S_MIN, S_MAX = 125, 500
BETA = 1.0  # 类权重幂次
SEED = 2025
RNG = np.random.default_rng(SEED)


N_PERSEG = 512
N_OVERLAP = 256
WINDOW = "hamming"

# 去重参数（相关性）
DEDUP = True
DEDUP_CORR_TH = 0.995  # 相关性阈值，过高的相邻窗口将去重


# SQI 质量门限（简单示例，可换成更严格的算法）
@dataclass
class SQIThreshold:
    amp_min: float = 1e-3  # 信号振幅最小阈值
    amp_max: float = 5.0  # 信号振幅最大阈值（防止爆值）
    peaks_min: int = 3  # 10s内至少出现的峰数（避免完全平坦）
    zcr_min: float = 0.005  # 零交叉率下限
    zcr_max: float = 0.5  # 零交叉率上限（过高可能是噪声）


SQI = SQIThreshold()


# ----------------------------
# 工具函数
# ----------------------------
def simple_sqi_pass(seg: np.ndarray, fs: int = FS, sqi: SQIThreshold = SQI) -> bool:
    """非常轻量的SQI门限：振幅、峰值数、零交叉率"""
    x = seg.astype(np.float32)
    amp = float(np.ptp(x))
    if not (sqi.amp_min <= amp <= sqi.amp_max):
        return False
    # 峰值：用相对宽松阈值，避免过严过滤
    # 可考虑以x.std()或自适应阈值
    height = np.mean(x) + 0.1 * np.std(x)
    peaks, _ = find_peaks(x, height=height)
    if len(peaks) < sqi.peaks_min:
        return False
    # 零交叉率
    zc = np.sum(np.diff(np.signbit(x))) / (len(x) - 1 + 1e-9)
    if not (sqi.zcr_min <= zc <= sqi.zcr_max):
        return False
    return True


def class_weights_and_strides(labels: List, s_ref=S_REF, s_min=S_MIN, s_max=S_MAX, beta=BETA):

    counts = Counter(labels)
    N_total = sum(counts.values())
    K = len(counts)

    w = {c: N_total / (K * counts[c]) for c in counts}
    w_bar = sum(w.values()) / K
    w_tilde = {c: w[c] / w_bar for c in counts}

    def stride_of(c):
        s = int(round(s_ref / (w_tilde[c] ** beta)))
        return max(s_min, min(s_max, s))

    S = {c: stride_of(c) for c in counts}
    return counts, w, w_tilde, S


def welch_psd_batch(x_batch: np.ndarray, fs=FS, nperseg=N_PERSEG, noverlap=N_OVERLAP, window=WINDOW):
    """
    x_batch: (N, W) 或 (N, W, 1)
    返回: psd_log_norm: (N, F, 1), freqs: (F,)
    """
    if x_batch.ndim == 3:
        x_batch = x_batch[..., 0]
    psds = []
    for x in x_batch:
        f, Pxx = welch(x, fs=fs, nperseg=nperseg, noverlap=noverlap, window=window)
        psds.append(Pxx)
    psds = np.stack(psds, axis=0)  # (N, F)
    # 归一化：log1p + per-sample min-max
    psd_log = np.log1p(psds)
    psd_min = psd_log.min(axis=1, keepdims=True)
    psd_ptp = np.ptp(psd_log, axis=1, keepdims=True) + 1e-12
    psd_norm = (psd_log - psd_min) / psd_ptp
    return psd_norm[..., None], f  # (N, F, 1)


def corr_dedup_keep_unique(X: List[np.ndarray], th: float = DEDUP_CORR_TH) -> List[int]:
    """

    """
    keep = []
    if not X:
        return keep
    keep.append(0)
    for i in range(1, len(X)):
        xi = X[i].ravel()
        unique = True
        for k in keep:
            xk = X[k].ravel()
            # 皮尔逊相关
            num = np.corrcoef(xi, xk)[0, 1]
            if num >= th:
                unique = False
                break
        if unique:
            keep.append(i)
    return keep



def build_wasw_dataset(
        train_meta: pd.DataFrame,
        fs: int = FS,
        wlen: int = W,
        s_ref: int = S_REF,
        s_min: int = S_MIN,
        s_max: int = S_MAX,
        beta: float = BETA,
        target_policy: str = "max",
        per_patient_cap: Optional[int] = None,
        use_sqi: bool = True,
        do_dedup: bool = DEDUP,
        dedup_corr_th: float = DEDUP_CORR_TH,
):
    """
    输入:
        train_meta: DataFrame, 包含列 [patient_id, event_id, label, signal]
    输出:
        X_time: (N, wlen, 1)
        X_freq: (N, F, 1)
        y_labels: list[str] 或 list[int]
        stats: dict（
        provenance_df:
        freqs: 频率轴
    """
    assert set(["patient_id", "event_id", "label", "signal"]).issubset(train_meta.columns)


    labels_all = train_meta["label"].tolist()
    counts_raw, w, w_tilde, strides = class_weights_and_strides(labels_all, s_ref, s_min, s_max, beta)


    if target_policy == "max":
        T = max(counts_raw.values())
        T_c = {c: T for c in counts_raw}
    elif isinstance(target_policy, dict):
        T_c = target_policy
    else:
        raise ValueError("target_policy must be 'max' or a dict per class: {label: target_count}")


    rng = RNG
    windows, y_labels, prov = [], [], []
    per_patient_counter = defaultdict(int)
    class_counter = Counter()

    for row in train_meta.itertuples(index=False):
        pid, eid, c, x = row.patient_id, row.event_id, row.label, row.signal
        s = strides[c]

        if per_patient_cap is not None and per_patient_counter[pid] >= per_patient_cap:
            continue

        jitter = int(rng.integers(0, max(1, s // 3)))
        added_here = 0
        for start in range(jitter, len(x) - wlen + 1, s):
            seg = x[start:start + wlen].astype(np.float32)
            # SQI
            if use_sqi and not simple_sqi_pass(seg, fs=fs, sqi=SQI):
                continue
            windows.append(seg[:, None])  # (wlen,1)
            y_labels.append(c)
            prov.append((pid, eid, int(start), int(s), SEED))
            class_counter[c] += 1
            added_here += 1
            # 达到类目标量则停止该类继续采样（全局）
            if class_counter[c] >= T_c[c]:
                break
        per_patient_counter[pid] += added_here


    if do_dedup and len(windows) > 1:
        keep_idx = corr_dedup_keep_unique(windows, th=dedup_corr_th)
        windows = [windows[i] for i in keep_idx]
        y_labels = [y_labels[i] for i in keep_idx]
        prov = [prov[i] for i in keep_idx]

    X_time = np.asarray(windows, dtype=np.float32)  # (N, W, 1)
    y_labels_out = np.array(y_labels)


    X_freq, freqs = welch_psd_batch(X_time[..., 0], fs=fs, nperseg=N_PERSEG, noverlap=N_OVERLAP, window=WINDOW)


    counts_after = Counter(y_labels_out.tolist())
    provenance_df = pd.DataFrame(prov, columns=["patient_id", "event_id", "start", "stride", "seed"])

    stats = {
        "counts_raw": dict(counts_raw),
        "class_weights": w,
        "class_weights_tilde": w_tilde,
        "strides": strides,
        "target_per_class": T_c,
        "counts_after": dict(counts_after),
        "n_samples_time": int(X_time.shape[0]),
        "n_samples_freq": int(X_freq.shape[0]),
        "window_len": int(wlen),
        "welch": {
            "nperseg": N_PERSEG,
            "noverlap": N_OVERLAP,
            "window": WINDOW,
            "fs": fs,
            "freq_bins": int(X_freq.shape[1])
        }
    }
    return X_time, X_freq, y_labels_out, stats, provenance_df, freqs



# train_meta = pd.DataFrame({
#     "patient_id": [...],
#     "event_id": [...],
#     "label": [...],               # e.g., 'Bradycardia','V_F','Tachycardia','V_T'
#     "signal": [...],              # numpy 1D arrays
# })

# X_time, X_freq, y_labels, stats, provenance, freqs = build_wasw_dataset(
#     train_meta,
#     fs=FS,
#     wlen=W,
#     s_ref=S_REF,
#     s_min=S_MIN,
#     s_max=S_MAX,
#     beta=BETA,
#     target_policy="max",
#     per_patient_cap=None,
#     use_sqi=True,
#     do_dedup=True,
#     dedup_corr_th=0.995
# )


# classes = sorted(np.unique(y_labels).tolist())
# class_to_idx = {c:i for i,c in enumerate(classes)}
# y_onehot = np.eye(len(classes), dtype=np.float32)[np.vectorize(class_to_idx.get)(y_labels)]
# print(X_time.shape, X_freq.shape, y_onehot.shape)
# print(stats)
# print(provenance.head())
