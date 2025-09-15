import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from scipy.signal import welch


LABEL2ID = {
    'Bradycardia': 0,
    'Ventricular_Flutter_Fib': 1,
    'Tachycardia': 2,
    'Ventricular_Tachycardia': 3
}




def load_df_from_pkl(pkl_path: str) -> pd.DataFrame:
    df = pd.read_pickle(pkl_path)
    assert "signals" in df.columns and "output_label" in df.columns
    return df




def _to_time_array(series, seq_len: int):
    arr = np.array([np.array(s) for s in series])
    return arr.reshape((len(arr), seq_len, 1))




def prepare_splits(df: pd.DataFrame, seq_len: int, test_prop=0.2, val_prop=0.2, random_state=42):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_prop, random_state=random_state)
    tr1, te = next(sss.split(df['signals'], df['output_label']))
    train_df, test_df = df.iloc[tr1], df.iloc[te]


    val_adj = val_prop / (1 - test_prop)
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_adj, random_state=random_state)
    tr2, va2 = next(sss_val.split(train_df['signals'], train_df['output_label']))
    train_df, val_df = train_df.iloc[tr2], train_df.iloc[va2]


    tr = tr1[tr2]; va = tr1[va2]


    Xtr_t = _to_time_array(train_df['signals'], seq_len)
    Xte_t = _to_time_array(test_df['signals'], seq_len)
    Xva_t = _to_time_array(val_df['signals'], seq_len)


    ytr = tf.keras.utils.to_categorical([LABEL2ID[l] for l in train_df['output_label']], 4)
    yte = tf.keras.utils.to_categorical([LABEL2ID[l] for l in test_df['output_label']], 4)
    yva = tf.keras.utils.to_categorical([LABEL2ID[l] for l in val_df['output_label']], 4)


    return Xtr_t, ytr, Xte_t, yte, Xva_t, yva, tr, te, va




def compute_psd_all(time_data, fs=250, nperseg=512, noverlap=256):
    if time_data.ndim == 3:
        time_data = time_data.squeeze(-1)
    psds = []
    for seg in time_data:
        f, Pxx = welch(seg, fs=fs, nperseg=nperseg, noverlap=noverlap)
        psds.append(Pxx)
    return np.stack(psds), f




def normalize_psd(psds):
    return np.log1p(psds)




def build_freq_inputs(psds_norm, tr, te, va):
    freq_all = psds_norm[..., np.newaxis]
    return freq_all[tr], freq_all[te], freq_all[va]




def compute_or_load_class_weights(y_train_onehot, fixed=None):
    if fixed is not None and len(fixed) == y_train_onehot.shape[1]:
        return {int(k): float(v) for k, v in fixed.items()}
    labels = np.argmax(y_train_onehot, axis=1)
    classes = np.unique(labels)
    weights = compute_class_weight('balanced', classes=classes, y=labels)
    return {int(c): float(w) for c, w in zip(classes, weights)}