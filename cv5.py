import os
from pathlib import Path
import yaml
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

# 项目内模块
from tools import set_seed, configure_gpu_or_cpu, new_run_dir, snapshot_sources, save_json
from data import load_df_from_pkl, compute_psd_all, normalize_psd
from models import build_ppg_model
from train import train
from eval import evaluate_and_dump
from viz import plot_training_curves, plot_confusion_matrix, plot_roc_pr

# ---------------------- 配置 ----------------------
LABEL_ORDER = ['Bradycardia', 'Ventricular_Flutter_Fib', 'Tachycardia', 'Ventricular_Tachycardia']

def labels_to_onehot(y_int, num_classes=4):
    y = np.zeros((len(y_int), num_classes), dtype=np.float32)
    y[np.arange(len(y_int)), y_int] = 1.0
    return y

def get_label_mapping(df):

    mapping = {name: i for i, name in enumerate(LABEL_ORDER)}
    y_int = np.array([mapping[lbl] for lbl in df['output_label']])
    return mapping, y_int


def main(cfg_path="config.yaml", n_splits=5):
    # 读取配置
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    configure_gpu_or_cpu(cfg.get("device", "gpu"))


    root_dir = new_run_dir(base="outputs/cv_runs", exp_name=f"{cfg['experiment_name']}_cv{n_splits}")
    (Path(root_dir) / "figs").mkdir(parents=True, exist_ok=True)


    df = load_df_from_pkl(cfg["data"]["pkl_path"])
    seq_len = cfg["data"]["seq_len"]
    fs = cfg["data"]["fs"]


    all_time = np.array([np.array(s) for s in df['signals']], dtype=np.float32).reshape((-1, seq_len, 1))


    psds, _ = compute_psd_all(all_time, fs=fs,
                              nperseg=cfg["data"]["psd"]["nperseg"],
                              noverlap=cfg["data"]["psd"]["noverlap"])
    psds_norm = normalize_psd(psds)

    freq_steps = psds_norm.shape[1]
    all_freq = psds_norm[..., np.newaxis].astype(np.float32)


    label_map, y_int = get_label_mapping(df)


    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg["data"]["split"]["random_state"])


    fold_metrics = []

    print(f"[INFO] Start {n_splits}-fold CV. Root dir: {root_dir}")
    for fold_idx, (trainval_idx, test_idx) in enumerate(skf.split(all_time, y_int), start=1):
        print(f"\n========== Fold {fold_idx}/{n_splits} ==========")


        sss = StratifiedShuffleSplit(
            n_splits=1,
            test_size=cfg["data"]["split"]["val_size"],
            random_state=cfg["data"]["split"]["random_state"]
        )
        y_trainval = y_int[trainval_idx]
        tr_sub_idx, va_sub_idx = next(sss.split(trainval_idx, y_trainval))
        train_idx = trainval_idx[tr_sub_idx]
        val_idx   = trainval_idx[va_sub_idx]


        Xtr_t, Xva_t, Xte_t = all_time[train_idx], all_time[val_idx], all_time[test_idx]
        Xtr_f, Xva_f, Xte_f = all_freq[train_idx], all_freq[val_idx], all_freq[test_idx]
        ytr_oh = labels_to_onehot(y_int[train_idx], num_classes=len(LABEL_ORDER))
        yva_oh = labels_to_onehot(y_int[val_idx],   num_classes=len(LABEL_ORDER))
        yte_oh = labels_to_onehot(y_int[test_idx],  num_classes=len(LABEL_ORDER))


        fold_dir = Path(root_dir) / f"fold-{fold_idx}"
        (fold_dir / "figs").mkdir(parents=True, exist_ok=True)


        np.save(fold_dir / "train_index.npy", train_idx)
        np.save(fold_dir / "val_index.npy",   val_idx)
        np.save(fold_dir / "test_index.npy",  test_idx)

        #
        model = build_ppg_model(seq_len=seq_len, freq_steps=freq_steps)


        if cfg["train"].get("class_weights_fixed"):
            cw = {int(k): float(v) for k, v in cfg["train"]["class_weights_fixed"].items()}
        else:

            from sklearn.utils.class_weight import compute_class_weight
            cls = np.unique(y_int)
            w = compute_class_weight(class_weight='balanced', classes=cls, y=y_int[train_idx])
            cw = {int(k): float(v) for k, v in zip(cls, w)}

        history = train(model,
                        ((Xtr_t, Xtr_f, ytr_oh), (Xva_t, Xva_f, yva_oh)),
                        cfg,
                        fold_dir)


        plot_training_curves(history, fold_dir)


        cm, y_pred, y_true_cls = evaluate_and_dump(model, Xte_t, Xte_f, yte_oh, fold_dir)
        plot_confusion_matrix(cm, fold_dir)
        plot_roc_pr(y_true_cls, y_pred, yte_oh, fold_dir)


        import json
        with open(fold_dir / "metrics.json", "r", encoding="utf-8") as f:
            m = json.load(f)
        fold_metrics.append(m)


    keys_to_agg = [
        "accuracy", "macro_f1", "weighted_f1",
        "roc_auc_weighted", "pr_ap_micro", "pr_ap_macro"
    ]
    summary = {}
    for k in keys_to_agg:
        vals = [fm.get(k) for fm in fold_metrics if fm.get(k) is not None]
        if len(vals) > 0:
            summary[k] = {
                "mean": float(np.mean(vals)),
                "std":  float(np.std(vals))
            }

    save_json({"per_fold": fold_metrics, "summary": summary}, Path(root_dir) / "cv_summary.json")
    #snapshot_sources(Path(root_dir))
    print("\n[CV DONE] Summary saved to:", Path(root_dir) / "cv_summary.json")
    print("[Root dir]", root_dir)


if __name__ == "__main__":
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    main()
