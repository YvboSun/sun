import os, yaml
import numpy as np
from pathlib import Path
import tensorflow as tf


from tools import set_seed, configure_gpu_or_cpu, new_run_dir, snapshot_sources
from tools import save_json
from data import load_df_from_pkl, prepare_splits, compute_psd_all, normalize_psd, build_freq_inputs, compute_or_load_class_weights
from models import build_ppg_model
from train import train
from eval import evaluate_and_dump
from viz import plot_training_curves, plot_confusion_matrix, plot_roc_pr




def main(cfg_path="config.yaml", task="train"):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)


    set_seed(cfg["seed"])
    configure_gpu_or_cpu(cfg.get("device", "gpu"))


    run_dir = new_run_dir(exp_name=cfg["experiment_name"])



    df = load_df_from_pkl(cfg["data"]["pkl_path"])
    seq_len = cfg["data"]["seq_len"]
    Xtr_t, ytr, Xte_t, yte, Xva_t, yva, tr, te, va = prepare_splits(
        df, seq_len,
        test_prop=cfg["data"]["split"]["test_size"],
        val_prop=cfg["data"]["split"]["val_size"],
        random_state=cfg["data"]["split"]["random_state"],
    )
    np.save(Path(run_dir)/"train_index.npy", tr)
    np.save(Path(run_dir)/"test_index.npy", te)
    np.save(Path(run_dir)/"val_index.npy", va)


    time_all = np.array([np.array(s) for s in df['signals']]).reshape((-1, seq_len, 1))
    psds, freqs = compute_psd_all(
        time_all,
        fs=cfg["data"]["fs"],
        nperseg=cfg["data"]["psd"]["nperseg"],
        noverlap=cfg["data"]["psd"]["noverlap"],
    )
    psds_norm = normalize_psd(psds)
    Xtr_f, Xte_f, Xva_f = build_freq_inputs(psds_norm, tr, te, va)
    freq_steps = Xtr_f.shape[1]



    cw = compute_or_load_class_weights(ytr, cfg["train"].get("class_weights_fixed"))
    cfg["_class_weights"] = cw



    model = build_ppg_model(seq_len=seq_len, freq_steps=freq_steps)


    if task == "train":
        hist = train(model, ((Xtr_t, Xtr_f, ytr), (Xva_t, Xva_f, yva)), cfg, run_dir)
        plot_training_curves(hist, run_dir)



    cm, y_pred, y_true_cls = evaluate_and_dump(model, Xte_t, Xte_f, yte, run_dir)
    plot_confusion_matrix(cm, run_dir)
    plot_roc_pr(y_true_cls, y_pred, yte, run_dir)



    #snapshot_sources(Path(run_dir))


    print(f"[DONE] 结果在: {run_dir}")




if __name__ == "__main__":
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    main("config.yaml", task="train")