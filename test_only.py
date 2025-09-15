# test_only.py
import os
import argparse
from pathlib import Path
import numpy as np
import yaml
import tensorflow as tf
import keras  # 使用 Keras 3 的加载入口，支持 safe_mode=False

# ---------------- 项目内模块 ----------------
from tools import set_seed, configure_gpu_or_cpu, new_run_dir, snapshot_sources
from data import (
    load_df_from_pkl, prepare_splits, compute_psd_all, normalize_psd, build_freq_inputs
)
from eval import evaluate_and_dump          # 负责算指标并保存 metrics.json
from viz import plot_confusion_matrix, plot_roc_pr
from models import ChannelAttention         # 自定义层（必须注册）

try:
    from models import DeformableConv1D
    HAS_DCN = True
except Exception:
    HAS_DCN = False


from bench import benchmark_inference, plot_quick_charts


# ------------- CLI -------------
def parse_args():
    ap = argparse.ArgumentParser(description="Test-only: load a trained model and evaluate on TEST set.")
    ap.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config.")
    ap.add_argument("--model_path", type=str, required=True, help="Path to trained model (.keras / .h5).")
    ap.add_argument("--run_dir", type=str, default="",
                    help="(Optional) Output folder; default = auto timestamp under outputs/eval_runs")
    ap.add_argument("--reuse_split_from", type=str, default="",
                    help="(Optional) A run folder that contains train_index.npy/val_index.npy/test_index.npy. "
                         "If given, we will reuse its split for perfect reproducibility.")
    return ap.parse_args()


# ------------- 切分加载（可复用旧索引）-------------
def load_split_indices(df, seq_len, cfg, reuse_split_from=None):
    """
    返回：Xtr_t, ytr, Xte_t, yte, Xva_t, yva, tr, te, va, all_time
    若 reuse_split_from 提供且存在索引文件，则按该索引强制切分，确保测试集完全一致。
    """
    # 先按配置生成一次（得到 y 的 one-hot 编码与映射）
    Xtr_t, ytr, Xte_t, yte, Xva_t, yva, tr, te, va = prepare_splits(
        df, seq_len,
        test_prop=cfg["data"]["split"]["test_size"],
        val_prop=cfg["data"]["split"]["val_size"],
        random_state=cfg["data"]["split"]["random_state"]
    )


    all_time = np.array([np.array(s) for s in df['signals']], dtype=np.float32).reshape((-1, seq_len, 1))


    if reuse_split_from:
        src = Path(reuse_split_from)
        tr_p, va_p, te_p = src / "train_index.npy", src / "val_index.npy", src / "test_index.npy"
        if tr_p.exists() and va_p.exists() and te_p.exists():
            tr = np.load(tr_p)
            va = np.load(va_p)
            te = np.load(te_p)
            Xtr_t = all_time[tr]
            Xva_t = all_time[va]
            Xte_t = all_time[te]
            print(f"[INFO] Reused split indices from: {src}")
        else:
            print(f"[WARN] Not found split indices in {src}, using freshly generated split.")

    return Xtr_t, ytr, Xte_t, yte, Xva_t, yva, tr, te, va, all_time



def main():

    DEFAULT_MODEL_PATH = "outputs/PPG.final_run.keras"

    DEFAULT_SPLIT_FROM = ""

    # 若没通过命令行传参，在此注入便捷默认
    import sys
    if "--model_path" not in sys.argv:
        sys.argv += ["--model_path", DEFAULT_MODEL_PATH]
    if "--config" not in sys.argv:
        sys.argv += ["--config", "config.yaml"]
    # 可选：自动复用与模型同目录的切分
    if "--reuse_split_from" not in sys.argv and DEFAULT_SPLIT_FROM == "":
        cand = Path(DEFAULT_MODEL_PATH).parent
        if (cand / "test_index.npy").exists():
            sys.argv += ["--reuse_split_from", str(cand)]
    args = parse_args()


    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    configure_gpu_or_cpu(cfg.get("device", "gpu"))


    run_dir = Path(args.run_dir) if args.run_dir else new_run_dir(base="outputs/eval_runs", exp_name="test_eval")
    (run_dir / "figs").mkdir(parents=True, exist_ok=True)

    # ===== 加载模型（允许 Lambda）=====
    custom_objects = {"ChannelAttention": ChannelAttention}
    if HAS_DCN:
        custom_objects["DeformableConv1D"] = DeformableConv1D

    model = keras.models.load_model(
        args.model_path,
        custom_objects=custom_objects,
        safe_mode=False,
        compile=False
    )
    print(f"[INFO] Loaded model: {args.model_path}")


    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-4),
        loss=keras.losses.KLDivergence(),
        metrics=["accuracy"]
    )
    print("[INFO] Model compiled for evaluation.")

    # ===== 数据：切分 & 频域特征 =====
    df = load_df_from_pkl(cfg["data"]["pkl_path"])
    seq_len = cfg["data"]["seq_len"]

    Xtr_t, ytr, Xte_t, yte, Xva_t, yva, tr, te, va, all_time = load_split_indices(
        df, seq_len, cfg, reuse_split_from=args.reuse_split_from
    )


    psds, _ = compute_psd_all(
        all_time,
        fs=cfg["data"]["fs"],
        nperseg=cfg["data"]["psd"]["nperseg"],
        noverlap=cfg["data"]["psd"]["noverlap"],
    )
    psds_norm = normalize_psd(psds)
    Xtr_f, Xte_f, Xva_f = build_freq_inputs(psds_norm, tr, te, va)


    cm, y_pred, y_true_cls = evaluate_and_dump(model, Xte_t, Xte_f, yte, run_dir)
    plot_confusion_matrix(cm, run_dir)
    plot_roc_pr(y_true_cls, y_pred, yte, run_dir)


    bench_res = benchmark_inference(
        model,
        Xte_t, Xte_f,
        run_dir,
        batch_sizes=(1, 8, 16, 32),
        warmup_batches=5,
        timed_batches=30,
        repeats=2,
        save_latency_hist=True
    )
    print(f"[BENCH] Summary saved to: {run_dir / 'bench' / 'bench_summary.json'}")


    plot_quick_charts(run_dir)


    print(f"[DONE] 测试完成，结果已保存到: {run_dir}")


if __name__ == "__main__":
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    main()
