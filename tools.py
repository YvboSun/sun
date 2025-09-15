import os, random, json, time, shutil
from pathlib import Path
import numpy as np
import tensorflow as tf

def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)




def configure_gpu_or_cpu(device="gpu"):
    gpus = tf.config.list_physical_devices('GPU')
    if device.lower() == "gpu" and gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            tf.config.set_visible_devices(gpus[0], 'GPU')
            print(f"[INFO] 使用GPU: {gpus[0]}")
        except RuntimeError as e:
            print(e)
    else:
        try:
            tf.config.set_visible_devices([], 'GPU')
        except Exception:
         pass
        print("[WARN] 未使用GPU，改用CPU")




def new_run_dir(base="outputs/runs", exp_name="exp"):
    ts = time.strftime("%Y%m%d-%H%M%S")
    run_dir = Path(base) / f"{exp_name}-{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "figs").mkdir(parents=True, exist_ok=True)
    return run_dir




def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)




def snapshot_sources(dst_dir: Path, src_dir: str = "."):
    """可选：归档源码快照，助于完全复现。"""
    try:
        shutil.make_archive(str(dst_dir / "src_snapshot"), "zip", root_dir=src_dir)
    except Exception:
        pass