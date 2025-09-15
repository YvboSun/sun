# bench.py
import time, json, os
from pathlib import Path
import numpy as np

import tensorflow as tf

try:
    import psutil
except Exception:
    psutil = None

try:
    import pynvml
    pynvml.nvmlInit()
    _NV_AVAILABLE = True
except Exception:
    _NV_AVAILABLE = False


def _now_ms():
    return time.perf_counter() * 1000.0


def _available_device():
    gpus = tf.config.list_physical_devices("GPU")
    return "GPU" if gpus else "CPU"


def _get_gpu_mem_info():

    try:

        info = tf.config.experimental.get_memory_info("GPU:0")
        used = info["current"] / (1024 * 1024)
        total = info["peak"] / (1024 * 1024)
        return round(used, 1), round(total, 1)
    except Exception:
        pass
    if _NV_AVAILABLE:
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            return round(mem.used / (1024**2), 1), round(mem.total / (1024**2), 1)
        except Exception:
            return None, None
    return None, None


def _sample_system_usage(proc=None):

    res = {}
    if psutil:
        if proc is None:
            proc = psutil.Process(os.getpid())

        res["cpu_percent"] = proc.cpu_percent(interval=None)
        res["ram_mb"] = round(proc.memory_info().rss / (1024**2), 1)
    else:
        res["cpu_percent"] = None
        res["ram_mb"] = None

    if _NV_AVAILABLE:
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            res["gpu_util"] = util.gpu
        except Exception:
            res["gpu_util"] = None
    else:
        res["gpu_util"] = None

    used, total = _get_gpu_mem_info()
    res["gpu_mem_used_mb"] = used
    res["gpu_mem_total_mb"] = total
    return res


def _percentiles(arr, ps=(50, 90, 95, 99)):
    if len(arr) == 0:
        return {f"p{p}": None for p in ps}
    res = {}
    for p in ps:
        res[f"p{p}"] = float(np.percentile(arr, p))
    return res


def benchmark_inference(
    model,
    X_te_t,
    X_te_f,
    run_dir,
    batch_sizes=(1, 8, 16, 32),
    warmup_batches=5,
    timed_batches=30,
    repeats=1,
    save_latency_hist=True,
):
    """

    """
    out_dir = Path(run_dir) / "bench"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = _available_device()
    total_params = int(model.count_params())


    @tf.function(jit_compile=False)
    def _forward(a, b):
        return model([a, b], training=False)


    N = X_te_t.shape[0]
    results = {
        "device": device,
        "total_params": total_params,
        "batches": {},
    }

    proc = psutil.Process(os.getpid()) if psutil else None

    for bs in batch_sizes:
        lat_ms = []
        sys_samples = []


        num_batches = N // bs
        if num_batches == 0:
            continue


        for i in range(warmup_batches):
            s = i % num_batches
            a = X_te_t[s*bs:(s+1)*bs]
            b = X_te_f[s*bs:(s+1)*bs]
            _ = _forward(a, b)


        batches_to_run = min(timed_batches, num_batches) * repeats
        for r in range(repeats):
            for i in range(min(timed_batches, num_batches)):
                s = i % num_batches
                a = X_te_t[s*bs:(s+1)*bs]
                b = X_te_f[s*bs:(s+1)*bs]
                t0 = _now_ms()
                _ = _forward(a, b)
                t1 = _now_ms()
                lat_ms.append(t1 - t0)


                sys_samples.append(_sample_system_usage(proc))

        lat_ms = np.array(lat_ms, dtype=np.float64)
        # 每样本延迟（ms）与吞吐（样本/秒）
        per_sample_ms = lat_ms / bs
        thrpt_sps = float((bs * 1000.0) / np.mean(lat_ms))  # samples/sec

        # 保存延迟明细
        csv_path = out_dir / f"latency_bs{bs}.csv"
        np.savetxt(csv_path, lat_ms, delimiter=",", fmt="%.3f")


        def _avg(k):
            vals = [x.get(k) for x in sys_samples if x.get(k) is not None]
            return float(np.mean(vals)) if vals else None

        batch_stats = {
            "batch_size": bs,
            "batches_measured": int(batches_to_run),
            "latency_ms": {
                "mean": float(np.mean(lat_ms)),
                "std": float(np.std(lat_ms)),
                **_percentiles(lat_ms),
            },
            "per_sample_latency_ms": {
                "mean": float(np.mean(per_sample_ms)),
                "p50": float(np.percentile(per_sample_ms, 50)),
                "p95": float(np.percentile(per_sample_ms, 95)),
            },
            "throughput_samples_per_sec": thrpt_sps,
            "system_usage_avg": {
                "cpu_percent": _avg("cpu_percent"),
                "ram_mb": _avg("ram_mb"),
                "gpu_util_percent": _avg("gpu_util"),
                "gpu_mem_used_mb": _avg("gpu_mem_used_mb"),
                "gpu_mem_total_mb": _avg("gpu_mem_total_mb"),
            },
        }


        results["batches"][f"bs{bs}"] = batch_stats


    results["notes"] = {
        "warmup_batches": warmup_batches,
        "timed_batches": timed_batches,
        "repeats": repeats,
    }


    with open(out_dir / "bench_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return results



def plot_quick_charts(run_dir):
    import matplotlib.pyplot as plt
    import json
    p = Path(run_dir) / "bench" / "bench_summary.json"
    if not p.exists():
        print("[WARN] no bench_summary.json found.")
        return
    with open(p, "r", encoding="utf-8") as f:
        res = json.load(f)


    bs, thr = [], []
    for k, v in res["batches"].items():
        bs.append(int(v["batch_size"]))
        thr.append(v["throughput_samples_per_sec"])
    if bs:
        order = np.argsort(bs)
        bs = np.array(bs)[order]
        thr = np.array(thr)[order]
        plt.figure()
        plt.bar([str(int(x)) for x in bs], thr)
        plt.xlabel("Batch size")
        plt.ylabel("Throughput (samples/sec)")
        plt.title("Throughput vs Batch size")
        plt.tight_layout()
        plt.savefig(Path(run_dir) / "bench" / "throughput.png", dpi=200)


    lat_csv = Path(run_dir) / "bench" / "latency_bs1.csv"
    if lat_csv.exists():
        lat = np.loadtxt(lat_csv, delimiter=",")
        plt.figure()
        plt.hist(lat, bins=20)
        plt.xlabel("Latency per batch (ms), bs=1")
        plt.ylabel("Count")
        plt.title("Latency histogram (bs=1)")
        plt.tight_layout()
        plt.savefig(Path(run_dir) / "bench" / "latency_hist_bs1.png", dpi=200)
