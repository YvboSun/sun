from pathlib import Path
import numpy as np
import tensorflow as tf
from tools import save_json


def make_callbacks(run_dir: Path, cfg: dict):
    ckpt_dir = Path(run_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_tpl = str(ckpt_dir / "PPG.epoch_{epoch:02d}.TL_{loss:.4f}.VL_{val_loss:.4f}.TA_{accuracy:.2f}.VA_{val_accuracy:.2f}.keras")


    cbs = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=cfg["train"]["callbacks"]["reduce_lr"]["monitor"],
            factor=cfg["train"]["callbacks"]["reduce_lr"]["factor"],
            patience=cfg["train"]["callbacks"]["reduce_lr"]["patience"],
            mode=cfg["train"]["callbacks"]["reduce_lr"]["mode"],
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=ckpt_tpl, monitor="val_accuracy", save_best_only=True, mode="max"
        ),
    ]
    es_cfg = cfg["train"]["callbacks"].get("early_stopping", {"use": True})
    if es_cfg.get("use", True):
        cbs.append(tf.keras.callbacks.EarlyStopping(
            monitor=es_cfg.get("monitor", "val_loss"),
            patience=es_cfg.get("patience", 50),
            mode=es_cfg.get("mode", "min"),
            restore_best_weights=True,
        ))
    return cbs




def train(model, datasets, cfg: dict, run_dir: Path):
    (Xtr_t, Xtr_f, ytr), (Xva_t, Xva_f, yva) = datasets
    opt = tf.keras.optimizers.Adam(learning_rate=cfg["train"]["optimizer"]["lr"])
    model.compile(optimizer=opt, loss=tf.keras.losses.KLDivergence(), metrics=['accuracy'])


    history = model.fit(
        [Xtr_t, Xtr_f], ytr,
        validation_data=([Xva_t, Xva_f], yva),
        epochs=cfg["train"]["epochs"],
        batch_size=cfg["train"]["batch_size"],
        class_weight=cfg.get("_class_weights"),
        callbacks=make_callbacks(run_dir, cfg),
        verbose=1,
    )


    final_model_path = Path(run_dir) / "PPG.final_run.keras"
    model.save(final_model_path)


    # 简要保存训练曲线
    hist = {k: [float(x) for x in v] for k, v in history.history.items()}
    save_json(hist, Path(run_dir) / "history.json")
    return history