from pathlib import Path
import numpy as np
from tools import save_json
from sklearn.metrics import (
accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
roc_auc_score, average_precision_score, precision_recall_curve, roc_curve, auc
)
import tensorflow as tf


CLASS_LABELS = ['Bradycardia', 'Ventricular_Flutter_Fib', 'Tachycardia', 'Ventricular_Tachycardia']


def evaluate_and_dump(model: tf.keras.Model, Xte_t, Xte_f, yte, run_dir: Path):
    test_loss, test_acc = model.evaluate([Xte_t, Xte_f], yte, verbose=0)
    y_pred = model.predict([Xte_t, Xte_f], verbose=0)
    y_pred_cls = np.argmax(y_pred, axis=1)
    y_true_cls = np.argmax(yte, axis=1)


    cm = confusion_matrix(y_true_cls, y_pred_cls)


    acc = accuracy_score(y_true_cls, y_pred_cls)
    prec = precision_score(y_true_cls, y_pred_cls, average='weighted')
    rec = recall_score(y_true_cls, y_pred_cls, average='weighted')
    f1 = f1_score(y_true_cls, y_pred_cls, average='weighted')


    def calc_sens_spec(y_true, y_pred, ncls):
        cm = confusion_matrix(y_true, y_pred)
        sens, spec = [], []
        for i in range(ncls):
            tp = cm[i,i]; fn = cm[i,:].sum() - tp; fp = cm[:,i].sum() - tp
            tn = cm.sum() - (tp+fn+fp)
            sens.append(tp/(tp+fn) if (tp+fn)>0 else 0.0)
            spec.append(tn/(tn+fp) if (tn+fp)>0 else 0.0)
        return sens, spec
    sens, spec = calc_sens_spec(y_true_cls, y_pred_cls, len(CLASS_LABELS))
    spec_macro = float(np.mean(spec))


    roc_auc = roc_auc_score(yte, y_pred, average='weighted', multi_class='ovr')
    ap_scores = [average_precision_score(yte[:, i], y_pred[:, i]) for i in range(len(CLASS_LABELS))]
    mean_ap = float(np.mean(ap_scores))


    metrics = {
        "test_acc": float(acc), "test_loss": float(test_loss),
        "precision_weighted": float(prec), "recall_weighted": float(rec), "f1_weighted": float(f1),
        "sensitivity_per_class": list(map(float, sens)),
        "specificity_per_class": list(map(float, spec)),
        "specificity_macro": spec_macro,
        "roc_auc_weighted_ovr": float(roc_auc),
        "ap_per_class": list(map(float, ap_scores)),
        "map": mean_ap
    }
    save_json(metrics, Path(run_dir) / "metrics.json")

    return cm, y_pred, y_true_cls