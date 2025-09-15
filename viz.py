from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, average_precision_score, roc_curve, auc
from eval import CLASS_LABELS




def plot_training_curves(history, run_dir: Path):
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend(); plt.title('Accuracy')
    plt.subplot(1,2,2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.title('Loss')
    plt.tight_layout()
    out = Path(run_dir) / 'figs' / 'acc_loss_plot.png'
    plt.savefig(out, dpi=300, bbox_inches='tight'); plt.close()




def plot_confusion_matrix(cm, run_dir: Path):
    fig, ax = plt.subplots(figsize=(6,6))
    disp = ConfusionMatrixDisplay(cm, display_labels=CLASS_LABELS)
    disp.plot(ax=ax, values_format='d')
    ax.set_title('Confusion Matrix (Test)')
    out = Path(run_dir) / 'figs' / 'confusion_matrix.png'
    fig.savefig(out, dpi=300, bbox_inches='tight'); plt.close(fig)




def plot_roc_pr(y_true_cls, y_pred, yte, run_dir: Path):
    # ROC
    plt.figure(figsize=(10,8))
    for i, lbl in enumerate(CLASS_LABELS):
        fpr, tpr, _ = roc_curve(y_true_cls, y_pred[:, i], pos_label=i)
        auc_i = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{lbl} (AUC={auc_i:.2f})')
    plt.plot([0,1],[0,1],'--', color='gray')
    plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title('ROC Curves'); plt.legend(loc='lower right')
    out = Path(run_dir) / 'figs' / 'roc_curves.png'
    plt.savefig(out, dpi=300, bbox_inches='tight'); plt.close()


    # PR
    y_true_r = yte.ravel(); y_pred_r = y_pred.ravel()
    prec_micro, rec_micro, _ = precision_recall_curve(y_true_r, y_pred_r)
    ap_micro = average_precision_score(yte, y_pred, average='micro')
    plt.figure(figsize=(8,6))
    plt.plot(rec_micro, prec_micro, linestyle='--', linewidth=2, label=f'micro (AP={ap_micro:.2f})')
    for i, lbl in enumerate(CLASS_LABELS):
        p_i, r_i, _ = precision_recall_curve(yte[:, i], y_pred[:, i])
        ap_i = average_precision_score(yte[:, i], y_pred[:, i])
        plt.plot(r_i, p_i, label=f'{lbl} (AP={ap_i:.2f})')
    plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title('PR Curves'); plt.legend(); plt.grid(True)
    out = Path(run_dir) / 'figs' / 'pr_curves.png'
    plt.savefig(out, dpi=300, bbox_inches='tight'); plt.close()