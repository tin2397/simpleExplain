"""
Train an interpretable logistic-regression probe on the single-window BirdNET
embeddings from build_window_dataset.py, and report how well it separates the
two species plus which embedding dimensions carry the signal.

Usage
-----
    python src/train_probe.py                                  # datasets/window_dataset
    python src/train_probe.py --data datasets/window_dataset_unfiltered
    python src/train_probe.py --penalty l1 --top 30            # sparse probe
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def load_split(data_dir: Path, split: str):
    d = data_dir / split
    return (np.load(d / "X.npy"),
            np.load(d / "y.npy"),
            np.load(d / "groups.npy"))


def main():
    ap = argparse.ArgumentParser(description="Train a logistic-regression probe.")
    ap.add_argument("--data", default="datasets/window_dataset",
                    help="folder with train/ and test/ (from build_window_dataset.py).")
    ap.add_argument("--penalty", choices=["l2", "l1"], default="l2",
                    help="l2 (default), or l1 for a sparse few-dimension probe.")
    ap.add_argument("--C", type=float, default=1.0,
                    help="inverse regularisation strength.")
    ap.add_argument("--top", type=int, default=20,
                    help="how many dimensions to list by |weight|.")
    ap.add_argument("--out-dir", default="results/probe",
                    help="folder for metrics.json, coefficients.csv, model.joblib.")
    args = ap.parse_args()

    data = Path(args.data)
    X_tr, y_tr, g_tr = load_split(data, "train")
    X_te, y_te, g_te = load_split(data, "test")
    classes = sorted(np.unique(y_tr).tolist())
    short = {c: c.split("_(")[0] for c in classes}
    print(f"train {X_tr.shape} | test {X_te.shape} | "
          f"classes: {[short[c] for c in classes]}")

    # Standardise (fit on train only, via the pipeline) then logistic regression.
    solver = "liblinear" if args.penalty == "l1" else "lbfgs"
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(penalty=args.penalty, C=args.C, solver=solver,
                           max_iter=2000, class_weight="balanced"),
    )
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    names = [short[c] for c in classes]

    # ---------- window-level ----------
    win_acc = accuracy_score(y_te, pred)
    cm_win = confusion_matrix(y_te, pred, labels=classes)
    report = classification_report(y_te, pred, labels=classes,
                                   target_names=names, digits=3, output_dict=True)
    print("\n=== window-level ===")
    print(f"accuracy: {win_acc:.3f}   (chance = 0.500)")
    print("labels:", {n: i for i, n in enumerate(names)})
    print("confusion (rows=true, cols=pred):")
    print(cm_win)
    print(classification_report(y_te, pred, labels=classes,
                                target_names=names, digits=3))

    # ---------- recording-level (majority vote over a recording's windows) ----------
    rec_true, rec_pred = [], []
    for rec in np.unique(g_te):
        m = g_te == rec
        rec_true.append(y_te[m][0])
        vals, counts = np.unique(pred[m], return_counts=True)
        rec_pred.append(vals[counts.argmax()])
    rec_true, rec_pred = np.array(rec_true), np.array(rec_pred)
    rec_acc = accuracy_score(rec_true, rec_pred)
    cm_rec = confusion_matrix(rec_true, rec_pred, labels=classes)
    print("=== recording-level (majority vote) ===")
    print(f"accuracy: {rec_acc:.3f}   over {len(rec_true)} recordings")
    print(cm_rec)

    # ---------- interpretation: top dimensions by weight ----------
    lr = clf.named_steps["logisticregression"]
    coefs = lr.coef_[0]                       # (1024,)
    # Positive weight -> pushes toward the positive class (classes_[1])
    # Class 1 is Dark-eyed Junco, class 0 is Chipping Sparrow, so positive weight
    # pushes a window toward Junco, negative weight toward Sparrow.
    pos_class = short[clf.classes_[1]]
    nz = int(np.count_nonzero(coefs))
    order = np.argsort(np.abs(coefs))[::-1]   # all dims, most important first
    print(f"\n=== top {args.top} dimensions of {len(coefs)} ({nz} non-zero) ===")
    print(f"positive weight -> pushes toward '{pos_class}'")
    for d in order[:args.top]:
        print(f"  dim {int(d):4d}: {coefs[d]:+.3f}")

    # ---------- save results ----------
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_src = data / "meta.json"
    dataset_meta = json.loads(meta_src.read_text()) if meta_src.exists() else None

    metrics = {
        "data": str(data),
        "dataset_meta": dataset_meta,
        "penalty": args.penalty, "C": args.C,
        "classes": names, "positive_class": pos_class,
        "window_accuracy": float(win_acc),
        "recording_accuracy": float(rec_acc),
        "confusion_window": cm_win.tolist(),
        "confusion_recording": cm_rec.tolist(),
        "n_nonzero_dims": nz,
        "per_class": report,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # all weights, ranked by |weight| (dim index preserved) -> for Phase 2 lookup
    with open(out / "coefficients.csv", "w", encoding="utf-8", newline="") as f:
        f.write("dim,weight,abs_weight\n")
        for d in order:
            f.write(f"{int(d)},{coefs[d]:.6f},{abs(coefs[d]):.6f}\n")

    # fitted pipeline (scaler + LR) for SHAP / reuse
    joblib.dump(clf, out / "model.joblib")
    print(f"\nsaved results -> {out}\\  (metrics.json, coefficients.csv, model.joblib)")


if __name__ == "__main__":
    main()
