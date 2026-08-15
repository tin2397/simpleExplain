"""
explain_shap.py
===============
Run SHAP over the 1024 BirdNET embedding dimensions for the trained
logistic-regression probe.

Because the probe is a linear model, shap.LinearExplainer gives EXACT SHAP
values with no sampling and essentially no cost.
SHAP is computed on the scaled features the model actually sees, so dimension i
of the SHAP output corresponds to embedding dimension i.

SHAP explains the log-odds of the positive class (classes_[1] = Dark-eyed Junco):
a positive SHAP value pushes a window toward Junco, negative toward Chipping Sparrow.

Modes
-----
Pick exactly one (they are mutually exclusive). `--top` only controls how many
dimensions the plots display; it does NOT decide the mode.

  --global        GLOBAL mode: SHAP over ALL test windows. Outputs:
                      shap_importance.csv, shap_bar.png, shap_beeswarm.png
                  (this is also the default if no mode flag is given)

  --window N      LOCAL mode: SHAP for a single test window (a waterfall). Outputs:
                      shap_window_N.png
                  N is the test-window index; find it in test_windows.csv or with
                  np.where(groups == "<recording>"). Only this one window is
                  explained; the global plots are not produced.

Usage
-----
    python src/explain_shap.py --global                # global (bar + beeswarm)
    python src/explain_shap.py --global --top 30       # global, show 30 dims
    python src/explain_shap.py --window 425            # local: waterfall for window 425
    python src/explain_shap.py --window 425 --top 30   # local, show 30 dims
    python src/explain_shap.py                         # no flag -> defaults to global
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")                 # write files, no interactive display
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser(description="SHAP over BirdNET embedding dims.")
    ap.add_argument("--data", default="datasets/window_dataset")
    ap.add_argument("--model", default="results/probe/model.joblib")
    ap.add_argument("--out-dir", default="results/probe")
    ap.add_argument("--top", type=int, default=20,
                    help="how many dimensions the plots show (both modes).")
    # --- mode: exactly one of these (default is global) ---
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--global", dest="run_global", action="store_true",
                      help="GLOBAL mode: SHAP over ALL test windows "
                           "(shap_importance.csv, shap_bar.png, shap_beeswarm.png).")
    mode.add_argument("--window", type=int, default=None,
                      help="LOCAL mode: a single test-window index -> a waterfall "
                           "(shap_window_N.png). Nothing global is produced.")
    args = ap.parse_args()

    data = Path(args.data)
    X_tr = np.load(data / "train" / "X.npy")
    X_te = np.load(data / "test" / "X.npy")
    g_te = np.load(data / "test" / "groups.npy")   # recording id per test window
    clf = joblib.load(args.model)

    # pull the two pipeline steps apart
    scaler = clf.named_steps["standardscaler"]
    lr = clf.named_steps["logisticregression"]
    pos_class = clf.classes_[1].split("_(")[0]   # positive-SHAP direction
    cols = [f"dim{i}" for i in range(X_te.shape[1])]

    # exact SHAP for a linear model; background = training distribution
    explainer = shap.LinearExplainer(lr, scaler.transform(X_tr))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- decide the mode: --window -> LOCAL, otherwise GLOBAL (the default) ----
    if args.window is not None:
        # ===================== LOCAL: one window (waterfall only) =====================
        w = args.window
        if not (0 <= w < len(X_te)):
            raise SystemExit(f"--window must be in 0..{len(X_te) - 1} (got {w})")
        one = pd.DataFrame(scaler.transform(X_te[w:w + 1]), columns=cols)
        sv = explainer(one)                       # SHAP for this ONE window
        rec = str(g_te[w])

        # decision score f(x) -> probability of the predicted class
        neg_class = clf.classes_[0].split("_(")[0]
        fx = float(clf.decision_function(X_te[w:w + 1])[0])   # log-odds
        p_pos = 1.0 / (1.0 + np.exp(-fx))                     # P(positive class)
        pred, conf = (pos_class, p_pos) if fx >= 0 else (neg_class, 1.0 - p_pos)
        print(f"LOCAL SHAP: window {w} from {rec}")
        print(f"  f(x)={fx:+.2f}  ->  {pred} ({conf * 100:.2f}%)")

        shap.plots.waterfall(sv[0], max_display=args.top, show=False)
        plt.title(f"LOCAL (window {w})  |  {rec}\n"
                  f"prediction: {pred} ({conf * 100:.2f}%)   f(x)={fx:+.2f}",
                  loc="left", fontsize=10)
        plt.figtext(0.5, -0.03,
                    "f(x): this window's score (log-odds).   E[f(X)]: average score "
                    "(baseline).   probability = 1/(1+e^-f(x)).\n"
                    f"positive f(x) -> {pos_class},   negative f(x) -> {neg_class}.",
                    ha="center", va="top", fontsize=8)
        fname = f"shap_window_{w}.png"
        plt.savefig(out / fname, dpi=150, bbox_inches="tight")
        plt.close("all")
        print(f"\nsaved LOCAL -> {out}\\{fname}")
    else:
        # ===================== GLOBAL: all test windows (bar + beeswarm) ==============
        X_te_df = pd.DataFrame(scaler.transform(X_te), columns=cols)
        sv = explainer(X_te_df)
        n_test = sv.values.shape[0]
        print(f"GLOBAL SHAP: {sv.values.shape}  (positive -> {pos_class})")

        # importance table
        mean_abs = np.abs(sv.values).mean(axis=0)
        mean_signed = sv.values.mean(axis=0)
        order = np.argsort(mean_abs)[::-1]
        with open(out / "shap_importance.csv", "w", encoding="utf-8", newline="") as f:
            f.write("dim,mean_abs_shap,mean_shap\n")
            for d in order:
                f.write(f"{int(d)},{mean_abs[d]:.6f},{mean_signed[d]:+.6f}\n")
        print("\ntop dims by mean |SHAP|:")
        for d in order[:args.top]:
            lean = pos_class if mean_signed[d] > 0 else clf.classes_[0].split("_(")[0]
            print(f"  dim {int(d):4d}: mean|SHAP|={mean_abs[d]:.4f}  leans {lean}")

        shap.plots.bar(sv, max_display=args.top, show=False)
        plt.title(f"GLOBAL  |  mean |SHAP| over all {n_test} test windows  "
                  f"(positive -> {pos_class})")
        plt.savefig(out / "shap_bar.png", dpi=150, bbox_inches="tight")
        plt.close("all")

        shap.plots.beeswarm(sv, max_display=args.top, show=False)
        plt.title(f"GLOBAL  |  SHAP over all {n_test} test windows  "
                  f"(positive -> {pos_class})")
        plt.savefig(out / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
        plt.close("all")

        print(f"\nsaved GLOBAL -> {out}\\  "
              f"(shap_importance.csv, shap_bar.png, shap_beeswarm.png)")


if __name__ == "__main__":
    main()
