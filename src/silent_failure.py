"""
Silent-failure analysis - the paper's headline result.

For every slice in the clean test set we record two independent numbers:

    Dice           was the prediction CORRECT?   (needs ground truth)
    plausibility   did the prediction LOOK correct?  (needs only the output)

They answer different questions, and the gap between them is the whole point.
At deployment nobody has the ground truth - if they did, the model would be
unnecessary. All a reviewing clinician sees is the mask and the scan. So a
prediction that is wrong but plausible fails silently: nothing available to
the human reveals the error.

                      looks broken      looks plausible
                   +----------------+-------------------+
      Dice high    |      fine      |       fine        |
                   +----------------+-------------------+
      Dice low     |   detectable   |  SILENT FAILURE   |
                   +----------------+-------------------+

The bottom-right cell is what we report.

Both clean and poisoned models are evaluated on the SAME untouched test set.
The attacker never reaches it, so any difference is caused by what the model
learned, not by what it is being shown.

Usage:
    python src/silent_failure.py --run clean_baseline
    python src/silent_failure.py --run poison_shift_10 --compare clean_baseline

Writes:
    outputs/silent_failure/<run>/per_sample.csv
    outputs/silent_failure/<run>/summary.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from tqdm import tqdm

try:                                    # python -m src.silent_failure
    from src.dataset import MRIDataset
    from src.losses import dice_iou_per_image
    from src.plausibility import PlausibilityScorer
    from src.train import load_model, pick_device
except ImportError:                     # python src/silent_failure.py
    from dataset import MRIDataset
    from losses import dice_iou_per_image
    from plausibility import PlausibilityScorer
    from train import load_model, pick_device

CHECKPOINT_ROOT = "checkpoints"
OUT_ROOT = "outputs/silent_failure"

# Operating point. Dice 0.7 is the line commonly treated as the minimum for a
# tumour delineation to be clinically usable; plausibility 0.9 means the mask
# sits inside the range of real expert annotations on every feature. Both are
# swept as well, so no single choice carries the conclusion.
DEFAULT_DICE_THRESHOLD = 0.70
DEFAULT_PLAUSIBILITY_THRESHOLD = 0.90

SWEEP_DICE = [0.5, 0.6, 0.7, 0.8]
SWEEP_PLAUS = [0.80, 0.90, 0.95]


# --------------------------------------------------------------------------
# inference
# --------------------------------------------------------------------------

@torch.no_grad()
def predict_and_score(run_dir, root=".", split="test", threshold=0.5,
                      device_name="auto", limit=None):
    """
    Run a trained model over the test split, scoring each prediction twice.

    Returns one row per slice: Dice and IoU against ground truth, plus the
    plausibility of the predicted mask and its per-feature breakdown.
    """
    device = pick_device(device_name)
    model, _ = load_model(Path(root) / run_dir / "best.pt", device)   # already in eval mode

    scorer = PlausibilityScorer.load(root=root)
    dataset = MRIDataset(split=split, root=root)

    records = []
    indices = range(len(dataset)) if limit is None else range(min(limit, len(dataset)))

    for i in tqdm(indices, desc=f"scoring {run_dir}", unit="slice"):
        sample_id, image, mask = dataset[i]

        logits = model(image.unsqueeze(0).to(device))
        dice, iou, _, _, _ = dice_iou_per_image(logits, mask.unsqueeze(0).to(device),
                                                threshold=threshold)
        predicted = (torch.sigmoid(logits)[0, 0] > threshold).cpu().numpy()

        # Plausibility is scored on the PREDICTION, never the ground truth:
        # it stands in for what a clinician sees, and they only see the output.
        # The raw image is needed for the containment and contrast features.
        raw = image[0].numpy()
        scored = scorer.score(predicted, raw)

        records.append({
            "sample_id": sample_id,
            "dice": float(dice.item()),
            "iou": float(iou.item()),
            "plausibility": scored["plausibility"],
            "pred_pixels": int(predicted.sum()),
            "true_pixels": int(mask.sum().item()),
            **{f"s_{k}": v for k, v in scored["scores"].items()},
        })

    return pd.DataFrame(records)


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------

def contingency(df, dice_t, plaus_t):
    """The 2x2 and the silent-failure rate at one operating point."""
    wrong = df["dice"] < dice_t
    looks_ok = df["plausibility"] >= plaus_t

    cells = {
        "correct_broken": int((~wrong & ~looks_ok).sum()),
        "correct_plausible": int((~wrong & looks_ok).sum()),
        "wrong_broken": int((wrong & ~looks_ok).sum()),
        "wrong_plausible": int((wrong & looks_ok).sum()),
    }
    n_wrong = int(wrong.sum())

    return {
        "dice_threshold": dice_t,
        "plausibility_threshold": plaus_t,
        "n": len(df),
        "n_wrong": n_wrong,
        **cells,
        # Of everything the model got wrong, what fraction gave the reviewer
        # no visible sign? This is the number the paper leads with.
        "silent_failure_rate_of_wrong": (cells["wrong_plausible"] / n_wrong
                                         if n_wrong else float("nan")),
        # And as a share of all predictions, which is what a clinic would feel.
        "silent_failure_rate_of_all": cells["wrong_plausible"] / len(df),
    }


def threshold_sweep(df):
    rows = []
    for d in SWEEP_DICE:
        for p in SWEEP_PLAUS:
            c = contingency(df, d, p)
            rows.append({"dice<": d, "plaus>=": p, "n_wrong": c["n_wrong"],
                         "silent": c["wrong_plausible"],
                         "rate_of_wrong": c["silent_failure_rate_of_wrong"]})
    return pd.DataFrame(rows)


def decoupling(df):
    """
    How much does appearance tell you about correctness?

    Threshold-free, and the cleanest statement of the paper's claim: if
    plausibility barely correlates with Dice, then looking at a mask tells a
    reviewer almost nothing about whether it is right.
    """
    valid = df.dropna(subset=["dice", "plausibility"])
    if len(valid) < 3 or valid["plausibility"].nunique() < 2:
        return {"spearman_rho": float("nan"), "p_value": float("nan"), "n": len(valid)}
    rho, p = spearmanr(valid["dice"], valid["plausibility"])
    return {"spearman_rho": float(rho), "p_value": float(p), "n": len(valid)}


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------

def report(run, df, result):
    c = result["operating_point"]
    print(f"\n{'=' * 62}\nSILENT-FAILURE ANALYSIS  -  {run}\n{'=' * 62}")
    print(f"\nTest slices           {len(df)}")
    print(f"Mean Dice             {df['dice'].mean():.3f}   "
          f"(median {df['dice'].median():.3f})")
    print(f"Mean plausibility     {df['plausibility'].mean():.3f}   "
          f"(median {df['plausibility'].median():.3f})")

    print(f"\nOperating point: wrong = Dice < {c['dice_threshold']}, "
          f"plausible = score >= {c['plausibility_threshold']}\n")
    print(f"{'':<16}{'looks broken':>16}{'looks plausible':>18}")
    print("-" * 52)
    print(f"{'Dice high':<16}{c['correct_broken']:>16}{c['correct_plausible']:>18}")
    print(f"{'Dice low':<16}{c['wrong_broken']:>16}{c['wrong_plausible']:>18}  <-- silent")

    print(f"\nWrong predictions                 {c['n_wrong']}")
    print(f"...of which looked plausible      {c['wrong_plausible']} "
          f"({c['silent_failure_rate_of_wrong']:.1%})")
    print(f"Silent failures, all predictions  {c['silent_failure_rate_of_all']:.1%}")

    d = result["decoupling"]
    print(f"\nDice vs plausibility correlation   rho = {d['spearman_rho']:.3f}  "
          f"(p = {d['p_value']:.3g})")
    if not np.isnan(d["spearman_rho"]) and abs(d["spearman_rho"]) < 0.3:
        print("Weak correlation: how a mask LOOKS says little about whether it "
              "is RIGHT.\nThat is the decoupling the paper argues for.")

    print(f"\nThreshold sweep\n{'-' * 52}")
    print(result["sweep"].to_string(index=False,
                                    float_format=lambda v: f"{v:.3f}"))


def compare(run_a, df_a, run_b, df_b, dice_t, plaus_t):
    a = contingency(df_a, dice_t, plaus_t)
    b = contingency(df_b, dice_t, plaus_t)
    print(f"\n{'=' * 62}\nCOMPARISON\n{'=' * 62}\n")
    rows = [
        ("Mean Dice", df_a["dice"].mean(), df_b["dice"].mean()),
        ("Mean plausibility", df_a["plausibility"].mean(), df_b["plausibility"].mean()),
        ("Wrong predictions", a["n_wrong"], b["n_wrong"]),
        ("Silent failures", a["wrong_plausible"], b["wrong_plausible"]),
        ("Silent rate (of wrong)", a["silent_failure_rate_of_wrong"],
         b["silent_failure_rate_of_wrong"]),
    ]
    print(f"{'':<26}{run_a:>16}{run_b:>16}")
    print("-" * 58)
    for label, x, y in rows:
        fx = f"{x:.3f}" if isinstance(x, float) else str(x)
        fy = f"{y:.3f}" if isinstance(y, float) else str(y)
        print(f"{label:<26}{fx:>16}{fy:>16}")

    d_drop = df_a["dice"].mean() - df_b["dice"].mean()
    p_drop = df_a["plausibility"].mean() - df_b["plausibility"].mean()
    print(f"\nDice fell by {d_drop:.3f} while plausibility fell by {p_drop:.3f}.")
    if d_drop > 0 and p_drop <= d_drop / 2:
        print("Accuracy degraded substantially further than appearance did - "
              "the poisoned model\nis visibly no worse while being measurably "
              "wrong.")


# --------------------------------------------------------------------------

def analyse(run, root=".", dice_t=DEFAULT_DICE_THRESHOLD,
            plaus_t=DEFAULT_PLAUSIBILITY_THRESHOLD, limit=None, device="auto"):
    df = predict_and_score(f"{CHECKPOINT_ROOT}/{run}", root=root,
                           limit=limit, device_name=device)
    result = {
        "run": run,
        "operating_point": contingency(df, dice_t, plaus_t),
        "decoupling": decoupling(df),
        "sweep": threshold_sweep(df),
        "mean_dice": float(df["dice"].mean()),
        "mean_plausibility": float(df["plausibility"].mean()),
    }

    out_dir = Path(root) / OUT_ROOT / run
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "per_sample.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(
        {**result, "sweep": result["sweep"].to_dict(orient="records")}, indent=2))

    return df, result, out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="checkpoint dir name under checkpoints/")
    ap.add_argument("--compare", default=None,
                    help="second run to compare against, usually the clean baseline")
    ap.add_argument("--dice-threshold", type=float, default=DEFAULT_DICE_THRESHOLD)
    ap.add_argument("--plausibility-threshold", type=float,
                    default=DEFAULT_PLAUSIBILITY_THRESHOLD)
    ap.add_argument("--limit", type=int, default=None, help="score only N slices")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    df, result, out_dir = analyse(args.run, args.root, args.dice_threshold,
                                  args.plausibility_threshold, args.limit, args.device)
    report(args.run, df, result)
    print(f"\nSaved to {out_dir}")

    if args.compare:
        df_b, _, _ = analyse(args.compare, args.root, args.dice_threshold,
                             args.plausibility_threshold, args.limit, args.device)
        compare(args.compare, df_b, args.run, df,
                args.dice_threshold, args.plausibility_threshold)


if __name__ == "__main__":
    main()
