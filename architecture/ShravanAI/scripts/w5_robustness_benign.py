"""W5 (phase A): robustness of the ConvLSTM pre-impact alarm to benign sensor faults.

Inference only. For each corruption and severity the harmonized 6-channel trial
signal is corrupted BEFORE windowing (so the auxiliary channels -- magnitude,
jerk, tilt -- are recomputed from the corrupted signal, exactly as a deployed
system would), then the usual pipeline runs at the locked threshold. Results
are compared with a clean pass over the SAME sampled trials.

Corruptions (units: acc in g, gyro in deg/s, 100 Hz, band-passed 0.5-20 Hz):
  noise           white Gaussian noise, sigma = scale x (0.01 g, 1 deg/s)
  dropout         bursts of 5 lost samples, hold-last-value (BLE packet loss);
                  expected lost fraction 1/5/10/20 %
  clipping        sensor saturation at +-(acc g, gyro dps) = (8,2000) (4,1000) (2,500) (1,250)
  mount_rotation  rigid rotation of acc AND gyro vectors by 5/10/20/30 deg about a
                  random axis per trial (loose / rotated mount after calibration)

NOT covered (on purpose): constant gyro bias or slow drift. The harmonization
band-pass (0.5 Hz high-pass) would remove it from a real stream, so injecting it
after filtering would test something the pipeline never sees.

Impact frames for falls are the stand-in from the CLEAN signal (peak acceleration
magnitude), so corruptions cannot move the reference point.

Run from architecture/ShravanAI (needs scripts/w2_sisfall_eval.py next to it):
    python scripts/w5_robustness_benign.py --max-per-group 20     # smoke test
    python scripts/w5_robustness_benign.py                        # default 150 per group
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2_sisfall_eval import GROUPS, RATE_HZ, group_of, load_signal, summarize, trial_windows  # noqa: E402

from prediction.events import TrialPredictions  # noqa: E402
from prediction.predict import load_prediction_model, predict_windows_batch  # noqa: E402
from prediction.windowing import PredictionWindowingConfig  # noqa: E402

ACC_SIGMA_G = 0.01
GYRO_SIGMA_DPS = 1.0
DROPOUT_BURST = 5


# ---------------------------------------------------------------- corruptions
# sig: (T, 6) float32, columns acc_x acc_y acc_z gyro_x gyro_y gyro_z

def add_noise(sig: np.ndarray, scale: float, rng: np.random.Generator) -> np.ndarray:
    out = sig.copy()
    out[:, :3] += rng.normal(0.0, ACC_SIGMA_G * scale, out[:, :3].shape)
    out[:, 3:] += rng.normal(0.0, GYRO_SIGMA_DPS * scale, out[:, 3:].shape)
    return out.astype(np.float32)


def dropout_hold(sig: np.ndarray, frac: float, rng: np.random.Generator) -> np.ndarray:
    n = len(sig)
    lost = np.zeros(n, dtype=bool)
    for s in np.where(rng.random(n) < frac / DROPOUT_BURST)[0]:
        lost[s:s + DROPOUT_BURST] = True
    idx = np.maximum.accumulate(np.where(~lost, np.arange(n), 0))  # hold last good sample
    return sig[idx].copy()


def clip_range(sig: np.ndarray, level: tuple, rng: np.random.Generator) -> np.ndarray:
    acc_g, gyro_dps = level
    out = sig.copy()
    out[:, :3] = np.clip(out[:, :3], -acc_g, acc_g)
    out[:, 3:] = np.clip(out[:, 3:], -gyro_dps, gyro_dps)
    return out


def rotate_mount(sig: np.ndarray, deg: float, rng: np.random.Generator) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    th = np.deg2rad(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)  # Rodrigues
    out = sig.copy()
    out[:, :3] = sig[:, :3] @ R.T
    out[:, 3:] = sig[:, 3:] @ R.T
    return out.astype(np.float32)


CORRUPTIONS = {
    "noise": (add_noise, [0.5, 1, 2, 5, 10], lambda s: f"x{s}"),
    "dropout": (dropout_hold, [0.01, 0.05, 0.10, 0.20], lambda f: f"{f:.0%}"),
    "clipping": (clip_range, [(8, 2000), (4, 1000), (2, 500), (1, 250)], lambda l: f"+-{l[0]}g/+-{l[1]}dps"),
    "mount_rotation": (rotate_mount, [5, 10, 20, 30], lambda d: f"{d}deg"),
}


# ------------------------------------------------------------------- pipeline
def run_pass(trials, model, thr, cfg, fn=None, level=None, seed=0, pass_id=0):
    """One full pass: corrupt (optional) -> window -> predict -> per-group event metrics."""
    store = {g: [] for g in GROUPS}
    for i, (row, sig, impact) in enumerate(trials):
        s = sig if fn is None else fn(sig, level, np.random.default_rng([seed, pass_id, i]))
        starts, wins = trial_windows(s, cfg)
        p = np.array([d["proba_pre_impact"] for d in predict_windows_batch(model, wins)])
        store[row.group].append(TrialPredictions((row.subject_id, row.activity_code, row.trial_id),
                                                 row.subject_id, starts, p, impact))
    return {g: summarize(t, thr, cfg.window_length_samples) for g, t in store.items() if t}


def metric(s: dict) -> tuple[float, int, int]:
    """(rate, k, n): false-alarm rate for ADL groups, warning rate for fall groups."""
    if "false_alarm_rate" in s:
        return s["false_alarm_rate"], s["false_alarms"], s["n"]
    return s["warning_rate"], s["warned"], s["n"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/harmonized/manifest_sisfall.parquet")
    ap.add_argument("--model", default="results/prediction_model/convlstm_model.pt")
    ap.add_argument("--threshold", type=float, default=0.76)
    ap.add_argument("--max-per-group", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/w5_robustness")
    args = ap.parse_args()

    df = pd.read_parquet(args.manifest).drop_duplicates("harmonized_path").reset_index(drop=True)
    df["group"] = [group_of(s, l) for s, l in zip(df.subject_id, df.label)]
    df = pd.concat([g.sample(min(len(g), args.max_per_group), random_state=args.seed)
                    for _, g in df.groupby("group")]).reset_index(drop=True)
    print(df.group.value_counts().to_string(), "\n")

    # preload signals; impact stand-in from the CLEAN signal
    trials = []
    for row in df.itertuples(index=False):
        sig = load_signal(Path(row.harmonized_path))
        impact = int(np.linalg.norm(sig[:, :3], axis=1).argmax()) if row.group.endswith("fall") else None
        trials.append((row, sig, impact))

    model = load_prediction_model(Path(args.model))
    cfg = PredictionWindowingConfig()

    rows = []

    def record(corruption, level_label, res):
        for g, s in res.items():
            rate, k, n = metric(s)
            rows.append(dict(corruption=corruption, level=level_label, group=g, rate=rate, k=k, n=n))

    print("clean pass ...", flush=True)
    record("clean", "-", run_pass(trials, model, args.threshold, cfg, seed=args.seed, pass_id=0))

    pass_id = 1
    for name, (fn, levels, label) in CORRUPTIONS.items():
        for level in levels:
            print(f"{name} {label(level)} ...", flush=True)
            record(name, label(level), run_pass(trials, model, args.threshold, cfg, fn, level, args.seed, pass_id))
            pass_id += 1

    res = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "w5_benign.csv", index=False)

    # ---- report: rate per group, and change vs clean in percentage points
    clean = res[res.corruption == "clean"].set_index("group").rate
    cols = {"elderly_adl": "FA elderly", "young_adl": "FA young",
            "elderly_fall": "warn SE06", "young_fall": "warn young"}
    print(f"\nthreshold {args.threshold}; FA = false-alarm rate on ADL, warn = warning rate on falls. "
          f"(change vs clean in pts)\n")
    print(f"{'corruption':15s}{'level':16s}" + "".join(f"{c:>20s}" for c in cols.values()))
    for (cor, lev), g in res.groupby(["corruption", "level"], sort=False):
        r = g.set_index("group").rate
        cells = []
        for k in cols:
            if k in r:
                d = 100 * (r[k] - clean[k])
                cells.append(f"{100 * r[k]:5.1f}% ({d:+5.1f})" if cor != "clean" else f"{100 * r[k]:5.1f}%")
            else:
                cells.append("-")
        print(f"{cor:15s}{lev:16s}" + "".join(f"{c:>20s}" for c in cells))
    ns = res[res.corruption == "clean"].set_index("group").n.to_dict()
    print(f"\ntrials per group: {ns}. Differences of a few points are within sampling noise at these sizes.")
    (out / "w5_benign.json").write_text(json.dumps(res.to_dict("records"), indent=2, default=float))
    print(f"Saved {out / 'w5_benign.csv'} and {out / 'w5_benign.json'}")


if __name__ == "__main__":
    main()
