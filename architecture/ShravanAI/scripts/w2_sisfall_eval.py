"""W2: run the trained ConvLSTM pre-impact alarm on harmonized SisFall.

Inference only -- nothing is trained. Uses the repo's own alarm rule
(`prediction.events`), windowing (`prediction.windowing`) and feature
augmentation (`prediction.features.augment_window`), so the numbers are
computed exactly like the KFall ones.

Groups reported, per model:
  elderly_adl  (SE01-SE15, ADL)      <- PRIMARY: false-alarm rate
  young_adl    (SA01-SA23, ADL)      <- control for dataset shift
  elderly_fall (SE06 only)           <- SECONDARY: warning rate (approximate)
  young_fall   (SA01-SA23, falls)    <- control for the SE06 number

SisFall has no onset/impact labels, so for fall trials the impact frame is a
STAND-IN: the argmax of the acceleration magnitude of the harmonized
(band-passed, 0.5-20 Hz) signal. Lead times are therefore approximate.

Run from architecture/ShravanAI (manifest paths are repo-relative):
    python scripts/w2_sisfall_eval.py --limit 5          # smoke test
    python scripts/w2_sisfall_eval.py                    # production model
    python scripts/w2_sisfall_eval.py --folds            # + 5 CV fold models
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prediction.dataset import CHANNELS
from prediction.events import (
    TrialPredictions,
    evaluate_event_level,
    first_fire_frame,
    wilson_interval,
)
from prediction.features import augment_window
from prediction.predict import load_prediction_model, predict_windows_batch
from prediction.windowing import PredictionWindowingConfig, generate_window_specs

RATE_HZ = 100.0
SWEEP = [0.5, 0.6, 0.7, 0.76, 0.8, 0.9]
GROUPS = ["elderly_adl", "young_adl", "elderly_fall", "young_fall"]


def load_signal(path: Path) -> np.ndarray:
    df = pd.read_parquet(path)
    missing = [c for c in CHANNELS if c not in df.columns]
    if missing:
        raise KeyError(f"{path}: missing columns {missing}; has {list(df.columns)}")
    return df[list(CHANNELS)].to_numpy(dtype=np.float32)


def trial_windows(sig: np.ndarray, cfg: PredictionWindowingConfig):
    """Dense 1.0 s / 0.1 s windows -> (start_frames, (n, 100, 9)).
    A short trailing window is edge-padded (assumed to match
    prediction.dataset.load_window; 100 s / 15 s trials need no padding)."""
    specs = generate_window_specs(len(sig), cfg)
    wins = []
    for s in specs:
        w = sig[s.start_frame:s.end_frame]
        if s.n_pad_samples:
            w = np.pad(w, ((0, s.n_pad_samples), (0, 0)), mode="edge")
        wins.append(augment_window(w, sample_rate_hz=RATE_HZ))
    return np.array([s.start_frame for s in specs]), np.stack(wins)


def group_of(subject_id: str, label: str) -> str:
    age = "elderly" if subject_id.startswith("SE") else "young"
    return f"{age}_{'adl' if label == 'adl' else 'fall'}"


def summarize(trials: list[TrialPredictions], thr: float, window_len: int) -> dict:
    r = evaluate_event_level(trials, thr, RATE_HZ)
    out = {"threshold": thr}
    if trials and trials[0].is_fall:
        ci = wilson_interval(r.n_fall_warned, r.n_fall_trials)
        out.update(n=r.n_fall_trials, warned=r.n_fall_warned,
                   warning_rate=r.detection_rate, wilson95=ci,
                   mean_lead_ms=r.mean_lead_time_ms, median_lead_ms=r.median_lead_time_ms)
        # Sensitivity: how many alarms had their whole window end before the impact?
        fired = [(first_fire_frame(t, thr), t.impact_frame) for t in trials]
        fired = [(f, imp) for f, imp in fired if f is not None]
        out["warned_with_window_end_before_impact"] = sum(f + window_len <= imp for f, imp in fired)
    else:
        ci = wilson_interval(r.n_adl_false_alarm, r.n_adl_trials)
        out.update(n=r.n_adl_trials, false_alarms=r.n_adl_false_alarm,
                   false_alarm_rate=r.false_alarm_rate, wilson95=ci)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/harmonized/manifest_sisfall.parquet")
    ap.add_argument("--model", default="results/prediction_model/convlstm_model.pt")
    ap.add_argument("--threshold", type=float, default=0.76)
    ap.add_argument("--folds", action="store_true", help="also run the 5 CV fold models at their own thresholds")
    ap.add_argument("--limit", type=int, default=None, help="max trials per group (smoke test)")
    ap.add_argument("--out", default="results/w2_elderly")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- manifest: drop the duplicated SE15_D17 rows (same harmonized_path listed twice)
    df = pd.read_parquet(args.manifest)
    n_before = len(df)
    df = df.drop_duplicates("harmonized_path").reset_index(drop=True)
    print(f"manifest rows {n_before} -> {len(df)} after de-duplicating harmonized_path")
    df["group"] = [group_of(s, l) for s, l in zip(df.subject_id, df.label)]
    if args.limit:
        df = df.groupby("group", group_keys=False).head(args.limit)
    print(df.group.value_counts().to_string(), "\n")

    # --- models
    models = {"production": (load_prediction_model(Path(args.model)), args.threshold)}
    if args.folds:
        for k in range(5):
            fdir = Path(f"results/cv_prediction/fold_{k}")
            thr = json.loads((fdir / "convlstm_result.json").read_text())["threshold_selection"]["selected_threshold"]
            models[f"fold_{k}"] = (load_prediction_model(fdir / "convlstm_model.pt"), float(thr))
    print({k: v[1] for k, v in models.items()}, "\n")

    cfg = PredictionWindowingConfig()
    window_len = cfg.window_length_samples
    store = {m: {g: [] for g in GROUPS} for m in models}
    rows = []

    for i, row in enumerate(df.itertuples(index=False)):
        sig = load_signal(Path(row.harmonized_path))
        starts, wins = trial_windows(sig, cfg)
        is_fall = row.group.endswith("fall")
        impact = int(np.linalg.norm(sig[:, :3], axis=1).argmax()) if is_fall else None
        key = (row.subject_id, row.activity_code, row.trial_id)
        for name, (model, thr) in models.items():
            p = np.array([d["proba_pre_impact"] for d in predict_windows_batch(model, wins)])
            tp = TrialPredictions(key, row.subject_id, starts, p, impact)
            store[name][row.group].append(tp)
            fired = first_fire_frame(tp, thr)
            rows.append(dict(model=name, group=row.group, subject=row.subject_id,
                             activity=row.activity_code, trial=row.trial_id,
                             impact_standin=impact, fire_frame=fired, max_proba=float(p.max())))
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(df)} trials", flush=True)

    pd.DataFrame(rows).to_csv(out_dir / "w2_per_trial.csv", index=False)

    results = {}
    for name, (_, thr) in models.items():
        results[name] = {g: summarize(store[name][g], thr, window_len)
                         for g in GROUPS if store[name][g]}
    # threshold sweep of the false-alarm rate (production model): is the gap threshold-independent?
    sweep = {g: {str(t): evaluate_event_level(store["production"][g], t, RATE_HZ).false_alarm_rate
                 for t in SWEEP} for g in ("elderly_adl", "young_adl") if store["production"][g]}
    results["production_far_sweep"] = sweep
    (out_dir / "w2_results.json").write_text(json.dumps(results, indent=2, default=float))

    # --- print
    for name in models:
        print(f"\n=== {name} (threshold {models[name][1]}) ===")
        for g, s in results[name].items():
            lo, hi = s["wilson95"] if s["wilson95"] else (float("nan"),) * 2
            if "false_alarm_rate" in s:
                print(f"{g:13s} n={s['n']:5d}  false alarms {s['false_alarms']:4d} = {s['false_alarm_rate']:.1%}  [{lo:.1%}, {hi:.1%}]")
            else:
                print(f"{g:13s} n={s['n']:5d}  warned {s['warned']:4d} = {s['warning_rate']:.1%}  [{lo:.1%}, {hi:.1%}]  "
                      f"mean lead {s['mean_lead_ms']:.0f} ms (window-end-before-impact: {s['warned_with_window_end_before_impact']})")
    print("\nFalse-alarm rate vs threshold (production model):")
    for g, d in sweep.items():
        print(f"  {g:12s}", "  ".join(f"{t}:{v:.1%}" for t, v in d.items()))

    # which ADL activities trigger the alarm most (production model)
    pr = pd.DataFrame(rows)
    pr = pr[(pr.model == "production") & pr.group.str.endswith("adl")]
    if len(pr):
        by = pr.assign(fa=pr.fire_frame.notna()).groupby(["group", "activity"]).fa.agg(["sum", "count", "mean"])
        print("\nTop false-alarm activities (production model):")
        print(by.sort_values("mean", ascending=False).head(10).to_string())
    print(f"\nSaved {out_dir / 'w2_results.json'} and {out_dir / 'w2_per_trial.csv'}")


if __name__ == "__main__":
    main()
