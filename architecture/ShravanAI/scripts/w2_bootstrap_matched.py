"""W2 follow-up analysis on results/w2_elderly/w2_per_trial.csv (no model needed).

1. Subject-level (cluster) bootstrap. The Wilson intervals in the first run
   treat every trial as independent, but trials from one person are correlated
   (893 elderly trials = 15 people). Here whole SUBJECTS are resampled, which
   gives honest intervals for the false-alarm rates and for the
   elderly-minus-young difference.

2. Activity-matched comparison. The two groups do not perform the same mix of
   activities (e.g. D17 is 64% of elderly trials but ~39% of young ones), so
   part of the false-alarm gap could be activity mix, not age. The difference
   is recomputed (a) on activities both groups did, with each activity weighted
   equally, and (b) with every activity weighted by the ELDERLY activity mix,
   so both groups are compared on the same mix. Subjects are bootstrapped here
   too.

3. Falls. Only one elderly subject (SE06) fell, so a bootstrap over elderly
   subjects is meaningless. Instead SE06's warning rate is placed within the
   distribution of the 23 young subjects' own warning rates.

Run from architecture/ShravanAI:
    python scripts/w2_bootstrap_matched.py
    python scripts/w2_bootstrap_matched.py --B 10000 --min-subjects 3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def pivots(adl: pd.DataFrame, activities: list[str]):
    """Per-subject x per-activity false-alarm counts and trial counts."""
    adl = adl.assign(fa=adl.fire_frame.notna().astype(int))
    fa = adl.pivot_table(index="subject", columns="activity", values="fa", aggfunc="sum", fill_value=0)
    n = adl.pivot_table(index="subject", columns="activity", values="fa", aggfunc="count", fill_value=0)
    fa = fa.reindex(columns=activities, fill_value=0)
    n = n.reindex(index=fa.index, columns=activities, fill_value=0)
    return fa.to_numpy(float), n.to_numpy(float), list(fa.index)


def ci(x: np.ndarray) -> list[float]:
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def pooled_rate(FA, N, idx):
    return FA[idx].sum() / max(N[idx].sum(), 1)


def std_rate(FA, N, idx, w):
    """Rate with each activity weighted by w (activities absent from the resample are dropped)."""
    fa, n = FA[idx].sum(0), N[idx].sum(0)
    valid = n > 0
    r = np.where(valid, fa / np.maximum(n, 1), 0.0)
    return float((w * valid * r).sum() / max((w * valid).sum(), 1e-12))


def analyse_adl(d: pd.DataFrame, B: int, min_subj: int, rng) -> dict:
    activities = sorted(d.activity.unique())
    el = d[d.group == "elderly_adl"]
    yo = d[d.group == "young_adl"]
    FAe, Ne, subj_e = pivots(el, activities)
    FAy, Ny, subj_y = pivots(yo, activities)
    Se, Sy = len(subj_e), len(subj_y)
    out: dict = {"n_subjects": {"elderly": Se, "young": Sy}}

    def draw(S):
        return rng.integers(0, S, S)

    # ---- 1. unadjusted, all ADL, subject bootstrap
    be, by = np.empty(B), np.empty(B)
    for b in range(B):
        be[b] = pooled_rate(FAe, Ne, draw(Se))
        by[b] = pooled_rate(FAy, Ny, draw(Sy))
    pe, py = pooled_rate(FAe, Ne, np.arange(Se)), pooled_rate(FAy, Ny, np.arange(Sy))
    diff = be - by
    out["unadjusted"] = {
        "elderly": {"rate": pe, "ci95": ci(be)},
        "young": {"rate": py, "ci95": ci(by)},
        "diff": {"rate": pe - py, "ci95": ci(diff), "p_diff_le_0": float((diff <= 0).mean())},
    }
    # per-subject spread (a plain descriptive view)
    ps_e = FAe.sum(1) / np.maximum(Ne.sum(1), 1)
    ps_y = FAy.sum(1) / np.maximum(Ny.sum(1), 1)
    out["per_subject_far"] = {
        "elderly": {"median": float(np.median(ps_e)), "min": float(ps_e.min()), "max": float(ps_e.max())},
        "young": {"median": float(np.median(ps_y)), "min": float(ps_y.min()), "max": float(ps_y.max())},
    }

    # ---- 2. activity-matched
    common = ((Ne > 0).sum(0) >= min_subj) & ((Ny > 0).sum(0) >= min_subj)
    cidx = np.where(common)[0]
    out["common_activities"] = [activities[i] for i in cidx]
    out["dropped_activities"] = [activities[i] for i in range(len(activities)) if not common[i]]
    if len(cidx) == 0:
        out["matched"] = None
        return out
    FAe_c, Ne_c, FAy_c, Ny_c = FAe[:, cidx], Ne[:, cidx], FAy[:, cidx], Ny[:, cidx]
    w_equal = np.ones(len(cidx))
    w_eldmix = Ne_c.sum(0)  # elderly activity mix (fixed from the full sample)

    matched = {}
    for name, w in (("equal_weights", w_equal), ("elderly_mix_weights", w_eldmix)):
        d_b = np.empty(B)
        e_b, y_b = np.empty(B), np.empty(B)
        for b in range(B):
            ie, iy = draw(Se), draw(Sy)
            e_b[b] = std_rate(FAe_c, Ne_c, ie, w)
            y_b[b] = std_rate(FAy_c, Ny_c, iy, w)
            d_b[b] = e_b[b] - y_b[b]
        e0 = std_rate(FAe_c, Ne_c, np.arange(Se), w)
        y0 = std_rate(FAy_c, Ny_c, np.arange(Sy), w)
        matched[name] = {
            "elderly": {"rate": e0, "ci95": ci(e_b)},
            "young": {"rate": y0, "ci95": ci(y_b)},
            "diff": {"rate": e0 - y0, "ci95": ci(d_b), "p_diff_le_0": float((d_b <= 0).mean())},
        }
    out["matched"] = matched

    # per-activity table (point estimates, common activities)
    rows = []
    for j, i in enumerate(cidx):
        rows.append({
            "activity": activities[i],
            "elderly_trials": int(Ne_c[:, j].sum()), "elderly_subjects": int((Ne_c[:, j] > 0).sum()),
            "elderly_far": float(FAe_c[:, j].sum() / Ne_c[:, j].sum()),
            "young_trials": int(Ny_c[:, j].sum()), "young_subjects": int((Ny_c[:, j] > 0).sum()),
            "young_far": float(FAy_c[:, j].sum() / Ny_c[:, j].sum()),
        })
    out["per_activity"] = rows
    return out


def analyse_falls(d: pd.DataFrame, B: int, rng) -> dict | None:
    f = d[d.group.str.endswith("fall")].assign(warned=lambda x: x.fire_frame.notna())
    per = f.groupby(["group", "subject"]).warned.agg(["mean", "sum", "count"]).reset_index()
    el = per[per.group == "elderly_fall"]
    yo = per[per.group == "young_fall"]
    if el.empty or yo.empty:
        return None
    S = len(yo)
    boot = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, S, S)
        boot[b] = yo["sum"].to_numpy()[idx].sum() / yo["count"].to_numpy()[idx].sum()
    se = float(el["mean"].iloc[0])
    ym = yo["mean"].to_numpy()
    return {
        "elderly_subjects_with_falls": int(len(el)),
        "elderly_warning_rate": se,
        "young_pooled_warning_rate": float(yo["sum"].sum() / yo["count"].sum()),
        "young_pooled_ci95_subject_bootstrap": ci(boot),
        "young_per_subject_rate": {"min": float(ym.min()), "p25": float(np.percentile(ym, 25)),
                                   "median": float(np.median(ym)), "p75": float(np.percentile(ym, 75)),
                                   "max": float(ym.max())},
        "share_of_young_subjects_at_or_below_elderly_rate": float((ym <= se).mean()),
    }


def fmt(p: float) -> str:
    return f"{100 * p:.1f}%"


def report(model: str, res: dict, detail: bool) -> None:
    print(f"\n=== {model} ===")
    u = res["adl"]["unadjusted"]
    print(f"Subjects: {res['adl']['n_subjects']}")
    print("Subject-level bootstrap, all ADL (unadjusted):")
    for g in ("elderly", "young"):
        print(f"  {g:8s} {fmt(u[g]['rate'])}  95% CI [{fmt(u[g]['ci95'][0])}, {fmt(u[g]['ci95'][1])}]")
    dd = u["diff"]
    print(f"  diff     {100 * dd['rate']:+.1f} pts  95% CI [{100 * dd['ci95'][0]:+.1f}, {100 * dd['ci95'][1]:+.1f}]"
          f"  P(diff<=0)={dd['p_diff_le_0']:.3f}")
    m = res["adl"].get("matched")
    if m:
        print(f"Activity-matched (common activities: {', '.join(res['adl']['common_activities'])}"
              f"; dropped: {', '.join(res['adl']['dropped_activities']) or 'none'}):")
        for name, v in m.items():
            dd = v["diff"]
            print(f"  {name:20s} elderly {fmt(v['elderly']['rate'])} vs young {fmt(v['young']['rate'])}  "
                  f"diff {100 * dd['rate']:+.1f} pts  95% CI [{100 * dd['ci95'][0]:+.1f}, {100 * dd['ci95'][1]:+.1f}]"
                  f"  P(diff<=0)={dd['p_diff_le_0']:.3f}")
    if detail and res["adl"].get("per_activity"):
        print("\nPer-activity false-alarm rate (common activities):")
        print(pd.DataFrame(res["adl"]["per_activity"]).round(3).to_string(index=False))
    fl = res.get("falls")
    if fl:
        y = fl["young_per_subject_rate"]
        print(f"Falls: SE06 warned {fmt(fl['elderly_warning_rate'])}; young pooled {fmt(fl['young_pooled_warning_rate'])} "
              f"[{fmt(fl['young_pooled_ci95_subject_bootstrap'][0])}, {fmt(fl['young_pooled_ci95_subject_bootstrap'][1])}]; "
              f"young per-subject median {fmt(y['median'])} (range {fmt(y['min'])}-{fmt(y['max'])}); "
              f"{fmt(fl['share_of_young_subjects_at_or_below_elderly_rate'])} of young subjects at or below SE06")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/w2_elderly/w2_per_trial.csv")
    ap.add_argument("--out", default="results/w2_elderly")
    ap.add_argument("--B", type=int, default=5000, help="bootstrap replicates")
    ap.add_argument("--min-subjects", type=int, default=3,
                    help="an activity counts as 'common' only if >= this many subjects in EACH group did it")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--detail-model", default="production")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    rng = np.random.default_rng(args.seed)
    results = {}
    for model in df.model.unique():
        d = df[df.model == model]
        results[model] = {"adl": analyse_adl(d[d.group.str.endswith("adl")], args.B, args.min_subjects, rng),
                          "falls": analyse_falls(d, args.B, rng)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "w2_bootstrap_matched.json").write_text(json.dumps(results, indent=2))
    for model, res in results.items():
        report(model, res, detail=(model == args.detail_model))
    print(f"\nModels analysed: {list(results)}  (B={args.B}, min-subjects={args.min_subjects})")
    print(f"Saved {out / 'w2_bootstrap_matched.json'}")


if __name__ == "__main__":
    main()
