"""Recompute the paired PPL, calibration MSE and solve-time comparisons without a GPU."""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METHODS = ("gptq", "iterative", "joint_shared")
TAGS = ("q4", "m7", "q8", "g12", "q14")
SEEDS = ("21", "22", "23")


def aggregate(data):
    if set(data) != set(TAGS):
        raise ValueError("Expected the five paper checkpoints")
    rows = []
    for tag in TAGS:
        model = data[tag]
        bf = model["bf16"]
        assert len(bf["nll"]) == 64 and set(model["runs"]) == set(SEEDS)
        np.testing.assert_allclose(np.exp(np.mean(bf["nll"])), bf["ppl"], rtol=1e-9)
        for bits in ("3", "4"):
            trials = [model["runs"][seed][bits] for seed in SEEDS]
            assert all(set(t) == set(METHODS) for t in trials)
            entry = {"model": model["model"], "bits": int(bits), "bf16": bf["ppl"]}
            losses = {}
            for method in METHODS:
                samples = [trial[method] for trial in trials]
                nll = losses[method] = np.asarray([s["nll"] for s in samples])
                assert nll.shape == (3, 64) and np.isfinite(nll).all()
                np.testing.assert_allclose(
                    np.exp(nll.mean(1)), [s["ppl"] for s in samples], rtol=1e-9
                )
                assert all(s["solver_s"] > 0 and s["mse"] >= 0 for s in samples)
                entry[method] = {
                    "ppl": float(np.exp(nll.mean())),
                    "minutes": float(np.mean([s["solver_s"] for s in samples])) / 60,
                    "mse": float(np.mean([s["mse"] for s in samples])),
                }
            assert all(t["iterative"]["mse"] <= t["gptq"]["mse"] for t in trials)
            ix = np.random.default_rng(20261226).integers(0, 64, (10000, 64))
            for base in ("gptq", "joint_shared"):
                diff = losses["iterative"] - losses[base]
                entry["vs_" + base] = dict(
                    relative=float(np.expm1(diff.mean())),
                    interval=np.percentile(
                        np.expm1(diff.mean(0)[ix].mean(1)), [2.5, 97.5]
                    ).tolist(),
                    wins=int((diff.mean(1) < 0).sum()),
                )
            rows.append(entry)
    return rows


def headline(rows):
    for b in (3, 4):
        group = [r for r in rows if r["bits"] == b]
        for base in ("gptq", "joint_shared"):

            def ratio(metric):
                return np.exp(
                    np.mean([np.log(r["iterative"][metric] / r[base][metric]) for r in group])
                )

            print(
                f"W{b} vs {base}  PPL {ratio('ppl') - 1:+.2%}   MSE {ratio('mse') - 1:+.2%}"
                f"   solver {ratio('minutes'):.2f}x   paired wins {sum(r['vs_' + base]['wins'] for r in group)}/15"
            )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--json", action="store_true", help="Include paired bootstrap intervals and all metrics"
    )
    args = cli.parse_args()
    records = json.loads((HERE / "measurements.json").read_text())
    rows = aggregate(records)
    if args.json:
        print(json.dumps(rows, indent=2, allow_nan=False))
        return
    print("Checkpoint                      bits     BF16     GPTQ   Iterative   JointQ")
    for row in rows:
        print(
            f"{row['model']:<32} W{row['bits']}   {row['bf16']:7.4f}   {row['gptq']['ppl']:7.4f}"
            f"   {row['iterative']['ppl']:7.4f}   {row['joint_shared']['ppl']:7.4f}"
        )
    headline(rows)


if __name__ == "__main__":
    main()
