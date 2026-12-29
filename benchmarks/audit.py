# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0
"""Independently check solver logs and summarize completed seeds."""

import hashlib
import json
from itertools import zip_longest
from pathlib import Path

import numpy as np

from .prepare import ROOT, SPEC

arms = SPEC["methods"]


def read(file):
    return json.loads(file.read_text())


def sha(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit(tag, seed, *, root=Path("outputs"), protocol=ROOT / "protocol.json", spec=SPEC):
    folder = root / tag
    inputs = read(ROOT / "inputs" / (tag + ".json"))
    path = folder / f"{seed}_progress.json"
    progress = read(path)
    result = read(folder / f"{seed}_results.json")
    env = result["environment"]
    assert result["progress_sha256"] == sha(path) and env == progress["environment"]
    assert env["protocol"] == sha(protocol) and env["inputs"] == sha(
        ROOT / "inputs" / (tag + ".json")
    )
    assert env["calibration"] == inputs["draws"][str(seed)]["sha256"]
    assert env["test"] == inputs["test"]["sha256"] and not env["tf32"]
    assert env["seed"] == seed and env["tag"] == tag and env["gptqmodel"] == spec["gptqmodel"]
    assert env["source"] and seed in spec["seeds"]
    _, layers, num = spec["models"][tag]
    blocks = progress["blocks"]
    assert [r["block"] for r in blocks] == list(range(layers))
    assert set(result["scores"]) == {"3", "4"}
    report = {}
    for bit, scores in result["scores"].items():
        assert set(scores) == set(arms)
        projections = []
        for i, block in enumerate(blocks):
            part = block["widths"][bit]
            assert block["calibration_s"] > 0 and set(part["forward_s"]) == set(arms)
            ps = part["projections"]
            want = set(("q", "k", "v", "o", "gate", "up", "down"))
            if tag == "g12" and i % 6 == 5:
                want.remove("v")
            assert set(ps) == want
            for name, row in ps.items():
                r, d = row["shape"]
                assert d % 128 == 0 and r > 0 and row["weight_squared"] > 0
                ms = row["methods"]
                assert set(ms) == set(arms)
                g, it, j = [ms[a] for a in arms]
                assert all(
                    len(m["initial"]) == 64
                    and m["initial"] == g["packed"]
                    and m["seconds"] > 0
                    and m["peak_bytes"] > 0
                    and m["mse"] >= 0
                    for m in ms.values()
                )
                assert it["mse"] <= g["mse"] + 1e-14
                diag = it["diagnostics"]
                t, a = diag["tried"], diag["accepted"]
                assert len(t) == len(a) > 0 and t[0] == r and t[1:] == a[:-1]
                if spec["attempt_cap"] is None:
                    assert a[-1] == 0 and min(t) > 0
                    assert diag["fused_calls"] == (len(t) - 1) * (d // 128)
                else:
                    assert len(t) == spec["attempt_cap"]
                assert all(0 <= y <= x for x, y in zip(t, a))
                assert 0 <= diag["negative"] <= diag["scales"] == r * d // 128
                jd = j["diagnostics"]
                assert (
                    jd["candidate"] == "GPTQ+Clip-Optimize"
                    and 0 <= jd["clip_rows"] <= r
                    and jd["clip_s"] > 0
                )
                retries = bool(jd.get("retried"))
                lam = spec["lambda"][bit][name]
                assert [s["lam"] for s in jd["solves"]] == ([lam, 0.01] if retries else [lam])
                if lam == 0:
                    assert retries == (jd["relative_error"] >= 0.2)
                else:
                    assert not retries
                assert jd["passes"] == jd["solves"][-1]["passes"]
                for run in jd["solves"]:
                    if spec["max_passes"] is None:
                        improved = run["improved"]
                        assert run["passes"] == len(improved) > 0
                        assert all(0 <= x <= r for x in improved)
                        assert all(x * 10 >= r for x in improved[:-1]) and improved[-1] * 10 < r
                    else:
                        assert 1 <= run["passes"] <= spec["max_passes"]
                projections.append(row)
        assert len(projections) == num
        summary = report[bit] = {}
        for arm, s in scores.items():
            assert s["token_sha256"] == env["test"] and len(s["nll"]) == 64
            assert (
                s["device"] == "cuda" and s["dtype"] == "float16" and s["loss_dtype"] == "float32"
            )
            assert s["max_cpu_loss_diff"] < 2e-4 and np.isfinite(s["nll"]).all()
            np.testing.assert_allclose(np.exp(np.mean(s["nll"])), s["ppl"], rtol=1e-11)
            take = ["gptq"] if arm == "gptq" else ["gptq", arm]
            ms = [p["methods"][arm] for p in projections]
            counted = [p["methods"][a] for p in projections for a in take]
            dims = [p["shape"][0] for p in projections]
            rec = summary[arm] = dict(
                ppl=s["ppl"],
                nll=s["nll"],
                solver_s=sum(m["seconds"] for m in counted),
                incremental_s=0.0 if arm == "gptq" else sum(m["seconds"] for m in ms),
                peak_bytes=max(m["peak_bytes"] for m in counted),
                evaluation_s=s["seconds"] + sum(b["widths"][bit]["forward_s"][arm] for b in blocks),
                mse=float(np.average([m["mse"] for m in ms], weights=dims)),
                relative_norm=(
                    sum(m["werr"] for m in ms) / sum(r["weight_squared"] for r in projections)
                )
                ** 0.5,
            )
            ds = [m["diagnostics"] for m in ms]
            if arm == "iterative":
                t = np.array([sum(x) for x in zip_longest(*(d["tried"] for d in ds), fillvalue=0)])
                hist = t - np.r_[t[1:], 0]
                assert hist.sum() == sum(dims)
                mid = (hist.sum() - 1) // 2
                median = float(np.mean(np.searchsorted(hist.cumsum(), [mid, hist.sum() // 2]) + 1))
                rec.update(
                    tries=t.tolist(),
                    mean_attempts=float(t.sum() / t[0]),
                    median_attempts=median,
                    tenth_fraction=float(t[9] / t[0]) if len(t) >= 10 else 0.0,
                    negative_fraction=sum(d["negative"] for d in ds) / sum(d["scales"] for d in ds),
                )
            if arm == "joint_shared":
                rec.update(
                    retries=sum(bool(d.get("retried")) for d in ds),
                    clip_s=sum(d["clip_s"] for d in ds),
                    clip_rows_fraction=sum(d["clip_rows"] for d in ds) / sum(dims),
                    mean_passes=float(np.mean([d["passes"] for d in ds])),
                )
    print("Audited", tag, seed)
    return dict(
        seed=seed,
        environment=env,
        calibration_s=sum(b["calibration_s"] for b in blocks),
        widths=report,
    )


def summarize(
    tag, required=None, *, root=Path("outputs"), protocol=ROOT / "protocol.json", spec=SPEC
):
    folder = root / tag
    runs = [
        audit(tag, s, root=root, protocol=protocol, spec=spec)
        for s in spec["seeds"]
        if (folder / f"{s}_results.json").exists()
    ]
    seeds = [r["seed"] for r in runs]
    if not seeds:
        raise FileNotFoundError(f"No completed seeds in {folder}")
    assert required is None or required in seeds
    assert len({r["environment"]["source"] for r in runs}) == 1, "Mixed source versions"
    out = dict(seeds=seeds, complete=seeds == spec["seeds"], widths={}, per_seed=runs)
    for b in ("3", "4"):
        group = out["widths"][b] = {}
        arrays = {}
        for a in arms:
            v = [r["widths"][b][a] for r in runs]
            x = arrays[a] = np.array([s["nll"] for s in v])
            group[a] = dict(
                ppl=float(np.exp(x.mean())),
                per_seed=np.exp(x.mean(1)).tolist(),
                minutes=float(np.mean([s["solver_s"] for s in v])) / 60,
                incremental_minutes=float(np.mean([s["incremental_s"] for s in v])) / 60,
            )
        ix = np.random.default_rng(20261226).integers(0, 64, (10000, 64))
        for a in ("gptq", "joint_shared"):
            delta = arrays["iterative"] - arrays[a]
            group["vs_" + a] = dict(
                relative=float(np.expm1(delta.mean())),
                interval=np.percentile(np.expm1(delta.mean(0)[ix].mean(1)), [2.5, 97.5]).tolist(),
                wins=int((delta.mean(1) < 0).sum()),
            )
    path = folder / "summary.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)
    print(tag, seeds, out["widths"], flush=True)
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("tag", choices=SPEC["models"])
    summarize(parser.parse_args().tag)
