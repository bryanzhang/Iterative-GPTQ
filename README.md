# Iterative-GPTQ

**Alternating Refinement of Integer Codes and Group Scales for Large Language Model Quantization**

Junhao Zhang · Independent Researcher

[Preprint v2](https://doi.org/10.5281/zenodo.25787923) · 30 December 2026 · [Latest version](https://doi.org/10.5281/zenodo.25743845)

Iterative-GPTQ starts from a packed GPTQModel solution. It refits all scales of an output row together, then asks GPTQ to propose a new row of integer codes on the current grids. Each row keeps a proposal only when its calibration MSE falls after the scales have been stored in FP16. The first rejection stops that row.

- [Run a small projection](#try-it-on-cpu) without downloading weights.
- [Check the recorded results](#check-the-recorded-results) with NumPy.
- [Reproduce the three-way comparison](benchmarks/README.md) on CUDA.

## Try it on CPU

Use Python 3.12 and a PyTorch build for your platform. The adapter depends on internal APIs in GPTQModel 7.15.0. Install that version following the [upstream instructions](https://github.com/ModelCloud/GPTQModel) if your platform needs a separate build.

```bash
python -m pip install -e .
python -m examples.projection
python -m unittest discover -s tests -v
```

```python
import torch
from iterative_gptq import quantize

torch.manual_seed(21)
weight = torch.randn(64, 256) / 16
inputs = torch.randn(512, 256)
result = quantize(weight, bits=3, inputs=inputs)
print(result.before.mean().item(), result.after.mean().item())
print(result.tried, result.accepted)
decoded = result.dequantize()
```

The weight layout is `[out, in]`. Input features have shape `[tokens, in]`. The public interface uses symmetric W3 or W4, 128 contiguous inputs per group and an output count divisible by 32. Pass `gram=X.double().T @ X.double() / len(X), nsamples=len(X)` in place of `inputs=X` to reuse a second moment. CPU uses the reference path. CUDA defaults to the native block update. Use `fused=False` for the reference path on CUDA.

The `initial` and `packed` dictionaries contain GPTQ v2 fields named `proj.qweight`, `proj.qzeros`, `proj.scales` and `proj.g_idx`. Signed scales require a compatible decoder. Verify the target kernel before deployment.

## How a row changes

1. [Initialize](iterative_gptq/backend.py) once with GPTQModel. Keep its groups and zero points.
2. [Fit all scales](iterative_gptq/fit.py) jointly at the initial codes. Retain cross-group terms. Test the stored scales against the initial solution.
3. For each surviving row, propose new codes using the original dense weights and the last accepted grids. Refit the scales for the proposed codes.
4. [Accept or stop](iterative_gptq/solver.py) using the whole row's stored reconstruction. Count both the first scale fit and the final rejected attempt. There is no iteration cap.

For calibration inputs $X$, define $G=X^\top X/N$. A row with codes $c$ and scales $s$ decodes to $B(c)s$, where column $g$ of $B$ contains the codes in group $g$ and zeros elsewhere. The continuous refit solves

$$
(B^\top G B)s=B^\top G w.
$$

The implementation uses FP64 and a bounded fallback, rounds to FP16, then compares $(B s-w)^\top G(B s-w)$. GPTQ damping affects the code proposal only. The acceptance rule guarantees non-increasing error on the supplied inputs. Held-out perplexity can move in either direction.

## Check the recorded results

**Version 2** adds four zero-shot tasks and examines solver time across model sizes. We re-scored Gemma 4 12B with a beginning-of-sequence token (BOS) before each independent input. The quantized weights, calibration inputs and 32,704 WikiText-2 targets are unchanged. For the previous scoring protocol, see [preprint v1](https://doi.org/10.5281/zenodo.25743846) and its [code and results](https://github.com/bryanzhang/Iterative-GPTQ/tree/d01e28189095a3fd1bd73e6d50e6c66887279d0d).

```bash
python -m pip install numpy
python results/summarize.py
python results/summarize.py --json
```

These commands recompute perplexity from [per-window losses](results/measurements.json) for 90 quantized runs and five BF16 references. The comparison uses three calibration seeds, 128 × 2,048 C4 tokens per seed, and 64 fixed WikiText-2 windows of 512 tokens. Lower PPL is better.

| Model | BF16 | GPTQ W3 | Iterative W3 | JointQ W3 | GPTQ W4 | Iterative W4 | JointQ W4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B | 19.7114 | 23.5020 | **21.6751** | 22.3072 | 19.9906 | **19.4279** | 19.8195 |
| Mistral-7B-v0.3 | 7.5462 | 9.5190 | **8.9537** | 9.4321 | 7.8498 | **7.8223** | 7.8462 |
| Qwen3-8B-Base | 9.5771 | 12.2192 | **11.2938** | 11.7565 | 10.1121 | **9.9801** | 10.0639 |
| Gemma-4-12B | 9.1642 | 12.9072 | **11.4514** | 12.1255 | 9.8533 | **9.7051** | 9.7860 |
| Qwen3-14B-Base | 8.6510 | 10.9358 | **10.1886** | 10.2916 | 9.0141 | **8.9564** | 8.9632 |

Within each model we average log losses before exponentiating. Across models we take the geometric mean of paired ratios. JointQ receives both the shared GPTQ candidate and Clip-Optimize, with regularization and adaptive retry.

| Comparison | PPL change | Calibration MSE change | Solver time ratio | Lower PPL by seed |
|---|---:|---:|---:|---:|
| W3 vs GPTQ | −7.90% | −28.44% | 22.95× | 15/15 |
| W3 vs JointQ | −3.69% | −8.87% | 0.26× | 15/15 |
| W4 vs GPTQ | −1.33% | −13.08% | 17.71× | 13/15 |
| W4 vs JointQ | −0.81% | +2.27% | 0.22× | 11/15 |

A single GPTQ pass was fastest. The solver numbers exclude calibration capture and evaluation. The W4 gap against JointQ on Qwen3-14B-Base is small, and its paired interval includes zero. The small Qwen3-4B W4 gain against BF16 applies to this sample of windows. The BF16 control for that model ran on Apple MPS, while the quantized runs used CUDA. All quantized measurements use decoded FP16 projections. Packed inference latency and kernel accuracy remain unmeasured.

## Zero-shot accuracy

The [v2 preprint](https://zenodo.org/records/25787923) reports 6,653 questions across PIQA, ARC-Easy, ARC-Challenge and WinoGrande. We give each task and each of the five models equal weight and average over three calibration seeds.

| Weights | GPTQ | Iterative-GPTQ | JointQ |
|---|---:|---:|---:|
| W3 | 62.44% | 66.90% | 66.49% |
| W4 | 70.93% | 70.93% | 70.99% |

At W3, the mean gains computed before rounding are 4.47 percentage points over GPTQ and 0.41 points over JointQ. Mistral is the exception against JointQ, with a 2.40-point drop despite lower perplexity. At W4, the mean differences are below 0.06 points. Section 6 reports paired intervals, and Appendix C gives task-level scores.

## Citation and license

Use [CITATION.cff](CITATION.cff) for the paper citation and software version. The original code is available under [Apache-2.0](LICENSE). The preprint has its own rights statement on Zenodo. [GPTQ](https://github.com/IST-DASLab/gptq), [GPTQModel](https://github.com/ModelCloud/GPTQModel) and [OneCompression](https://github.com/FujitsuResearch/OneCompression) are credited separately. Their terms and the terms of each checkpoint and dataset continue to apply. The repository contains no model weights or corpus text.
