# Reproduce the comparison

Run commands from the repository root. To check the archived numbers on CPU, run `python results/summarize.py`. A full replay downloads the selected checkpoint and performs a new quantization. The code streams one decoder block at a time.

## Environment

The original quantized runs used NVIDIA A100 PCIe 40 GB, PyTorch 2.16.0+cu132, Transformers 5.27.1 and GPTQModel 7.15.0. Install a CUDA-enabled build of PyTorch and the matching GPTQModel CUDA extensions first. Run without Python optimization flags so solver and audit checks execute. Use one process per working tree and GPU.

```bash
python -m pip install -e '.[benchmark]'
git clone --no-checkout https://github.com/FujitsuResearch/OneCompression.git data/OneCompression
python -m benchmarks.prepare m7 --tokens-only
python -m benchmarks.prepare m7
python -m benchmarks.run m7 --seeds 21
python -m benchmarks.audit m7
```

The first preparation command is an optional low-cost check. The second adds the weights. To finish the remaining seeds, run `python -m benchmarks.run m7` and then repeat the audit. The runner verifies completed results before skipping them. Keep the code, environment, and input files fixed across restarts. A rotating hidden-state checkpoint and the logs live in `outputs/<tag>/`. Allow space for two copies of the hidden states as well as the model and source data. The runner discards per-layer packed weights after scoring.

| Tag | Checkpoint | Decoder blocks | Quantized projections |
|---|---|---:|---:|
| q4 | Qwen/Qwen3-4B | 36 | 252 |
| m7 | mistralai/Mistral-7B-v0.3 | 32 | 224 |
| q8 | Qwen/Qwen3-8B-Base | 36 | 252 |
| g12 | google/gemma-4-12B | 48 | 328 |
| q14 | Qwen/Qwen3-14B-Base | 40 | 280 |

## What is fixed

- [Sources](sources.json) pin the checkpoint revisions, C4 English train shard 00000 and WikiText-2 raw test data. Obtain access to each checkpoint under its terms. The preparation script uses the local Hugging Face login when needed.
- [Input manifests](inputs/) contain document indices, token offsets, lengths and hashes. For each seed 21, 22 and 23 the original sampler drew C4 records with replacement, kept documents longer than 2,048 tokens, then chose a valid start excluding the final possible offset. Replaying the recorded coordinates reconstructs all three sets of 128 windows.
- WikiText-2 entries are joined with two newlines and encoded without special tokens. The selected 64 non-overlapping 512-token blocks use NumPy seed 2026. Each contributes 511 next-token losses. Window indices depend on the tokenizer.
- [Protocol](protocol.json) fixes W3/W4, symmetric G128, activation group awareness, 5% native damping, FP32 dense replay, FP64 second moments and FP16 decoded evaluation. The code streams dense inputs for all methods, with separate test states for every quantized model. The Gemma adapter uses its text decoder and accounts for shared K/V projections.
- [JointQ](joint.py) reads the author core and license from OneCompression commit [b2c4bcf](https://github.com/FujitsuResearch/OneCompression/tree/b2c4bcf46eda847280258b30c3dcf95189da7e7c). It checks the [original digests](onecompression.json) and inserts pass counters into a local cache. It supplies the exact same packed GPTQ candidate as Iterative-GPTQ, enables Clip-Optimize, and uses the paper's regularization schedule and adaptive retry. The search stops when fewer than 10% of rows improve by more than the native tolerance. Clip-Optimize-EP, ILS and group reassignment are off.
- [Solver timing](solvers.py) includes the shared GPTQ initialization once per method and all retries. Dense capture, checkpoint I/O, evaluation and the independent audit are excluded. Validation inside the optimizer is timed. Absolute timing can change with software, hardware and instrumentation.

## Gemma scoring in preprint v2

For Gemma 4 12B, the [runner](run.py) prepends the checkpoint's BOS token (ID 2) before each 512-token test window and drops its hidden state before scoring. This keeps the same 511 losses per window, for text tokens 2 through 512. The input manifest and the test digest identify the original text without the prefix. Calibration and all four other checkpoints are unchanged.

The [v2 measurements](../results/measurements.json) use the archived Gemma weights. The CUDA replay quantizes from scratch. To reproduce the earlier evaluation, use the [v1 code and measurements](https://github.com/bryanzhang/Iterative-GPTQ/tree/d01e28189095a3fd1bd73e6d50e6c66887279d0d) in a separate working tree.

## Reading the output

The audit checks the number of projections, hashes of the shared candidate, stopping conditions, per-row acceptance counts, retry decisions and test losses. It writes `outputs/<tag>/summary.json`. The paired interval resamples 64 test windows 10,000 times after averaging paired differences over the three fixed seeds. It measures test-window uncertainty conditional on those seeds.

[Recorded measurements](../results/measurements.json) come from the paper runs. The packaged solver was compared with the experiment driver on six small CPU problems. All packed tensors and acceptance counts agreed. All 20 token arrays were reconstructed against the original digests. The repackaged CUDA driver has yet to be rerun end to end. The BF16 reference losses are provided separately in the measurements file. The CUDA replay runs the three quantized methods.
