"""Download pinned public inputs and reconstruct the exact token arrays by record and offset."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCES = json.loads((ROOT / "sources.json").read_text())
SPEC = json.loads((ROOT / "protocol.json").read_text())


def check(path, info):
    if not path.is_file() or path.stat().st_size != info["size"]:
        return False
    h = hashlib.sha256() if "sha256" in info else hashlib.sha1(f"blob {info['size']}\0".encode())
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest() == info.get("sha256", info.get("blob"))


def fetch(tag, folder, *, tokens_only=False):
    from huggingface_hub import hf_hub_download

    src = SOURCES[tag]
    for file, info in src["files"].items():
        if tokens_only and file.endswith(".safetensors"):
            continue
        path = folder / file
        if not path.exists():
            hf_hub_download(
                repo_id=src["repo"],
                filename=file,
                revision=src["revision"],
                repo_type="dataset" if tag in ("wiki", "c4") else "model",
                local_dir=folder,
            )
        if not check(path, info):
            raise ValueError(f"Unexpected contents in {path}")


def digest(ids):
    return hashlib.sha256(np.ascontiguousarray(ids, dtype="<i8").tobytes()).hexdigest()


def reconstruct(tag, model, c4, wiki, out):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    spec = json.loads((ROOT / "inputs" / f"{tag}.json").read_text())
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    out.mkdir(exist_ok=True, parents=True)

    def store(name, rows, expected):
        ids = np.asarray(rows, dtype="<i8")
        if digest(ids) != expected:
            raise ValueError(f"{tag} {name} token hash mismatch. Check the tokenizer revision.")
        np.save(out / (name + ".npy"), ids, allow_pickle=False)
        print(tag, name, ids.shape, expected)

    text = "\n\n".join(pq.read_table(wiki, columns=["text"])["text"].to_pylist())
    seq = tok.encode(text, add_special_tokens=False, verbose=False)
    store(
        "test",
        [seq[i * 512 : (i + 1) * 512] for i in spec["test"]["indices"]],
        spec["test"]["sha256"],
    )
    need = {index for draw in spec["draws"].values() for index, _, _ in draw["samples"]}
    selected = {}
    with gzip.open(c4, "rb") as fh:
        for i, line in enumerate(fh):
            if i in need:
                selected[i] = tok.encode(json.loads(line)["text"], verbose=False)
    for seed, draw in spec["draws"].items():
        ids = []
        for index, start, length in draw["samples"]:
            doc = selected[index]
            if len(doc) != length:
                raise ValueError(f"Unexpected token count for record {index}")
            ids.append(doc[start : start + 2048])
        store("c4_" + seed, ids, draw["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=SPEC["models"])
    parser.add_argument("--tokens-only", action="store_true", help="Skip model weights")
    tag_args = parser.parse_args()
    tag = tag_args.tag
    root = Path("data")
    for item in ("c4", "wiki", tag):
        fetch(item, root / item, tokens_only=tag_args.tokens_only)
    reconstruct(
        tag,
        root / tag,
        root / "c4" / next(iter(SOURCES["c4"]["files"])),
        root / "wiki" / next(iter(SOURCES["wiki"]["files"])),
        root / tag / "tokens",
    )


if __name__ == "__main__":
    main()
