"""准备有来源、独立 train/val、可校验的本地 uint16 token 流。"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import torch
from tokenizer import ByteTokenizer

REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
DATASET = "https://huggingface.co/datasets/roneneldan/TinyStories"
LICENSE = "https://cdla.dev/sharing-1-0/"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare(out, train_stories, val_stories, provenance):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    tok = ByteTokenizer()
    seen = set()
    manifest = {"tokenizer": "utf8-byte-v1+eos256", "vocab_size": tok.vocab_size,
                "provenance": provenance, "splits": {}}
    # 完整故事精确去重；val 中与 train 重复的故事去掉。不声称近重复已排除。
    for name, stories in (("train", train_stories), ("val", val_stories)):
        ids, kept, dropped = [], 0, 0
        for story in stories:
            story = story.strip()
            digest = hashlib.sha256(story.encode("utf-8")).hexdigest()
            if not story or digest in seen:
                dropped += 1
                continue
            seen.add(digest)
            kept += 1
            ids.extend(tok.encode(story, eos=True))
        if len(ids) < 1024:
            raise ValueError(f"{name} 至少需要 1024 个 byte tokens，当前 {len(ids)}")
        dest = out / f"{name}.bin"
        np.asarray(ids, dtype="<u2").tofile(dest)
        manifest["splits"][name] = {"tokens": len(ids), "stories": kept,
                                     "duplicates_or_empty_removed": dropped,
                                     "sha256": sha256(dest)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def download_prefix(filename, cap):
    """仅下载固定版本前 cap bytes；超时/服务器不支持小范围时直接报错。"""
    url = f"{DATASET}/resolve/{REVISION}/{filename}"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / filename
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--max-time", "60", "--range", f"0-{cap-1}",
                        "--max-filesize", str(cap), url, "-o", str(path)], check=True)
        raw = path.read_bytes()
    # 仅保留已完整结束的故事；最后半个故事（包括截断 UTF-8）丢弃。
    parts = raw.split(b"<|endoftext|>")
    if len(parts) < 2:
        raise ValueError("下载前缀没有完整故事")
    return [part.decode("utf-8") for part in parts[:-1]], {
        "url": url, "downloaded_bytes": len(raw), "prefix_sha256": hashlib.sha256(raw).hexdigest()}


class TokenData:
    def __init__(self, folder, context):
        folder = Path(folder)
        self.manifest = json.loads((folder / "manifest.json").read_text())
        self.context = context
        self.streams = {}
        for split in ("train", "val"):
            path = folder / f"{split}.bin"
            expected = self.manifest["splits"][split]
            if sha256(path) != expected["sha256"]:
                raise ValueError(f"{split} 数据哈希不匹配")
            stream = np.memmap(path, dtype="<u2", mode="r")
            if len(stream) != expected["tokens"] or len(stream) <= context:
                raise ValueError(f"{split} 数据长度错误或小于 context+1")
            if int(stream.max()) >= ByteTokenizer.vocab_size:
                raise ValueError("token id 超出词表")
            self.streams[split] = stream

    def batch(self, split, batch_size, rng, device):
        stream = self.streams[split]
        # 从各自流中抽窗口；x 和 y 相差一个 token。窗口绝不会跨越 train/val。
        starts = torch.randint(len(stream) - self.context, (batch_size,), generator=rng)
        windows = np.stack([stream[int(s):int(s)+self.context+1] for s in starts]).astype(np.int64)
        x = torch.from_numpy(windows[:, :-1].copy()).to(device)
        y = torch.from_numpy(windows[:, 1:].copy()).to(device)
        return x, y


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--source", choices=["tinystories", "fixture"], default="fixture")
    p.add_argument("--train-bytes", type=int, default=2*1024*1024)
    p.add_argument("--val-bytes", type=int, default=512*1024)
    args = p.parse_args()
    if Path(args.out).exists():
        p.error("输出目录已存在；保留原数据，请指定新目录")
    if args.source == "tinystories":
        if not 16384 <= args.train_bytes <= 64*1024*1024 or not 16384 <= args.val_bytes <= 8*1024*1024:
            p.error("本脚本小子集预算：train 16KiB–64MiB，val 16KiB–8MiB")
        train, tr = download_prefix("TinyStories-train.txt", args.train_bytes)
        val, va = download_prefix("TinyStories-valid.txt", args.val_bytes)
        provenance = {"source": "TinyStories-prefix-subset", "revision": REVISION,
                      "license": "CDLA-Sharing-1.0", "license_url": LICENSE,
                      "train": tr, "val": va,
                      "changes": "prefix only; incomplete trailing story dropped; exact dedup; UTF-8 bytes + EOS"}
    else:
        # 自建测试夹具，仅用于离线连通性测试，不充当预训练语料或能力证据。
        train = [f"Story {i}: Mia found a {item} in the garden. She called her friend Ben. "
                 f"They put the {item} beside the tree and went home before dinner. "
                 "The sun was warm, the wind was soft, and the children felt happy."
                 for i, item in enumerate(["ball", "cup", "hat", "book", "key", "box", "kite", "toy"])]
        val = [f"New tale {i}: Tom saw a {item} near the lake. He asked Anna to help. "
               f"Anna picked up the {item} and smiled. They walked to the little house. "
               "After lunch they told a story and played until the stars came out."
               for i, item in enumerate(["shell", "leaf", "stone", "boat", "flower", "bell"])]
        provenance = {"source": "assistant-authored-offline-fixture", "purpose": "plumbing test only"}
    prepare(args.out, train, val, provenance)


if __name__ == "__main__":
    main()
