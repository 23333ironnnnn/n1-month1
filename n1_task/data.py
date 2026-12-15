"""准备有来源、独立 train/val、可校验的本地 uint16 token 流。"""
import argparse                                  # 读命令行参数，如下载多少字节。
import hashlib                                   # 给文件或故事计算指纹，用来核对和去重。
import json                                      # 读写数据清单。
from pathlib import Path                         # 用 Path 拼接目录和文件名。
import subprocess                                # 运行系统下载工具 curl。
import tempfile                                  # 临时存放下载内容。
import numpy as np                               # 用 NumPy 保存编号、拼成表格。
import torch                                     # 用 PyTorch 抽起点、创建张量。
from tokenizer import ByteTokenizer              # 取来文字和编号互转的工具。

REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"  # 锁定数据集的具体版本，方便复查。
DATASET = "https://huggingface.co/datasets/roneneldan/TinyStories"  # 指定 TinyStories 的数据来源。
LICENSE = "https://cdla.dev/sharing-1-0/"        # 保存许可证链接。


def sha256(path):                                # 给文件内容算出一个可比对的指纹。
    h = hashlib.sha256()                         # 准备 SHA-256 计算器。
    with Path(path).open("rb") as f:             # 按原始字节打开文件。
        for block in iter(lambda: f.read(1024 * 1024), b""):  # 每次读 1 MiB，读到空就结束。
            h.update(block)                      # 把这一块也算进文件指纹。
    return h.hexdigest()                         # 把最终指纹转成十六进制文字。


def prepare(out, train_stories, val_stories, provenance):  # 把两份故事转成可直接供训练和验证抽取的编号文件。
    out = Path(out)                              # 把输出位置转成方便操作的路径。
    out.mkdir(parents=True, exist_ok=False)      # 创建新目录，已有同名目录就报错。
    tok = ByteTokenizer()                        # 准备一个按字节编号的工具。
    seen = set()                                 # 建一张空的故事指纹名单。两份数据会共用它。
    manifest = {"tokenizer": "utf8-byte-v1+eos256", "vocab_size": tok.vocab_size,  # 开始填清单，记编号方式和词表大小。
                "provenance": provenance, "splits": {}}  # 接上数据来源，并预留训练和验证各自的信息。
    # 完整故事精确去重；val 中与 train 重复的故事去掉。不声称近重复已排除。
    for name, stories in (("train", train_stories), ("val", val_stories)):  # 先处理 train，再处理 val，两边共用刚才那张名单。
        ids, kept, dropped = [], 0, 0            # 每份数据分别从空的编号列表和零计数开始。
        for story in stories:                    # 一篇一篇处理当前这份数据里的故事。
            story = story.strip()                # 先去掉故事首尾的空白。
            digest = hashlib.sha256(story.encode("utf-8")).hexdigest()  # 把整篇文字编成 UTF-8 字节后算指纹，方便和名单比较。
            if not story or digest in seen:      # 空故事或已有同样指纹的故事，都不再收下。
                dropped += 1                     # 把空白或重复故事计数加一。
                continue                         # 直接处理下一篇，跳过下面的编码步骤。
            seen.add(digest)                     # 把这篇新故事的指纹加入名单。
            kept += 1                            # 保留篇数加一。
            ids.extend(tok.encode(story, eos=True))  # ★ 把整篇故事编号并加 EOS，再把这些编号逐个接到列表后面。
        if len(ids) < 1024:                      # 检查这一份数据是否至少有 1024 个编号。
            raise ValueError(f"{name} 至少需要 1024 个 byte tokens，当前 {len(ids)}")  # 编号不足就报错，提示是训练或验证的哪份文件。
        dest = out / f"{name}.bin"               # 确定该写 train.bin 还是 val.bin。
        np.asarray(ids, dtype="<u2").tofile(dest)  # 用 16 位整数存编号，因为 8 位放不下 EOS 的 256。
        manifest["splits"][name] = {"tokens": len(ids), "stories": kept,  # 在清单里记录编号数和保留的故事数。
                                     "duplicates_or_empty_removed": dropped,  # 再记去掉多少篇空白或重复故事。
                                     "sha256": sha256(dest)}  # 再记刚写好的编号文件的指纹。
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")  # 把整份来源及数据清单存进 manifest.json。
    print(json.dumps(manifest, indent=2, ensure_ascii=False))  # 把清单也打印出来，方便当场查看。


def download_prefix(filename, cap):              # 只下载这个文件开头的一段，cap 表示最多多少字节。
    """仅下载固定版本前 cap bytes；超时/服务器不支持小范围时直接报错。"""
    url = f"{DATASET}/resolve/{REVISION}/{filename}"  # 拼出指定版本、指定文件的下载地址。
    with tempfile.TemporaryDirectory() as tmp:   # 建临时目录，用完自动清理。
        path = Path(tmp) / filename              # 确定下载文件要存在哪里。
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",  # 调用 curl，自动跟随跳转，遇到错误会提示。
                        "--max-time", "60", "--range", f"0-{cap-1}",  # 限时 60 秒，取第 0 到第 cap−1 个字节。
                        "--max-filesize", str(cap), url, "-o", str(path)], check=True)  # 限制文件大小，下载失败就停止。
        raw = path.read_bytes()                  # 把下载结果读成原始字节。
    # 仅保留已完整结束的故事；最后半个故事（包括截断 UTF-8）丢弃。
    parts = raw.split(b"<|endoftext|>")          # 按原始故事结束标记分段。
    if len(parts) < 2:                           # 没有遇到任何结束标记吗？
        raise ValueError("下载前缀没有完整故事")           # 没有完整故事就停止。
    return [part.decode("utf-8") for part in parts[:-1]], {  # 丢掉最后可能不完整的片段，只解码完整故事。
        "url": url, "downloaded_bytes": len(raw), "prefix_sha256": hashlib.sha256(raw).hexdigest()}  # 一并返回网址、下载量和原始内容的指纹。


class TokenData:                                 # 读取已经编号的故事，负责给模型抽题。
    def __init__(self, folder, context):         # 从哪个目录取数据，每段输入要多少格。
        folder = Path(folder)                    # 把目录名变成路径对象。
        self.manifest = json.loads((folder / "manifest.json").read_text())  # 读准备阶段生成的数据清单。
        self.context = context                   # 记住每段输入的长度。
        self.streams = {}                        # 准备分别存放训练和验证两串编号。
        for split in ("train", "val"):           # 先读训练集，再读验证集。
            path = folder / f"{split}.bin"       # 找到对应的二进制编号文件。
            expected = self.manifest["splits"][split]  # 从清单里取出该文件应有的记录。
            if sha256(path) != expected["sha256"]:  # 比较实际指纹和登记的指纹。
                raise ValueError(f"{split} 数据哈希不匹配")  # 内容变过就停止。
            stream = np.memmap(path, dtype="<u2", mode="r")  # 只读映射磁盘数据，需要哪段就读哪段。
            if len(stream) != expected["tokens"] or len(stream) <= context:  # 核对长度，还要至少够取一段输入和最后一个答案。
                raise ValueError(f"{split} 数据长度错误或小于 context+1")  # 长度不合要求就停止。
            if int(stream.max()) >= ByteTokenizer.vocab_size:  # 合法编号是 0 到 256，最大值不能达到 257。
                raise ValueError("token id 超出词表")  # 遇到词表以外的编号就停止。
            self.streams[split] = stream         # 把核对好的这一串按 train 或 val 存好。

    def batch(self, split, batch_size, rng, device):  # 从指定的数据集抽一小批样本，并配上向后错一格的答案。
        stream = self.streams[split]             # 根据传进来的 split，取 train 编号流或 val 编号流。
        length = self.context + 1                # 128 格输入，还要给最后一格留个答案
        choices = len(stream) - length + 1       # 起点不能太靠后
        starts = torch.randint(choices, (batch_size,), generator=rng)

        rows = []
        for start in starts.tolist():            # 起点随机，起点后面的顺序不打乱
            end = start + length
            rows.append(stream[start:end])       # 一段连续的 129 格

        windows = np.stack(rows)                 # 把四段排成四行
        windows = windows.astype(np.int64)       # 让编号使用 PyTorch 所需的整数类型
        inputs = windows[:, :-1]                 # 去掉最后一格，例如 c a t
        answers = windows[:, 1:]                 # 去掉第一格，例如 a t EOS

        x = torch.from_numpy(inputs.copy())      # 输入表交给 PyTorch
        y = torch.from_numpy(answers.copy())     # 答案表交给 PyTorch
        x = x.to(device)                         # 放到模型所在的设备
        y = y.to(device)
        return x, y                              # 把一批输入 x 和正确答案 y 一起交回去。


def main():                                      # 准备数据的入口，下载故事或做离线小测试。
    p = argparse.ArgumentParser(description=__doc__)  # 准备接收命令行选项。
    p.add_argument("--out", required=True)       # 必须指定新的输出目录。
    p.add_argument("--source", choices=["tinystories", "fixture"], default="fixture")  # 可选真实故事或离线示例，默认是离线示例。
    p.add_argument("--train-bytes", type=int, default=2*1024*1024)  # 训练文件默认最多取开头 2 MiB。
    p.add_argument("--val-bytes", type=int, default=512*1024)  # 验证文件默认最多取开头 512 KiB。
    args = p.parse_args()                        # 把选项值收进 args，没有填写的沿用默认值。
    if Path(args.out).exists():                  # 检查目标目录是否已经存在。
        p.error("输出目录已存在；保留原数据，请指定新目录")          # 保留原来的数据，不覆盖。
    if args.source == "tinystories":             # 选了 TinyStories 才进入下载流程。
        if not 16384 <= args.train_bytes <= 64*1024*1024 or not 16384 <= args.val_bytes <= 8*1024*1024:  # 检查两份文件的下载量都在允许范围内。
            p.error("本脚本小子集预算：train 16KiB–64MiB，val 16KiB–8MiB")  # 超出限制就说明范围并退出。
        train, tr = download_prefix("TinyStories-train.txt", args.train_bytes)  # train 放训练故事，tr 放这次下载的记录。
        val, va = download_prefix("TinyStories-valid.txt", args.val_bytes)  # val 放验证故事，va 放验证文件的下载记录。
        provenance = {"source": "TinyStories-prefix-subset", "revision": REVISION,  # 记录数据集名称和版本。
                      "license": "CDLA-Sharing-1.0", "license_url": LICENSE,  # 记录许可协议和链接。
                      "train": tr, "val": va,    # 分别保存两次下载的记录。
                      "changes": "prefix only; incomplete trailing story dropped; exact dedup; UTF-8 bytes + EOS"}  # 注明截取、去重和编码的处理方法。
    else:                                        # 没选真实故事时，用下面的小样本测试流程。
        # 自建测试夹具，仅用于离线连通性测试，不充当预训练语料或能力证据。
        train = [f"Story {i}: Mia found a {item} in the garden. She called her friend Ben. "  # 拼一篇 Mia 在花园找到物品的故事。
                 f"They put the {item} beside the tree and went home before dinner. "  # 继续写物品放到树旁的情节。
                 "The sun was warm, the wind was soft, and the children felt happy."  # 补全这篇练习故事的结尾。
                 for i, item in enumerate(["ball", "cup", "hat", "book", "key", "box", "kite", "toy"])]  # 替换物品名，构造八篇训练示例。
        val = [f"New tale {i}: Tom saw a {item} near the lake. He asked Anna to help. "  # 验证示例换成 Tom 在湖边的故事。
               f"Anna picked up the {item} and smiled. They walked to the little house. "  # 补上 Anna 捡起物品的情节。
               "After lunch they told a story and played until the stars came out."  # 补全验证故事的结尾。
               for i, item in enumerate(["shell", "leaf", "stone", "boat", "flower", "bell"])]  # 用六种物品得到六篇验证示例。
        provenance = {"source": "assistant-authored-offline-fixture", "purpose": "plumbing test only"}  # 注明仅供测试，不能当作真实预训练数据。
    prepare(args.out, train, val, provenance)    # 把两份故事交给第 25 行的函数去重、编号、保存。


if __name__ == "__main__":                       # 直接运行这份文件时，才启动下面的入口。
    main()                                       # 开始执行上面定义的主流程。
