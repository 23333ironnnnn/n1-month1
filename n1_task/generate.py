"""不带参数时，加载基线权重，按原记录续写 80 个编号。"""
import argparse
from pathlib import Path
import torch
from config import WEIGHTS
from model import GPT, ModelConfig, generate
from tokenizer import ByteTokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if not args.prompt:
        parser.error("开头不能为空")
    torch.set_num_threads(4)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = ModelConfig(**saved["config"]["model"])  # 先读出当时的模型结构
    model = GPT(config)
    model.load_state_dict(saved["model"])             # 载入训练好的权重
    model.eval()
    tokenizer = ByteTokenizer()
    ids = torch.tensor([tokenizer.encode(args.prompt)])
    result = generate(model, ids, args.tokens,
                      temperature=args.temperature, seed=args.seed)
    print(tokenizer.decode(result[0].tolist()))       # 开头和续写一起读回文字

if __name__ == "__main__":
    main()
