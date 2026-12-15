import argparse
import torch
from model import GPT, ModelConfig, generate
from tokenizer import ByteTokenizer
from train import device_for


def main():
    p = argparse.ArgumentParser(description="从本项目的可信本地 checkpoint 生成文本")
    p.add_argument("checkpoint")
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--tokens", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    args = p.parse_args()
    if not args.prompt:
        p.error("prompt 不能为空")
    device = device_for(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = GPT(ModelConfig(**ckpt["config"]["model"]))
    model.load_state_dict(ckpt["model"])
    model.to(device)
    ids = torch.tensor([ByteTokenizer().encode(args.prompt)], device=device)
    result = generate(model, ids, args.tokens, temperature=args.temperature, top_k=args.top_k, seed=args.seed)
    print(ByteTokenizer().decode(result[0].tolist()))


if __name__ == "__main__":
    main()
