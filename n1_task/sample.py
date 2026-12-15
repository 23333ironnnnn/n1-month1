import argparse                                  # 读入模型存档和故事开头等选项。
import torch                                     # 导入 PyTorch，读取权重并处理张量。
from model import GPT, ModelConfig, generate     # 拿来模型结构、配置和续写函数。
from tokenizer import ByteTokenizer              # 用同一套编号规则读写故事。
from train import device_for                     # 沿用训练脚本的设备选择方法。


def main():                                      # 这个入口用已练好的模型续写，不启动训练。
    p = argparse.ArgumentParser(description="从本项目的可信本地 checkpoint 生成文本")  # 准备读取命令行参数。
    p.add_argument("checkpoint")                 # 指定要加载的 checkpoint 路径。
    p.add_argument("--prompt", default="Once upon a time")  # 指定开头文字。没填就用 Once upon a time。
    p.add_argument("--tokens", type=int, default=100)  # 最多生成多少个新编号，默认 100。
    p.add_argument("--temperature", type=float, default=0.8)  # 控制抽样的温度，默认 0.8。
    p.add_argument("--top-k", type=int, default=40)  # 默认只在分数最高的约 40 个候选里抽样。
    p.add_argument("--seed", type=int, default=123)  # 为生成抽样设固定种子，让同样的生成操作可重现。
    p.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")  # 指定续写时使用的计算设备。
    args = p.parse_args()                        # 读取这次实际填写的参数。
    if not args.prompt:                          # 检查开头是不是空的。
        p.error("prompt 不能为空")                   # 开头为空就报错，因为需要已有文字来预测下一格。
    device = device_for(args.device)             # 根据指定设置选择 CPU 或 Mac GPU。
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)  # 读取本地存档，先把里面的张量放到 CPU。
    model = GPT(ModelConfig(**ckpt["config"]["model"]))  # 用存档里的结构配置建出同样形状的 GPT。
    model.load_state_dict(ckpt["model"])         # 装入练出来的模型权重。
    model.to(device)                             # 把模型移到选好的设备。
    ids = torch.tensor([ByteTokenizer().encode(args.prompt)], device=device)  # 把开头编成编号，外面套一层批次，再送到同一个设备。
    result = generate(model, ids, args.tokens, temperature=args.temperature, top_k=args.top_k, seed=args.seed)  # 把输入和抽样选项交给生成函数续写。
    print(ByteTokenizer().decode(result[0].tolist()))  # 把开头和续写结果都从编号转回文字，打印出来。


if __name__ == "__main__":                       # 直接运行这份文件时，才启动下面的入口。
    main()                                       # 开始执行上面定义的主流程。
