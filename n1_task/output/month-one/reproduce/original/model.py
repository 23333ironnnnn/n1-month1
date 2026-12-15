"""可审查的 decoder-only GPT。B=batch, T=context, C=width, H=heads, D=C/H。"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 257  # UTF-8 的 256 个 byte + EOS
    context: int = 128
    width: int = 384
    heads: int = 6
    layers: int = 6
    expansion: int = 4
    residual: bool = True
    norm: bool = True
    position: bool = True

    def __post_init__(self):
        if self.heads <= 0 or self.width <= 0 or self.width % self.heads:
            raise ValueError("heads 必须 > 0，且 width 必须能被 heads 整除")
        if min(self.context, self.layers, self.expansion, self.vocab_size) <= 0:
            raise ValueError("context/layers/expansion/vocab_size 必须为正")


class LayerNorm(nn.Module):
    """对每个 token 的最后一维归一化；总体方差（除以 C），不是样本方差。"""
    def __init__(self, width, enabled=True, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))
        self.eps, self.enabled = eps, enabled

    def forward(self, x):
        if not self.enabled:
            return x
        mean = x.mean(dim=-1, keepdim=True)
        variance = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        return (x - mean) * torch.rsqrt(variance + self.eps) * self.weight + self.bias


class CausalAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.q_proj = nn.Linear(cfg.width, cfg.width)
        self.k_proj = nn.Linear(cfg.width, cfg.width)
        self.v_proj = nn.Linear(cfg.width, cfg.width)
        self.out_proj = nn.Linear(cfg.width, cfg.width)
        self.register_buffer("future", torch.ones(cfg.context, cfg.context,
                                                  dtype=torch.bool).triu(1), persistent=False)

    def forward(self, x, *, causal=True):
        B, T, C = x.shape
        H, D = self.heads, C // self.heads
        # 每个投影独立可见；[B,T,C] -> [B,H,T,D]
        q = self.q_proj(x).reshape(B, T, H, D).transpose(1, 2)
        k = self.k_proj(x).reshape(B, T, H, D).transpose(1, 2)
        v = self.v_proj(x).reshape(B, T, H, D).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(D)  # [B,H,T,T]
        if causal:
            scores = scores.masked_fill(self.future[:T, :T], float("-inf"))
        weights = scores.softmax(dim=-1)  # 每个 query 对所有允许的 key 分配权重
        combined = (weights @ v).transpose(1, 2).contiguous().reshape(B, T, C)
        return self.out_proj(combined)


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.up = nn.Linear(cfg.width, cfg.expansion * cfg.width)
        self.down = nn.Linear(cfg.expansion * cfg.width, cfg.width)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = LayerNorm(cfg.width, cfg.norm)
        self.attention = CausalAttention(cfg)
        self.norm2 = LayerNorm(cfg.width, cfg.norm)
        self.mlp = MLP(cfg)
        self.residual = cfg.residual

    def forward(self, x):
        update = self.attention(self.norm1(x))
        x = x + update if self.residual else update
        update = self.mlp(self.norm2(x))
        return x + update if self.residual else update


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.width)
        self.position_embedding = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        self.final_norm = LayerNorm(cfg.width, cfg.norm)
        self.lm_head = nn.Linear(cfg.width, cfg.vocab_size, bias=False)
        # 权重不共享，便于单独审查 embedding 与 LM head；各消融保持相同参数初始化。
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids):
        if ids.ndim != 2 or not 0 < ids.shape[1] <= self.cfg.context:
            raise ValueError("输入必须为 [B,T]，且 0 < T <= context")
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.token_embedding(ids)
        if self.cfg.position:
            x = x + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))  # [B,T,V]，未做 softmax 的 logits


def cross_entropy(logits, targets):
    """稳定的 CE：logsumexp 减正确答案的 logit，平均所有 B*T 位置。"""
    correct = logits.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return (torch.logsumexp(logits, dim=-1) - correct).mean()


@torch.no_grad()
def generate(model, ids, max_new_tokens, *, temperature=0.8, top_k=40, seed=123):
    if temperature <= 0 or top_k <= 0 or max_new_tokens < 0:
        raise ValueError("temperature/top_k 必须 > 0，max_new_tokens 必须 >= 0")
    was_training = model.training
    model.eval()
    # 在 CPU 上采样，独立 RNG，避免生成改变训练批次的随机流。
    rng = torch.Generator(device="cpu").manual_seed(seed)
    try:
        for _ in range(max_new_tokens):
            logits = model(ids[:, -model.cfg.context:])[:, -1].float().cpu() / temperature
            cutoff = logits.topk(min(top_k, logits.shape[-1]), dim=-1).values[:, -1:]
            logits = logits.masked_fill(logits < cutoff, float("-inf"))
            next_id = torch.multinomial(logits.softmax(-1), 1, generator=rng).to(ids.device)
            ids = torch.cat((ids, next_id), dim=1)
        return ids
    finally:
        model.train(was_training)
