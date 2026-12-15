"""可审查的 decoder-only GPT。B=batch, T=context, C=width, H=heads, D=C/H。"""
from dataclasses import dataclass                # 导入自动生成配置初始化方法的工具。
import math                                      # 后面用 sqrt 求平方根。
import torch                                     # 导入 PyTorch，负责张量计算。
from torch import nn                             # 使用 PyTorch 提供的网络层。
from torch.nn import functional as F             # 用简称 F 调用 GELU 等函数。


@dataclass                                       # 自动为下面的配置生成初始化方法。
class ModelConfig:                               # 把模型结构和实验开关放在一处。
    vocab_size: int = 257                        # 每个位置给 257 个候选编号打分。
    context: int = 128                           # 一次最多看 128 个位置。
    width: int = 384                             # 每个位置用 384 个数表示。
    heads: int = 6                               # 同时用 6 个注意力头，每头 64 维。
    layers: int = 6                              # 依次经过 6 层 Transformer。
    expansion: int = 4                           # MLP 中间层宽度为 384 × 4 = 1536。
    residual: bool = True                        # 默认加回输入，关掉它就是去残差。
    norm: bool = True                            # 默认开启 LayerNorm。
    position: bool = True                        # 默认给每个位置加上位置向量。

    def __post_init__(self):                     # 配置填好后自动检查。
        if self.heads <= 0 or self.width <= 0 or self.width % self.heads:  # 头数和宽度都要为正，宽度还要能均分给各头。
            raise ValueError("heads 必须 > 0，且 width 必须能被 heads 整除")  # 不能均分时提示错误，避免拆头失败。
        if min(self.context, self.layers, self.expansion, self.vocab_size) <= 0:  # 检查上下文、层数、扩展倍数和词表大小。
            raise ValueError("context/layers/expansion/vocab_size 必须为正")  # 只要有一项不大于零就停止。


class LayerNorm(nn.Module):                      # 定义 LayerNorm。它让每个位置自己的向量数值更好控制。
    """对每个 token 的最后一维归一化；总体方差（除以 C），不是样本方差。"""
    def __init__(self, width, enabled=True, eps=1e-5):  # 接收向量宽度、是否启用、以及防止除零的小常数。
        super().__init__()                       # 先初始化 PyTorch 的父类，之后才能登记可训练参数。
        self.weight = nn.Parameter(torch.ones(width))  # 给向量的每个维度一个可学习的缩放值，初始都是 1。
        self.bias = nn.Parameter(torch.zeros(width))  # 给向量的每个维度一个可学习的偏移值，初始都是 0。
        self.eps, self.enabled = eps, enabled    # 把防止除零的小常数和归一化开关记下来。

    def forward(self, x):                        # 输入每个位置的向量，计算归一化结果。
        if not self.enabled:                     # 消融实验把归一化关掉时，就执行下面一行。
            return x                             # 原样返回向量，后面的归一化都跳过。
        mean = x.mean(dim=-1, keepdim=True)      # 独立计算每个 token 自己那一排数字的平均值。
        variance = ((x - mean) ** 2).mean(dim=-1, keepdim=True)  # 先减掉平均值，再平方取平均，得到每个 token 自己的方差。
        return (x - mean) * torch.rsqrt(variance + self.eps) * self.weight + self.bias  # 每一维先减均值、除以标准差，再用可学习的缩放和偏移调出需要的范围。


class CausalAttention(nn.Module):                # 定义只能看当前和过去位置的多头注意力。
    def __init__(self, cfg):                     # 按配置准备注意力需要的各层。
        super().__init__()                       # 先让 PyTorch 准备好登记参数。
        self.heads = cfg.heads                   # 记下要拆成几个头。
        self.q_proj = nn.Linear(cfg.width, cfg.width)  # 建立 Q 投影，表示当前位置想找什么。
        self.k_proj = nn.Linear(cfg.width, cfg.width)  # 建立 K 投影，供 Q 匹配。
        self.v_proj = nn.Linear(cfg.width, cfg.width)  # 建立 V 投影，提供要取回的信息。
        self.out_proj = nn.Linear(cfg.width, cfg.width)  # 把拼回的六个头的信息做一次线性组合。
        self.register_buffer("future", torch.ones(cfg.context, cfg.context,  # 准备一张位置表，随模型移动，但不参与学习。
                                                  dtype=torch.bool).triu(1), persistent=False)  # 只标记右上角的未来格子，存档时不用保存这张表。

    def forward(self, x, *, causal=True):        # 输入一批向量，算自注意力。默认开启因果遮罩。
        B, T, C = x.shape                        # 拿到批大小 B、序列长度 T、每个位置的宽度 C。
        H, D = self.heads, C // self.heads       # 384 ÷ 6 = 64，每个头分到 64 维。
        # 每个投影独立可见；[B,T,C] -> [B,H,T,D]
        q = self.q_proj(x).reshape(B, T, H, D).transpose(1, 2)  # 算 Q 并拆头。默认 [4,128,384] 变 [4,6,128,64]。
        k = self.k_proj(x).reshape(B, T, H, D).transpose(1, 2)  # 算 K，按同样的方式拆成六个头。
        v = self.v_proj(x).reshape(B, T, H, D).transpose(1, 2)  # 算 V，每个头各自提供 64 维内容。
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(D)  # ★ Q 和 K 点积后除以 √64，得到 [4,6,128,128]。
        if causal:                               # 默认挡住未来，关闭后可做偷看检查。
            scores = scores.masked_fill(self.future[:T, :T], float("-inf"))  # ★ 把未来格子设为负无穷，下一行给它们的权重就是 0。
        weights = scores.softmax(dim=-1)         # 逐行把分数转成权重，每行加起来等于 1。
        combined = (weights @ v).transpose(1, 2).contiguous().reshape(B, T, C)  # 按权重混合 V，再拼回 [4,128,384]。
        return self.out_proj(combined)           # 做一次输出投影，把注意力结果交回去。


class MLP(nn.Module):                            # 定义 GPT 每层的 MLP，单独处理每个位置的向量。
    def __init__(self, cfg):                     # 接收模型配置。
        super().__init__()                       # 先初始化 PyTorch 的父类。
        self.up = nn.Linear(cfg.width, cfg.expansion * cfg.width)  # 建第一层 Linear。原版把 384 个数扩到 1536 个。
        self.down = nn.Linear(cfg.expansion * cfg.width, cfg.width)  # 建第二层 Linear。把 1536 个数压回 384 个。

    def forward(self, x):                        # 让一批向量通过这个 MLP。
        return self.down(F.gelu(self.up(x)))     # ★ 先扩维，用 GELU 加入非线性，再回到 384 维。


class Block(nn.Module):                          # 一层 Transformer 包含注意力和 MLP。
    def __init__(self, cfg):                     # 按模型设置准备这一层。
        super().__init__()                       # 初始化 PyTorch 模块。
        self.norm1 = LayerNorm(cfg.width, cfg.norm)  # 在进入注意力之前归一化。
        self.attention = CausalAttention(cfg)    # 准备让每个位置从可见位置取信息。
        self.norm2 = LayerNorm(cfg.width, cfg.norm)  # 在进入 MLP 之前再归一化一次。
        self.mlp = MLP(cfg)                      # 准备逐位置加工信息的 MLP。
        self.residual = cfg.residual             # 记住本次实验是否保留残差。

    def forward(self, x):                        # 让当前的向量通过一个 Transformer 层。
        update = self.attention(self.norm1(x))   # 先归一化，再算注意力的输出。
        x = x + update if self.residual else update  # 残差开着就把注意力结果加回输入。关着就直接用注意力结果。
        update = self.mlp(self.norm2(x))         # 再归一化一次，把结果交给两层 MLP。
        return x + update if self.residual else update  # 残差开着就把 MLP 结果加回去。关着就直接返回 MLP 的输出。


class GPT(nn.Module):                            # 把嵌入、六个 Block 和输出层组成 GPT。
    def __init__(self, cfg):                     # 读入模型结构配置。
        super().__init__()                       # 初始化 PyTorch 模块。
        self.cfg = cfg                           # 保存配置，生成时要用到上下文长度。
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.width)  # 建立 257 × 384 的编号向量表。
        self.position_embedding = nn.Embedding(cfg.context, cfg.width)  # 建立 128 × 384 的位置向量表。
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])  # 建立六个独立的 Block，每层有自己的参数。
        self.final_norm = LayerNorm(cfg.width, cfg.norm)  # 最后一个 Block 之后再归一化。
        self.lm_head = nn.Linear(cfg.width, cfg.vocab_size, bias=False)  # 把每个位置的 384 个数变成 257 个候选分数。
        # 权重不共享，便于单独审查 embedding 与 LM head；各消融保持相同参数初始化。
        self.apply(self._init)                   # 对模型中各个子模块执行下面的初始化。

    @staticmethod                                # 静态方法不需要传入模型自身。
    def _init(module):                           # 逐个处理传来的模块。
        if isinstance(module, (nn.Linear, nn.Embedding)):  # 找到线性层或嵌入表。
            nn.init.normal_(module.weight, mean=0.0, std=0.02)  # 给权重随机赋初值。
            if isinstance(module, nn.Linear) and module.bias is not None:  # 如果线性层有偏置，单独处理它。
                nn.init.zeros_(module.bias)      # 把偏置初始化为 0。

    def forward(self, ids):                      # 输入编号，让模型给每个位置的下一个编号打分。
        if ids.ndim != 2 or not 0 < ids.shape[1] <= self.cfg.context:  # 检查输入是不是批大小乘序列长度，而且没有超过模型能读的长度。
            raise ValueError("输入必须为 [B,T]，且 0 < T <= context")  # 形状或长度不合要求，就报错停下。
        positions = torch.arange(ids.shape[1], device=ids.device)  # 从 0 开始为这一排的位置编号。
        x = self.token_embedding(ids)            # 按编号查表，[4,128] 变为 [4,128,384]。
        if self.cfg.position:                    # 如果模型设置开启了位置嵌入，就执行下一行。
            x = x + self.position_embedding(positions)  # ★ 把“它是什么”和“它在第几格”对应的两个向量相加。
        for block in self.blocks:                # 依照模型里的顺序，一层一层执行。
            x = block(x)                         # 把上一层的输出交给下一层。
        return self.lm_head(self.final_norm(x))  # ★ 归一化后投影为 [4,128,257]，现在是分数，还不是概率。


def cross_entropy(logits, targets):              # 输入模型的分数和每个位置的正确编号，算交叉熵。
    """稳定的 CE：logsumexp 减正确答案的 logit，平均所有 B*T 位置。"""
    correct = logits.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)  # 从每个位置的所有候选里，把正确编号对应的分数拿出来。
    return (torch.logsumexp(logits, dim=-1) - correct).mean()  # ★ 相当于对正确答案的概率取负对数，再对所有位置取平均。


@torch.no_grad()                                 # 生成时不记录反传所需的计算。
def generate(model, ids, max_new_tokens, *, temperature=0.8, top_k=40, seed=123):  # 给定 GPT 和开头，最多续写指定数量的编号。
    if temperature <= 0 or top_k <= 0 or max_new_tokens < 0:  # 检查温度和候选数为正，生成步数不为负。
        raise ValueError("temperature/top_k 必须 > 0，max_new_tokens 必须 >= 0")  # 任一项设置无效就报错。
    was_training = model.training                # 记住模型原来处于什么模式。
    model.eval()                                 # 临时切换到评估模式。
    # 在 CPU 上采样，独立 RNG，避免生成改变训练批次的随机流。
    rng = torch.Generator(device="cpu").manual_seed(seed)  # 在 CPU 上为本次抽样建立固定随机种子的工具。
    try:                                         # 执行续写，完成或失败时都恢复原来的模式。
        for _ in range(max_new_tokens):          # 重复指定次数，每次选一个新的编号。
            recent = ids[:, -model.cfg.context:]  # 最多看最近 128 格
            scores = model(recent)                # 每个位置都有一份预测
            logits = scores[:, -1].float().cpu()  # 续写只需要最后一格
            logits = logits / temperature         # 调整抽样概率的集中程度

            vocab_size = logits.shape[-1]         # 一共有多少个候选
            k = min(top_k, vocab_size)            # 最多取全部候选
            top_scores = logits.topk(k, dim=-1).values  # 从高到低取前 k 名
            cutoff = top_scores[:, -1:]           # 第 k 名的分数就是分数线
            below = logits < cutoff               # 并列压线的候选也保留
            logits = logits.masked_fill(below, float("-inf"))

            probabilities = logits.softmax(dim=-1)  # 线以下的概率变为 0
            next_id = torch.multinomial(probabilities, 1, generator=rng)
            next_id = next_id.to(ids.device)        # 把抽到的编号放回原设备
            ids = torch.cat((ids, next_id), dim=1)  # 追加到末尾，接着猜下一格
        return ids                               # 交回开头和新写出来的整串编号。
    finally:                                     # 正常结束或出错都会走下面这一行。
        model.train(was_training)                # 恢复模型原来的训练或评估模式。
