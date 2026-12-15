"""最小 byte tokenizer：完全可逆、无未知词、不需要拟合验证集。不是 BPE。"""
class ByteTokenizer:                             # 把文字变成字节编号，也能把编号读回文字。
    vocab_size = 257                             # 256 种普通字节加一个 EOS，共 257 个候选。
    eos_id = 256                                 # 256 是故事结束标记。空格的编号是 32。

    def encode(self, text, *, eos=False):        # eos 是可选开关，默认不加结束标记。
        ids = list(text.encode("utf-8"))         # ★ cat 按 UTF-8 得到 [99, 97, 116]。
        return ids + [self.eos_id] if eos else ids  # ★ eos=True 才在末尾追加 256，不判断文字是否为空。

    def decode(self, ids):                       # 把一串编号转回能读的文字。
        # 随机 byte 生成可能不是有效 UTF-8；展示时用替代符，合法文本 roundtrip 精确。
        return bytes(int(i) for i in ids if int(i) != self.eos_id).decode("utf-8", errors="replace")  # 去掉 EOS，按 UTF-8 解码，坏掉的字节用替代符显示。
