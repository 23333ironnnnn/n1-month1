"""最小 byte tokenizer：完全可逆、无未知词、不需要拟合验证集。不是 BPE。"""
class ByteTokenizer:
    vocab_size = 257
    eos_id = 256

    def encode(self, text, *, eos=False):
        ids = list(text.encode("utf-8"))
        return ids + [self.eos_id] if eos else ids

    def decode(self, ids):
        # 随机 byte 生成可能不是有效 UTF-8；展示时用替代符，合法文本 roundtrip 精确。
        return bytes(int(i) for i in ids if int(i) != self.eos_id).decode("utf-8", errors="replace")
