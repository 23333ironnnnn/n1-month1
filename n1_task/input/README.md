# TinyStories 训练集与验证集

- [训练故事](tinystories/训练故事.txt) 共 2,316 篇，[验证故事](tinystories/验证故事.txt) 共 640 篇。这两份文本从训练用的 bin 按结束编号 256 解码，方便直接阅读。[来源和许可](tinystories/NOTICE.md)

TinyStories 只下载训练文件开头 2 MiB 和验证文件开头 512 KiB，丢弃末尾不完整的故事，去掉首尾空白，再按完整故事的 SHA-256 去重。两份数据的完整故事没有精确重复。相似改写仍可能存在。
