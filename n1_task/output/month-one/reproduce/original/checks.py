"""助手实现验证，不是学习者的独立 Foundation Gate。"""
import unittest
import torch
from torch.nn import functional as F
from model import CausalAttention, GPT, LayerNorm, ModelConfig, cross_entropy, generate
from tokenizer import ByteTokenizer


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        torch.set_num_threads(2)

    def test_heads_rejected(self):
        for width, heads in ((6, 4), (8, 0), (8, -2)):
            with self.assertRaises(ValueError):
                ModelConfig(width=width, heads=heads)

    def test_byte_roundtrip(self):
        tok = ByteTokenizer()
        text = "小猫🐱 likes fish.\n"
        self.assertEqual(tok.decode(tok.encode(text, eos=True)), text)
        self.assertEqual(tok.vocab_size, 257)

    def test_norm_and_ce_against_primitives(self):
        x = torch.randn(2, 4, 8, requires_grad=True)
        norm = LayerNorm(8)
        actual = norm(x)
        expected = F.layer_norm(x, (8,), norm.weight, norm.bias, norm.eps)
        torch.testing.assert_close(actual, expected)
        targets = torch.randint(8, (2, 4))
        a = cross_entropy(x, targets)
        b = F.cross_entropy(x.flatten(0, 1), targets.flatten())
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(torch.autograd.grad(a, x)[0], torch.autograd.grad(b, x)[0])

    def test_causal_and_positive_leak_control(self):
        cfg = ModelConfig(width=16, heads=4, layers=2, context=8)
        attn = CausalAttention(cfg)
        x = torch.randn(2, 8, 16)
        changed = x.clone()
        changed[:, 4:] += torch.randn_like(changed[:, 4:]) * 5
        with torch.no_grad():
            causal_delta = (attn(x)[:, :4] - attn(changed)[:, :4]).abs().max().item()
            leaky_delta = (attn(x, causal=False)[:, :4] - attn(changed, causal=False)[:, :4]).abs().max().item()
        print(f"causal prefix delta={causal_delta:.8f}; unmasked delta={leaky_delta:.8f}")
        self.assertLessEqual(causal_delta, 1e-7)
        self.assertGreater(leaky_delta, 1e-4)
        model = GPT(cfg).eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 8))
        changed_ids = ids.clone()
        changed_ids[:, 4:] = (changed_ids[:, 4:] + 1) % cfg.vocab_size
        torch.testing.assert_close(model(ids)[:, :4], model(changed_ids)[:, :4], rtol=0, atol=1e-7)

    def test_qkv_gradients_and_loss_decrease(self):
        model = GPT(ModelConfig(width=24, heads=3, layers=2, context=8))
        # 固定小批次过拟合验证：只验证优化链路，不验证泛化能力。
        ids = torch.tensor([[65, 66, 67, 65, 66, 67, 65, 66]])
        target = torch.tensor([[66, 67, 65, 66, 67, 65, 66, 67]])
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        initial = cross_entropy(model(ids), target).item()
        for _ in range(15):
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(model(ids), target)
            loss.backward()
            for block in model.blocks:
                for proj in (block.attention.q_proj, block.attention.k_proj, block.attention.v_proj):
                    self.assertIsNotNone(proj.weight.grad)
                    self.assertTrue(torch.isfinite(proj.weight.grad).all())
                    self.assertGreater(proj.weight.grad.abs().sum().item(), 0)
            opt.step()
        final = cross_entropy(model(ids), target).item()
        print(f"micro overfit loss {initial:.4f} -> {final:.4f}")
        self.assertLess(final, initial * 0.5)

    def test_generation_and_ablation_initial_states(self):
        state = None
        for change in ({}, {"residual": False}, {"norm": False}, {"position": False}):
            torch.manual_seed(99)
            model = GPT(ModelConfig(width=16, heads=4, layers=2, context=8, **change))
            if state is None:
                state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, state[key], rtol=0, atol=0)
            ids = torch.tensor([[65, 66]])
            a = generate(model, ids, 10, seed=3)
            b = generate(model, ids, 10, seed=3)
            self.assertEqual(a.shape, (1, 12))  # 超过 context，验证滑动窗口路径
            torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
