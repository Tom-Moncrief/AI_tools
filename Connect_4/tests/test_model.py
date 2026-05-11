import unittest
from importlib.util import find_spec

TORCH_AVAILABLE = find_spec("torch") is not None


class TestModelForward(unittest.TestCase):
    @unittest.skipUnless(TORCH_AVAILABLE, "torch is not installed in this environment")
    def test_forward_shapes(self):
        import torch

        from config import ModelConfig
        from model import TransformerWorldModel

        model = TransformerWorldModel(ModelConfig(context_len=4, future_steps=3, d_model=64, n_layers=2, n_heads=4))
        board_tokens = torch.zeros((2, 4, 42), dtype=torch.long)
        action_tokens = torch.zeros((2, 4), dtype=torch.long)
        step_mask = torch.ones((2, 4), dtype=torch.bool)
        out = model(board_tokens, action_tokens, step_mask=step_mask)
        self.assertEqual(tuple(out.next_board_logits.shape), (2, 42, 3))
        self.assertEqual(tuple(out.policy_logits.shape), (2, 7))
        self.assertEqual(tuple(out.future_board_logits.shape), (2, 3, 42, 3))
        self.assertEqual(tuple(out.value.shape), (2,))


if __name__ == "__main__":
    unittest.main()
