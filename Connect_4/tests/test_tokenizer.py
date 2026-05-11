import unittest
from importlib.util import find_spec

from game import Connect4Board, PLAYER_ONE

TORCH_AVAILABLE = find_spec("torch") is not None


class TestTokenizer(unittest.TestCase):
    @unittest.skipUnless(TORCH_AVAILABLE, "torch is not installed in this environment")
    def test_board_roundtrip(self):
        from tokenizer import BoardTokenizer

        tokenizer = BoardTokenizer()
        board = Connect4Board.new()
        board.drop_piece(3, PLAYER_ONE)
        tokens = tokenizer.board_to_tokens(board)
        decoded = tokenizer.tokens_to_board(tokens)
        self.assertTrue((decoded.grid == board.grid).all())

    @unittest.skipUnless(TORCH_AVAILABLE, "torch is not installed in this environment")
    def test_context_encoding(self):
        from tokenizer import BoardTokenizer

        tokenizer = BoardTokenizer()
        board = Connect4Board.new()
        encoded = tokenizer.encode_context([board], [0], context_len=16)
        self.assertEqual(encoded.board_tokens.shape, (16, 42))
        self.assertEqual(encoded.action_tokens.shape, (16,))
        self.assertEqual(encoded.step_mask.shape, (16,))


if __name__ == "__main__":
    unittest.main()
