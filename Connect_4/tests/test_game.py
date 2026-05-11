import unittest

from game import Connect4Board, Connect4Game, PLAYER_ONE, PLAYER_TWO


class TestGameRules(unittest.TestCase):
    def test_legal_move_and_stack(self):
        board = Connect4Board.new()
        board.drop_piece(0, PLAYER_ONE)
        board.drop_piece(0, PLAYER_TWO)
        self.assertEqual(board.grid[5, 0], PLAYER_ONE)
        self.assertEqual(board.grid[4, 0], PLAYER_TWO)

    def test_horizontal_win(self):
        board = Connect4Board.new()
        for col in range(4):
            board.drop_piece(col, PLAYER_ONE)
        self.assertEqual(board.winner(), PLAYER_ONE)

    def test_vertical_win(self):
        board = Connect4Board.new()
        for _ in range(4):
            board.drop_piece(0, PLAYER_TWO)
        self.assertEqual(board.winner(), PLAYER_TWO)

    def test_game_completion(self):
        game = Connect4Game()
        self.assertFalse(game.is_done())


if __name__ == "__main__":
    unittest.main()
