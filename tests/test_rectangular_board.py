"""Aceptación del motor rectangular sin alterar el juego cuadrado."""

import unittest
import json
from pathlib import Path

from adaptive_game import BoardSpec, Minesweeper
from board_rules import game_for_layout, game_for_seed, all_layouts
from rl_agent import Belief


class RectangularBoardTest(unittest.TestCase):
  def test_dimensions_neighbors_and_validation(self):
    spec = BoardSpec.parse("4x7-5")
    game = Minesweeper.from_spec(spec, seed=1)
    self.assertEqual(spec.board_id, "4x7-5")
    self.assertEqual((game.rows, game.cols), (4, 7))
    self.assertEqual(len(game.neighbors((0, 0))), 3)
    self.assertEqual((len(game.visible_board()), len(game.visible_board()[0])), (4, 7))
    with self.assertRaises(ValueError):
      _ = game.size
    for invalid in ("3x7-5", "4x7-8", "4x7", "13x4-2"):
      with self.subTest(invalid=invalid), self.assertRaises(ValueError):
        BoardSpec.parse(invalid)
    for valid in ("4x4-1", "4x4-4", "12x12-36", " 4X7-5 "):
      self.assertIsInstance(BoardSpec.parse(valid), BoardSpec)
    for invalid in ("4x4-5", "12x12-37", "٤x٧-٥"):
      with self.assertRaises(ValueError):
        BoardSpec.parse(invalid)
    self.assertEqual(Minesweeper(5, 3).size, 5)
    with self.assertRaises(ValueError):
      Minesweeper(4, 8, safe_start=True, cols=4)

  def test_flood_victory_and_observation(self):
    game = Minesweeper.from_spec(BoardSpec(4, 7, 1), seed=0)
    game.mines = {(3, 6)}
    game.started = True
    game.reveal(0, 0)
    self.assertTrue(game.won)
    self.assertEqual(len(game.opened), 27)
    observation = game.observation()
    self.assertEqual((observation.rows, observation.cols, observation.mines), (4, 7, 1))
    self.assertEqual(observation.start, "cell")
    with self.assertRaises(TypeError):
      observation.opened[(0, 0)] = 9

  def test_loss_shows_mine_on_rectangular_board(self):
    game = Minesweeper.from_spec(BoardSpec(4, 7, 1))
    game.mines = {(0, 1)}
    game.started = True
    self.assertEqual(game.reveal(0, 1), "Había una mina.")
    self.assertEqual(game.visible_board()[0][1], "*")

  def test_first_click_on_preplaced_and_seeded_boards(self):
    self.assertEqual(game_for_layout(all_layouts()[0]).observation().first_click, (2, 2))
    self.assertEqual(game_for_seed(42).observation().first_click, (2, 2))

  def test_first_cell_only_and_belief_guard(self):
    self.assertTrue(Minesweeper.for_level(1).safe_start)
    game = Minesweeper(5, 3, seed=0)
    game.reveal(2, 2)
    self.assertNotIn((2, 2), game.mines)
    with self.assertRaises(ValueError):
      Belief(game)
    neighbor_set = set(game.neighbors((2, 2)))
    boards = []
    for seed in range(20):
      candidate = Minesweeper(5, 3, seed=seed)
      candidate.reveal(2, 2)
      boards.append(candidate)
    self.assertTrue(any(candidate.mines & neighbor_set for candidate in boards))

  def test_square_boards_match_original_sampling(self):
    # Trazas congeladas del motor base en el commit 2f14542.
    path = Path(__file__).parent / "fixtures/legacy_board_traces.json"
    fixture = json.loads(path.read_text())
    self.assertEqual(fixture["source_commit"], "2f14542")
    for case in fixture["cases"]:
      with self.subTest(size=case["size"], seed=case["seed"]):
        game = Minesweeper(case["size"], case["mines"], case["seed"])
        for index, state in enumerate(case["states"]):
          row, col = divmod(index, case["size"])
          self.assertEqual(game.reveal(row, col), state["message"])
          self.assertEqual(game.visible_board(), state["board"])
          self.assertEqual((game.won, game.finished),
                           (state["won"], state["finished"]))
        self.assertEqual(sorted(map(list, game.mines)), case["mine_cells"])
