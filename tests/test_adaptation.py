"""Umbrales y seguimiento anónimo de la dificultad del jugador."""

import unittest
import contextlib
import io
from random import Random
from unittest.mock import patch

import main
from adaptive_game import AdaptiveSession, BoardSpec, GameResult, Minesweeper


class AdaptationTest(unittest.TestCase):
  def test_approved_levels_and_reproducible_intermediate_sampling(self):
    self.assertEqual((Minesweeper.for_level(1).size,
                      Minesweeper.for_level(1).mine_count), (5, 3))
    hard = Minesweeper.for_level(3)
    self.assertEqual((hard.size, hard.mine_count), (10, 15))
    sizes = []
    for seed in range(10_000):
      game = Minesweeper.for_level(2, seed)
      expected = Random(f"intermedio-{seed}").choice(((6, 6), (8, 9)))
      self.assertEqual((game.size, game.mine_count), expected)
      self.assertEqual(game.random.getstate(), Random(seed).getstate())
      self.assertEqual(Minesweeper.for_level(2, seed).size, game.size)
      sizes.append(game.size)
    self.assertTrue(0.48 < sizes.count(6) / len(sizes) < 0.52)
    self.assertTrue(any(a == b for a, b in zip(sizes, sizes[1:])))

  def test_intermediate_without_seed_uses_independent_system_random(self):
    with patch("adaptive_game.Random", wraps=Random) as random:
      game = Minesweeper.for_level(2)
    self.assertIn((game.size, game.mine_count), ((6, 6), (8, 9)))
    self.assertEqual(random.call_count, 2)
    self.assertEqual(random.call_args_list[0].args, (None,))
    self.assertEqual(random.call_args_list[1].args, (None,))

  def test_zone_start_for_levels_and_custom_at_center_edge_and_corner(self):
    for level in (1, 2, 3, None):
      for seed in range(2000):
        for position in ("center", "edge", "corner"):
          game = (Minesweeper.from_spec(BoardSpec(4, 7, 5), seed, safe_start=True)
                  if level is None else Minesweeper.for_level(level, seed))
          first = {"center": (game.rows // 2, game.cols // 2),
                   "edge": (0, game.cols // 2), "corner": (0, 0)}[position]
          game.reveal(*first)
          protected = {first, *game.neighbors(first)}
          self.assertTrue(game.safe_start)
          self.assertFalse(protected & game.mines, (level, seed, position))
          self.assertEqual(game.number(first), 0)
          self.assertTrue(protected <= game.opened)

  def test_play_custom_requests_zone_start(self):
    spec = BoardSpec(4, 7, 5)
    with patch.object(Minesweeper, "from_spec", wraps=Minesweeper.from_spec) as create, \
         patch("builtins.input", return_value="salir"), \
         contextlib.redirect_stdout(io.StringIO()):
      main.run_game(AdaptiveSession(), 42, spec)
    create.assert_called_once_with(spec, 42, safe_start=True)

  def test_only_useful_hints_are_counted(self):
    game = Minesweeper.for_level(1, 42)
    game.hint()
    self.assertEqual(game.hints_used, 0)
    game.started = True
    game.mines = {(0, 0), (0, 1), (4, 4)}
    game.opened = {(1, 1)}
    self.assertIn("Revisa", game.hint())
    self.assertEqual(game.hints_used, 1)
    game.finished = True
    game.hint()
    self.assertEqual(game.hints_used, 1)

  def test_run_game_displays_received_board_and_level_name(self):
    for level, name in ((1, "Fácil"), (2, "Intermedio (sorteado)"), (3, "Difícil")):
      game = Minesweeper.for_level(level, 42)
      with patch("builtins.input", return_value="salir"), \
           contextlib.redirect_stdout(io.StringIO()) as output:
        main.run_game(AdaptiveSession(level=level), 42)
      self.assertIn(f"{name}: {game.rows}x{game.cols}, {game.mine_count} minas",
                    output.getvalue())

  def test_window_outcomes_and_bounds(self):
    cases = [
      (2, [True] * 4 + [False], 0, 3),
      (2, [True] + [False] * 4, 0, 1),
      (2, [True] * 3 + [False] * 2, 0, 2),
      (3, [True] * 5, 0, 3),
      (1, [False] * 5, 0, 1),
      (2, [True] * 5, 3, 1),
    ]
    for level, wins, hints, expected in cases:
      with self.subTest(level=level, wins=wins, hints=hints):
        session = AdaptiveSession(level=level)
        session.record_abandonment()
        self.assertEqual(session.abandoned, 1)
        self.assertEqual(session.history, [])
        for won in wins:
          message = session.record_result(GameResult(level, "5x5-3", won, hints, 1, 0.1))
        self.assertEqual(session.level, expected)
        self.assertEqual(len(session.results), 5)
        self.assertEqual(session.history, [])
        self.assertIn("siguiente nivel", message)

  def test_hint_threshold_boundary(self):
    for hints, expected in (([1] * 5, 2), ([1] * 4 + [2], 1)):
      session = AdaptiveSession()
      for count in hints:
        session.record(True, count)
      self.assertEqual(session.level, expected)

  def test_abandonment_does_not_complete_window(self):
    session = AdaptiveSession()
    for _ in range(4):
      session.record(True, 0)
    with patch("builtins.input", return_value="salir"):
      main.run_game(session, 1)
    self.assertEqual((session.level, len(session.history), session.abandoned), (1, 4, 1))
    session.record(True, 0)
    self.assertEqual(session.level, 2)

  def test_custom_practice_does_not_modify_adaptation(self):
    session = AdaptiveSession(level=2)
    session.record(True, 0)
    with patch("builtins.input", return_value="salir"):
      main.run_game(session, 1, BoardSpec(4, 7, 5))
    self.assertEqual((session.level, session.history, session.results, session.abandoned),
                     (2, [(True, 0)], [], 0))

  def test_play_seeds_advance_even_after_abandonment(self):
    for seed, expected in ((40, [40, 41, 42]), (None, [None] * 3)):
      seen = []

      def fake_run(session, board_seed, spec):
        seen.append(board_seed)
        session.record_abandonment()

      with patch.object(main, "run_game", side_effect=fake_run), \
           patch("builtins.input", side_effect=["s", "s", "n"]):
        main.play(seed)
      self.assertEqual(seen, expected)
