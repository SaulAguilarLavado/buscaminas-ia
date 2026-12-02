"""Protocolo de partida sin servidor que usa el frontend (también dentro de Pyodide)."""

import ast
import json
import sys
import unittest
from pathlib import Path
from random import Random
from unittest.mock import patch

import game_api
from advisor import recomendar
from game_api import action, action_json

ROOT = Path(__file__).resolve().parents[1]
LOCAL_MODULES = {"adaptive_game", "advisor", "probability", "game_api"}


def new(**request):
  return action({"op": "new", **request})


def mines():
  return game_api._session["player"].mines


def play_to_end(first=(2, 2)):
  """Termina la partida del jugador con las jugadas del asesor."""
  game = game_api._session["player"]
  snapshot = action({"op": "open", "r": first[0], "c": first[1]})
  while not game.finished:
    row, col = recomendar(game.observation())["casilla"]
    snapshot = action({"op": "open", "r": row, "c": col})
  return snapshot


class GameApiTest(unittest.TestCase):
  def setUp(self):
    game_api._session = None

  def test_levels_custom_board_and_input_errors(self):
    self.assertEqual(new(level=1, seed=1)["player"]["rows"], 5)
    hard = new(level=3, seed=1)["player"]
    self.assertEqual((hard["rows"], hard["cols"], hard["mines"]), (10, 10, 15))
    sizes = {(v["rows"], v["mines"]) for v in
             (new(level=2, seed=s)["player"] for s in range(60))}
    self.assertEqual(sizes, {(6, 6), (8, 9)})
    custom = new(board="4x7-5", seed=1)["player"]
    self.assertEqual((custom["rows"], custom["cols"], custom["mines"]), (4, 7, 5))
    for request in ({"op": "new", "board": "3x3-9"}, {"op": "new", "level": 9},
                    {"op": "new", "mode": "otro"}, {"op": "borrar"}):
      with self.assertRaises(ValueError):
        action(request)
    game_api._session = None
    with self.assertRaises(ValueError):
      action({"op": "open", "r": 0, "c": 0})

  def test_hidden_mines_never_reach_the_browser(self):
    for seed in range(120):
      snapshot = new(mode="race", level=1 + seed % 3, seed=seed)
      for _ in range(400):
        game = game_api._session["player"]
        if game.finished:
          break
        row, col = divmod(game_api._session["rng"].randrange(game.rows * game.cols), game.cols)
        action({"op": "open", "r": row, "c": col})
        snapshot = action({"op": "step"})
        for view in (snapshot["player"], snapshot["rival"]):
          if not view["finished"]:
            self.assertFalse(any("*" in line for line in view["board"]))
      self.assertNotIn("mines_positions", json.dumps(snapshot))

  def test_hint_counts_only_when_it_points_to_a_safe_cell(self):
    new(level=1, seed=3)
    action({"op": "open", "r": 2, "c": 2})
    with patch("game_api.pista", return_value={"casilla": None, "texto": "toca arriesgar"}):
      snapshot = action({"op": "hint"})
    self.assertEqual((snapshot["hints"], snapshot["hint"]), (0, None))
    self.assertEqual(snapshot["message"], "toca arriesgar")
    for seed in range(60):
      new(level=1, seed=seed)
      snapshot = action({"op": "open", "r": 2, "c": 2})
      if snapshot["player"]["finished"]:
        continue
      snapshot = action({"op": "hint"})
      if snapshot["hint"] is not None:
        self.assertEqual(snapshot["hints"], 1)
        self.assertNotIn(tuple(snapshot["hint"]), mines())
        break
    else:
      self.fail("Ninguna semilla dio una pista segura")

  def test_hint_limit_is_enforced_by_the_engine(self):
    new(level=1, seed=3)
    action({"op": "open", "r": 2, "c": 2})
    safe = {"casilla": [0, 0], "texto": "", "explicacion": {"texto": "pista"}}
    with patch("game_api.pista", return_value=safe):
      for _ in range(game_api.HINT_LIMIT + 2):
        snapshot = action({"op": "hint"})
    self.assertEqual(snapshot["hints"], game_api.HINT_LIMIT)
    self.assertIn("Ya usaste", snapshot["message"])

  def test_race_uses_independent_boards_and_the_agent_moves_only_on_step(self):
    snapshot = new(mode="race", level=1, seed=3)
    self.assertEqual(snapshot["turns"], 0)
    # Semillas distintas: el niño no puede copiar el tablero del agente.
    self.assertEqual(game_api._session["player"].random.getstate(), Random(3).getstate())
    self.assertEqual(game_api._session["rival"].random.getstate(), Random(4).getstate())
    # Abrir casillas no mueve a la IA: el frontend le pide jugar a su propio ritmo.
    snapshot = action({"op": "open", "r": 2, "c": 2})
    self.assertEqual((snapshot["turns"], snapshot["rival"]["opened"]), (0, 0))
    snapshot = action({"op": "step"})
    self.assertEqual(snapshot["turns"], 1)
    self.assertGreater(snapshot["rival"]["opened"], 0)
    self.assertNotEqual(mines(), game_api._session["rival"].mines)
    self.assertEqual(snapshot["policy"], game_api.POLICY)

  def test_same_seed_gives_the_same_game(self):
    runs = []
    for _ in range(2):
      new(mode="race", level=2, seed=11)
      action({"op": "open", "r": 1, "c": 1})
      runs.append(action({"op": "step"}))
    self.assertEqual(runs[0], runs[1])

  def test_demo_agent_plays_alone_until_the_end(self):
    snapshot = new(mode="demo", level=2, seed=5)
    # La IA no juega hasta que el frontend pida el primer paso.
    self.assertEqual((snapshot["rival"]["opened"], snapshot["turns"]), (0, 0))
    untouched = action({"op": "open", "r": 0, "c": 0})
    self.assertEqual(untouched["player"]["opened"], 0)
    snapshot = action({"op": "step"})
    self.assertGreater(snapshot["rival"]["opened"], 0)
    self.assertTrue(snapshot["message"].startswith("IA:"))
    for _ in range(200):
      snapshot = action({"op": "step"})
      if snapshot["rival"]["finished"]:
        break
    self.assertTrue(snapshot["rival"]["finished"])

  def test_won_boards_show_remaining_mines_as_flags_and_lost_boards_show_the_mine(self):
    new(level=1, seed=4)
    won = play_to_end()
    self.assertTrue(won["player"]["won"])
    self.assertFalse(any("*" in line for line in won["player"]["board"]))
    self.assertEqual(won["player"]["flags"], won["player"]["mines"])
    new(level=1, seed=4)
    action({"op": "open", "r": 2, "c": 2})
    row, col = sorted(mines())[0]
    lost = action({"op": "open", "r": row, "c": col})
    self.assertFalse(lost["player"]["won"])
    self.assertEqual(lost["player"]["board"][row][col], "*")

  def test_agent_flags_only_cells_it_knows_are_mines(self):
    flagged = announced = 0
    for seed in range(40):
      new(mode="demo", level=1 + seed % 3, seed=seed)
      rival = game_api._session["rival"]
      for _ in range(400):
        snapshot = action({"op": "step"})
        self.assertLessEqual(rival.flags, rival.mines)
        flagged = max(flagged, len(rival.flags))
        announced += "Pone bandera" in snapshot["message"]
        if rival.finished:
          break
      self.assertTrue(rival.finished)
    self.assertGreater(flagged, 0)
    self.assertGreater(announced, 0)

  def test_adaptation_is_recorded_for_levels_but_not_for_custom_boards(self):
    new(level=1, seed=4)
    first = play_to_end()
    self.assertIn("Partidas registradas: 1/5", first["message"])
    new(level=1, seed=5, **{"continue": True})
    second = play_to_end()
    self.assertIn("Partidas registradas: 2/5", second["message"])
    new(board="5x5-3", seed=6)
    self.assertNotIn("Partidas registradas", play_to_end()["message"])

  def test_json_bridge_and_pyodide_compatibility(self):
    reply = json.loads(action_json('{"op": "new", "level": 1, "seed": 1}'))
    self.assertEqual(reply["player"]["rows"], 5)
    for name in ("game_api", "advisor", "probability", "adaptive_game"):
      tree = ast.parse((ROOT / f"{name}.py").read_text())
      imported = {n.module.split(".")[0] if isinstance(n, ast.ImportFrom) else a.name.split(".")[0]
                  for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                  for a in (n.names if isinstance(n, ast.Import) else [n])}
      self.assertLessEqual(imported, set(sys.stdlib_module_names) | LOCAL_MODULES, name)


if __name__ == "__main__":
  unittest.main()
