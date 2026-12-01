"""Compatibilidad de rasgos, semillas y modelos por entorno."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from fractions import Fraction
from pathlib import Path
from random import Random
from unittest.mock import patch

import main
from adaptive_game import BoardSpec
from board_rules import all_layouts, game_for_layout, game_for_seed
from boards import (TEST_SEEDS, TRAIN_SEEDS, VALIDATION_SEEDS, board_cells,
                    first_cell, game_for_board_seed, protected_cells,
                    validate_training_seed)
from engine_commands import check_environment_metadata
from model_io import _validate_values, load_model, save_model
from probability import ProbabilityEngine, RiskResult
from rl_agent import (Belief, engine_keys, keys, train_board_agent,
                      epsilon_at, train_episode, train_game_episode)

ROOT = Path(__file__).resolve().parents[1]


class BoardAgentTest(unittest.TestCase):
  def test_board_helpers_and_disjoint_seeds(self):
    spec = BoardSpec(4, 7, 5)
    self.assertEqual(len(board_cells(spec)), 28)
    self.assertEqual(first_cell(spec, "center", 42), (2, 3))
    self.assertEqual(len(protected_cells(spec, "zone", (2, 3))), 9)
    self.assertEqual(protected_cells(spec, "cell", (2, 3)), {(2, 3)})
    self.assertLess(TRAIN_SEEDS.stop, VALIDATION_SEEDS.stop)
    self.assertLessEqual(TRAIN_SEEDS.stop, VALIDATION_SEEDS.start)
    self.assertLessEqual(VALIDATION_SEEDS.stop, TEST_SEEDS.start)
    for seed in (-1, 1_000_000, 2_000_000):
      with self.assertRaises(ValueError):
        validate_training_seed(seed)
    for seed in (0, 999_999):
      validate_training_seed(seed)
    first = game_for_board_seed(spec, "zone", "random", 7)
    second = game_for_board_seed(spec, "zone", "random", 7)
    self.assertEqual(first.first_click, second.first_click)
    self.assertEqual(first.mines, second.mines)

  def test_overlapping_ranges_fail_with_optimization(self):
    source = (ROOT / "boards.py").read_text().replace(
      "range(1_000_000, 1_002_000)", "range(999_999, 1_002_000)", 1)
    with tempfile.TemporaryDirectory() as tmp:
      (Path(tmp) / "boards.py").write_text(source)
      env = os.environ.copy()
      env["PYTHONPATH"] = os.pathsep.join((tmp, str(ROOT)))
      run = subprocess.run([sys.executable, "-O", "-c", "import boards"], cwd=tmp,
                           env=env, capture_output=True, text=True)
      self.assertNotEqual(run.returncode, 0)
      self.assertIn("se solapan", run.stderr)

  def test_engine_keys_match_belief_in_5000_distinct_states(self):
    seen = set()
    engine = ProbabilityEngine()
    seed = 0
    while len(seen) < 5000 and seed < 100_000:
      game = game_for_seed(seed)
      belief = Belief(game)
      rng = Random(seed + 23_117)
      random_safe = seed % 3 != 0
      seed += 1
      while not game.finished:
        observation = game.observation()
        signature = (observation.first_click, tuple(sorted(observation.opened.items())))
        if signature not in seen:
          risk = engine.calculate(observation)
          self.assertTrue(risk.exact)
          self.assertEqual(engine_keys(game, engine), keys(game, belief))
          seen.add(signature)
        if random_safe:
          cell = rng.choice(sorted(c for c in board_cells(BoardSpec(5, 5, 3))
                                   if c not in game.opened and c not in game.mines))
        else:
          probabilities = belief.probabilities()
          lowest = min(probabilities.values())
          cell = max((c for c, p in probabilities.items() if p == lowest),
                     key=lambda c: (sum(n not in game.opened for n in game.neighbors(c)), c))
        game.reveal(*cell)
        belief.update()
        if len(seen) >= 5000:
          break
    self.assertEqual(len(seen), 5000)

  def test_float_bucket_at_controlled_boundaries(self):
    game = game_for_seed(0)
    closed = [cell for cell in board_cells(BoardSpec(5, 5, 3))
              if cell not in game.opened][:4]
    risks = {cell: Fraction(n, 20) + Fraction(1, 10**20)
             for cell, n in zip(closed, (1, 3, 7))}
    risks[closed[3]] = Fraction(1, 8)
    engine = ProbabilityEngine()
    with patch.object(engine, "calculate", return_value=RiskResult(risks, True, 0)):
      states = engine_keys(game, engine)
    for cell, n in zip(closed, (1, 3, 7)):
      self.assertTrue(states[cell].startswith(f"{n}:"))
    self.assertTrue(states[closed[3]].startswith("3:"))

  def test_generic_episode_matches_legacy_q_exactly(self):
    for seed in (7, 23):
      layouts = list(all_layouts())
      Random(seed + 1000).shuffle(layouts)
      for schedule in (0.0, 0.05, 0.3, 1.0, "epsilon_at"):
        old_values = {}
        new_values = {}
        old_rng = Random(seed)
        new_rng = Random(seed)
        engine = ProbabilityEngine()
        for index, layout in enumerate(layouts):
          epsilon = (epsilon_at(index, len(layouts)) if schedule == "epsilon_at"
                     else schedule)
          old_win = train_episode(old_values, layout, old_rng, epsilon)
          new_win = train_game_episode(new_values, game_for_layout(layout), engine,
                                       new_rng, epsilon)
          with self.subTest(seed=seed, schedule=schedule, episode=index):
            self.assertEqual(new_win, old_win)
            self.assertEqual(new_values, old_values)
            self.assertEqual(new_rng.getstate(), old_rng.getstate())

  def test_model_roundtrip_and_validation(self):
    spec = BoardSpec(4, 7, 5)
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      path = save_model(root, spec, "cell", "random", {"1:2": 0.5}, 3, 7,
                        {"alpha": 0.15})
      self.assertEqual(path.relative_to(root).as_posix(),
                       "artifacts/boards/4x7-5/cell_random/q_values.json")
      self.assertEqual(load_model(root, spec, "cell", "random"), {"1:2": 0.5})
      self.assertEqual(check_environment_metadata(root), 2)
      card = json.loads((path.parent / "model_card.json").read_text())
      self.assertEqual(len(card["codigo_sha256"]), 64)
      original_table = path.read_bytes()
      original_card = (path.parent / "model_card.json").read_bytes()
      table = json.loads(original_table)
      table["entorno"]["start"] = "zone"
      altered_table = json.dumps(table).encode()
      path.write_bytes(altered_table)
      card["tabla_sha256"] = sha256(altered_table).hexdigest()
      (path.parent / "model_card.json").write_text(json.dumps(card))
      with self.assertRaisesRegex(ValueError, "entorno"):
        load_model(root, spec, "cell", "random")
      path.write_bytes(original_table)
      (path.parent / "model_card.json").write_bytes(original_card)
      card = json.loads(original_card)
      card["entorno"]["start"] = "zone"
      (path.parent / "model_card.json").write_text(json.dumps(card))
      with self.assertRaisesRegex(ValueError, "entorno"):
        load_model(root, spec, "cell", "random")
      (path.parent / "model_card.json").write_bytes(original_card)
      other = root / "artifacts/boards/4x7-5/zone_center"
      shutil.copytree(path.parent, other)
      with self.assertRaisesRegex(ValueError, "entorno"):
        load_model(root, spec, "zone", "center")
      changed = path.read_bytes().replace(b"0.5", b"0.6")
      path.write_bytes(changed)
      with self.assertRaisesRegex(ValueError, "Hash"):
        load_model(root, spec, "cell", "random")
      path.write_bytes(changed.replace(b"0.6", b"0.5"))
      table = json.loads(path.read_text())
      table["feature_version"] = "v2"
      path.write_text(json.dumps(table))
      with self.assertRaisesRegex(ValueError, "rasgos"):
        load_model(root, spec, "cell", "random")

  def test_model_values_reject_invalid_types(self):
    self.assertEqual(_validate_values({"0:1": 0, "1:2": 0.5}),
                     {"0:1": 0, "1:2": 0.5})
    for values in ({"0:1": "0.5"}, {"0:1": True}, {"0:1": float("nan")},
                   {"0:1": float("inf")}, {1: 0.5}):
      with self.subTest(values=values), self.assertRaisesRegex(ValueError, "Valores Q"):
        _validate_values(values)
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      spec = BoardSpec(4, 7, 5)
      path = save_model(root, spec, "cell", "center", {"0:1": 0.5}, 1, 7, {})
      card_path = path.parent / "model_card.json"
      for invalid in ("0.5", True, float("nan")):
        table = json.loads(path.read_text())
        table["valores"]["0:1"] = invalid
        raw = json.dumps(table).encode()
        path.write_bytes(raw)
        card = json.loads(card_path.read_text())
        card["tabla_sha256"] = sha256(raw).hexdigest()
        card_path.write_text(json.dumps(card))
        with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Valores Q"):
          load_model(root, spec, "cell", "center")

  def test_legacy_model_only_loads_for_legacy_environment(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      (root / "artifacts").mkdir()
      shutil.copy2(ROOT / "artifacts/rl_q_values.json", root / "artifacts/rl_q_values.json")
      values = load_model(root, BoardSpec(5, 5, 3), "zone", "center")
      self.assertTrue(values)
      with self.assertRaises(FileNotFoundError):
        load_model(root, BoardSpec(5, 5, 3), "cell", "center")

  def test_tiny_training_new_environments_and_seed_guard(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      for spec, start in ((BoardSpec(5, 5, 3), "cell"),
                          (BoardSpec(4, 7, 5), "zone")):
        report = train_board_agent(root, spec, start, "center", 4, 7)
        self.assertEqual(report["episodios"], 4)
        self.assertTrue(load_model(root, spec, start, "center"))
      self.assertEqual(check_environment_metadata(root), 4)
      with self.assertRaisesRegex(ValueError, "legado"):
        train_board_agent(root, BoardSpec(5, 5, 3), "zone", "center", 4, 7)
      with self.assertRaises(ValueError):
        train_board_agent(root, BoardSpec(4, 7, 5), "zone", "center", 3,
                          TEST_SEEDS.start)
      self.assertEqual(check_environment_metadata(root), 4)

  def test_same_configuration_writes_identical_json(self):
    spec = BoardSpec(4, 7, 5)
    with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
      paths = []
      for root in (Path(first), Path(second)):
        train_board_agent(root, spec, "cell", "random", 4, 17)
        paths.append(root / "artifacts/boards/4x7-5/cell_random")
      for name in ("q_values.json", "model_card.json"):
        self.assertEqual((paths[0] / name).read_bytes(), (paths[1] / name).read_bytes())

  def test_cli_new_training_demo_and_legacy_routing(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      with patch.object(main, "ROOT", root):
        argv = ["main.py", "train-agent", "--board=4x7-5", "--start=cell",
                "--episodes=3", "--seed=9"]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
          main.main()
        path = root / "artifacts/boards/4x7-5/cell_center/q_values.json"
        self.assertTrue(path.is_file())
        self.assertEqual(check_environment_metadata(root), 5)
        with patch.object(sys, "argv", ["main.py", "demo-agent", "--board=4x7-5",
                                             "--start=cell", "--seed=9"]), \
             contextlib.redirect_stdout(io.StringIO()) as output:
          main.main()
        self.assertTrue(output.getvalue().startswith(
          "Entorno: board_id=4x7-5, start=cell, first_click=center"))

        for option in ("--seed=2000000", "--runs=2",
                       "--tie-seeds=2", "--early-every=1", "--evaluation=10"):
          with self.subTest(option=option), \
               patch.object(sys, "argv", ["main.py", "train-agent", "--board=4x7-5",
                                               "--episodes=3", option]), \
               contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
              main.main()
        self.assertEqual(check_environment_metadata(root), 5)

        (root / "artifacts/rl_q_values.json").write_bytes(
          (ROOT / "artifacts/rl_q_values.json").read_bytes())
        with patch.object(sys, "argv", ["main.py", "demo-agent", "--board=5x5-3",
                                             "--start=zone", "--first-click=center",
                                             "--seed=42"]), \
             contextlib.redirect_stdout(io.StringIO()) as output:
          main.main()
        self.assertEqual(output.getvalue(), (ROOT / "docs/demo_agent_seed_42.txt").read_text())
        with patch.object(sys, "argv", ["main.py", "train-agent", "--board=5x5-3"]), \
             patch.object(main, "run_training", return_value={"legado": True}) as training, \
             contextlib.redirect_stdout(io.StringIO()):
          main.main()
        training.assert_called_once()
        self.assertEqual(check_environment_metadata(root), 5)
