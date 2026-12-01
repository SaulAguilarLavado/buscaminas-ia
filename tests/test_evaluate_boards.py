"""Pruebas pequeñas del arnés multitablero."""
import json
import tempfile
import unittest
import contextlib
import io
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from adaptive_game import BoardSpec
from engine_commands import check_environment_metadata
from evaluate_boards import (checkpoints, evaluate_agent, evaluate_cells, paired, play_policy,
                             train_with_curve, validate_seed_range, wilson)
from model_io import save_model
from boards import TRAIN_SEEDS, VALIDATION_SEEDS, TEST_SEEDS


class EvaluateBoardsTest(unittest.TestCase):
  def setUp(self):
    self.temp = tempfile.TemporaryDirectory()
    self.addCleanup(self.temp.cleanup)
    self.root = Path(self.temp.name)
    self.spec = BoardSpec(4, 4, 1)

  def test_cell_metrics_known_counts(self):
    from fractions import Fraction
    from probability import RiskResult
    from types import SimpleNamespace
    risks = {(0, i): p for i, p in enumerate(
      (Fraction(0), Fraction(0), Fraction(1), Fraction(1), Fraction(1, 4), Fraction(3, 4)))}
    game = SimpleNamespace(finished=False, mines={(0, 1), (0, 2), (0, 4)})
    game.observation = lambda: None
    def reveal(*cell):
      game.finished = True
    game.reveal = reveal
    with patch("evaluate_boards.game_for_board_seed", return_value=game), \
         patch("evaluate_boards.ProbabilityEngine.calculate",
               return_value=RiskResult(risks, False, 1)):
      report = evaluate_cells(self.root, self.spec, "cell", "center", 1)
    self.assertEqual(report["casillas_decision"], 6)
    self.assertEqual(report["minas_cerradas"], 3)
    self.assertEqual(report["con_abstencion"]["conteos"],
                     dict(tp=1, fp=1, tn=1, fn=1, abstencion_mina=1, abstencion_segura=1))
    self.assertEqual(report["forzada"]["conteos"], dict(tp=1, fp=2, tn=1, fn=2))
    self.assertEqual(report["con_abstencion"]["precision_minas"]["valor"], .5)
    self.assertEqual(report["con_abstencion"]["precision_seguras"]["valor"], .5)
    self.assertEqual(report["con_abstencion"]["recall_minas"]["valor"], 1 / 3)
    self.assertEqual(report["con_abstencion"]["cobertura"]["valor"], 4 / 6)
    self.assertEqual(report["forzada"]["exactitud"]["valor"], 2 / 6)
    self.assertEqual(report["forzada"]["exactitud_base_todo_seguro"]["valor"], .5)
    self.assertEqual(report["calibracion"]["brier"], .5625)
    self.assertEqual(report["calibracion"]["tramos"][2]["n"], 1)
    self.assertEqual(report["calibracion"]["tramos"][7]["n"], 1)
    self.assertEqual(report["pistas"]["errores_pista"], 1)
    self.assertEqual(report["pistas"]["cota_superior_error_wilson95"], wilson(1, 2)[1])
    self.assertEqual(report["decisiones_no_exactas"], 1)

  def test_cells_validation_counts_metadata_and_overwrite(self):
    spec = BoardSpec(6, 6, 6)
    with patch("evaluate_boards.TEST_SEEDS", VALIDATION_SEEDS):
      report = evaluate_cells(self.root, spec, "cell", "center", 200,
                              first_seed=VALIDATION_SEEDS.start)
    self.assertEqual(report["pistas"]["errores_pista"], 0)
    self.assertEqual(sum(report["con_abstencion"]["conteos"].values()),
                     report["casillas_decision"])
    self.assertEqual(sum(report["forzada"]["conteos"].values()), report["casillas_decision"])
    self.assertEqual(check_environment_metadata(self.root), 1)
    path = self.root / "artifacts/boards/6x6-6/cell_center/cell_metrics.json"
    raw = path.read_bytes()
    with self.assertRaisesRegex(ValueError, "Ya existe"), \
         patch("evaluate_boards.game_for_board_seed", side_effect=AssertionError):
      evaluate_cells(self.root, spec, "cell", "center", 1)
    self.assertEqual(path.read_bytes(), raw)

  def test_cells_seed_and_cli_guards(self):
    for first, count in ((0, 1), (VALIDATION_SEEDS.start, 1),
                         (TEST_SEEDS.stop - 1, 2), (TEST_SEEDS.start, 0)):
      with self.assertRaises(ValueError):
        evaluate_cells(self.root, self.spec, "cell", "center", count, first_seed=first)
    self.assertEqual(list(self.root.rglob("*")), [])
    import main
    with patch.object(main, "ROOT", self.root), \
         patch.object(sys, "argv", ["main.py", "evaluate-cells", "--board=5x5-3",
                                    "--start=cell", "--first-click=center", "--boards=1"]), \
         contextlib.redirect_stdout(io.StringIO()) as output:
      main.main()
    self.assertEqual(json.loads(output.getvalue())["entorno"]["board_id"], "5x5-3")
    self.assertEqual(check_environment_metadata(self.root), 1)

  def test_cells_labels_do_not_change_reference_trajectory(self):
    from boards import game_for_board_seed
    trajectories = []
    class LabeledGame:
      def __init__(self, game, labels):
        self.game, self.labels = game, labels
      def __getattr__(self, name):
        return getattr(self.game, name)
      @property
      def mines(self):
        if self.labels:
          return {(r, c) for r in range(6) for c in range(6)}
        return set()
      def reveal(self, *cell):
        trajectories[-1].append(cell)
        return self.game.reveal(*cell)
    spec = BoardSpec(6, 6, 6)
    for seed in range(TEST_SEEDS.start, TEST_SEEDS.start + 3):
      for mode in (None, False, True):
        trajectories.append([])
        def create(*args):
          return LabeledGame(game_for_board_seed(*args), mode)
        with patch("evaluate_boards.game_for_board_seed", side_effect=create):
          if mode is None:
            play_policy(spec, "cell", "center", seed, "probabilidad_minima", tie_seed=7)
          else:
            with tempfile.TemporaryDirectory() as tmp:
              evaluate_cells(Path(tmp), spec, "cell", "center", 1, 7, seed)
      self.assertEqual(trajectories[-3], trajectories[-2])
      self.assertEqual(trajectories[-3], trajectories[-1])

  def test_level_policies_never_read_hidden_mines(self):
    from boards import game_for_board_seed
    class HiddenMinesGame:
      def __init__(self, game):
        self.game = game
      def __getattr__(self, name):
        return getattr(self.game, name)
      @property
      def mines(self):
        raise AssertionError("La política leyó las minas ocultas")
    for policy in ("asesor", "minimo_mas_vecinas"):
      for seed in range(VALIDATION_SEEDS.start, VALIDATION_SEEDS.start + 5):
        expected = play_policy(BoardSpec(6, 6, 6), "cell", "center", seed, policy)
        def create(*args):
          return HiddenMinesGame(game_for_board_seed(*args))
        with patch("evaluate_boards.game_for_board_seed", side_effect=create):
          actual = play_policy(BoardSpec(6, 6, 6), "cell", "center", seed, policy)
        expected.pop("tiempos_ms")
        actual.pop("tiempos_ms")
        self.assertEqual(actual, expected)

  def test_level_neighbor_tiebreak_on_handmade_observation(self):
    from adaptive_game import Observation
    from probability import ProbabilityEngine
    from types import MappingProxyType
    from evaluate_boards import level_choice
    obs = Observation(4, 4, 1, MappingProxyType({}), None, "cell")
    risk = ProbabilityEngine().calculate(obs).probabilities
    self.assertEqual(level_choice("asesor", obs, risk), (0, 0))
    self.assertEqual(level_choice("minimo_mas_vecinas", obs, risk), (1, 1))
    # Una deducción mantiene la preferencia local del asesor.
    obs = Observation(4, 4, 1, MappingProxyType({(0, 0): 0}), (0, 0), "cell")
    risk = ProbabilityEngine().calculate(obs).probabilities
    self.assertEqual(level_choice("asesor", obs, risk),
                     level_choice("minimo_mas_vecinas", obs, risk))

  def test_level_evaluation_guards_metadata_and_pairing(self):
    from evaluate_boards import evaluate_levels, LEVEL_SPLITS
    for split, (seeds, policies, name) in LEVEL_SPLITS.items():
      report = evaluate_levels(self.root, self.spec, "cell", "center", policies, 3,
                               first_seed=seeds.start, seeds_range=seeds, name=name)
      self.assertEqual(report["referencia_pareada"], "probabilidad_minima")
      self.assertEqual(report["semillas"], [seeds.start, seeds.start + 3])
      self.assertEqual(set(report["politicas"]), set(policies))
      if split == "validation":
        self.assertIn("seleccion_minimo_mas_vecinas_frente_asesor", report)
      path = self.root / f"artifacts/boards/4x4-1/cell_center/{name}.json"
      raw = path.read_bytes()
      with patch("evaluate_boards.play_policy", side_effect=AssertionError), \
           self.assertRaisesRegex(ValueError, "Ya existe"):
        evaluate_levels(self.root, self.spec, "cell", "center", policies, 3,
                        first_seed=seeds.start, seeds_range=seeds, name=name)
      self.assertEqual(path.read_bytes(), raw)
    self.assertEqual(check_environment_metadata(self.root), 6)
    seeds, policies, name = LEVEL_SPLITS["test"]
    for first, allowed, output, choices in (
        (VALIDATION_SEEDS.start, seeds, name, policies),
        (seeds.stop, seeds, name, policies),
        (0, TRAIN_SEEDS, name, policies),
        (seeds.start, seeds, "../escape", policies),
        (seeds.start, VALIDATION_SEEDS, name, policies),
        (seeds.start, seeds, name, ("asesor", "q_entrenada"))):
      with self.assertRaises(ValueError):
        evaluate_levels(self.root, self.spec, "cell", "center", choices, 1,
                        first_seed=first, seeds_range=allowed, name=output)
    # Un CSV o su metadato huérfano también impide calcular y sobrescribir.
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      directory = root / "artifacts/boards/4x4-1/cell_center"
      directory.mkdir(parents=True)
      meta = directory / "level_comparison_games.csv.meta.json"
      meta.write_text("intacto")
      with patch("evaluate_boards.play_policy", side_effect=AssertionError), \
           self.assertRaisesRegex(ValueError, "Ya existe"):
        evaluate_levels(root, self.spec, "cell", "center", policies, 1,
                        first_seed=seeds.start, seeds_range=seeds, name=name)
      self.assertEqual(meta.read_text(), "intacto")

  def test_level_cli_split_and_level_guards(self):
    import main
    for options in (("--level=2", "--split=test"), (), ("--split=other",)):
      with patch.object(main, "ROOT", self.root), \
           patch.object(sys, "argv", ["main.py", "evaluate-levels", *options]), \
           contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
        main.main()
    for split in ("validation", "test"):
      with patch.object(main, "ROOT", self.root), \
           patch.object(sys, "argv", ["main.py", "evaluate-levels", "--board=4x4-1",
                                      f"--split={split}", "--boards=1"]), \
           contextlib.redirect_stdout(io.StringIO()) as output:
        main.main()
      self.assertEqual(json.loads(output.getvalue())["split"], split)
    self.assertEqual(check_environment_metadata(self.root), 6)

  def test_seed_ranges_and_statistics(self):
    for allowed, rejected in ((TRAIN_SEEDS, 1_000_000),
                              (VALIDATION_SEEDS, 2_000_000),
                              (TEST_SEEDS, 1_000_000)):
      with self.assertRaises(ValueError):
        validate_seed_range(rejected, 1, allowed)
    low, high = wilson(50, 100)
    self.assertLess(low, .5)
    self.assertGreater(high, .5)
    self.assertAlmostEqual(wilson(0, 1)[1], .7934507, places=5)
    self.assertEqual(paired([True, True, False], [False, False, True])
                     ["diferencia"], 1 / 3)
    self.assertEqual(checkpoints(6, 500), [0, 1, 2, 3, 4, 5, 6])
    self.assertNotIn(550, checkpoints(700, 100))
    self.assertIn(600, checkpoints(700, 100))

  def test_wilson_contains_every_observed_rate(self):
    counts = list(range(1, 61)) + [100, 200, 500, 560, 1000, 2000, 5000]
    for total in counts:
      for wins in range(total + 1):
        low, high = wilson(wins, total)
        self.assertLessEqual(0, low)
        self.assertLessEqual(low, wins / total)
        self.assertLessEqual(wins / total, high)
        self.assertLessEqual(high, 1)

  def test_chart_accepts_zero_and_full_win_rates(self):
    from engine_commands import environment
    from reports.plots import generate_board_charts
    spec = BoardSpec(5, 5, 3)
    identifier = environment(spec, "cell", "center")
    directory = self.root / "artifacts/boards/5x5-3/cell_center"
    directory.mkdir(parents=True)
    policies = {name: {"tasa": rate, "wilson95": wilson(int(rate * 10), 10)}
                for name, rate in (("cero", 0.0), ("todo", 1.0))}
    (directory / "policy_comparison.json").write_text(
      json.dumps({"entorno": identifier, "politicas": policies}))
    (directory / "learning_curve.csv").write_text("episodio,tasa\n0,0\n1,1\n")
    generate_board_charts(self.root, spec, "cell", "center")
    self.assertTrue((directory / "figures/politicas.png").is_file())
    self.assertTrue((directory / "figures/curva_aprendizaje.png").is_file())

  def test_deterministic_evaluation_and_metadata(self):
    save_model(self.root, self.spec, "cell", "center", {}, 1, 42, {})
    one = evaluate_agent(self.root, self.spec, "cell", "center", 2)
    path = (self.root / "artifacts/boards/4x4-1/cell_center/policy_comparison.json")
    raw = path.read_bytes()
    two = evaluate_agent(self.root, self.spec, "cell", "center", 2)
    self.assertEqual(one, two)
    self.assertEqual(raw, path.read_bytes())
    self.assertGreater(check_environment_metadata(self.root), 0)
    with self.assertRaises(ValueError):
      evaluate_agent(self.root, self.spec, "cell", "center", 1, first_seed=0)

  def test_training_curve_deterministic(self):
    args = (self.root, self.spec, "cell", "center")
    train_with_curve(*args, episodes=2, runs=5, validation_boards=1)
    path = self.root / "artifacts/boards/4x4-1/cell_center"
    first = ((path / "learning_curve.csv").read_bytes(),
             (path / "training_summary.json").read_bytes())
    train_with_curve(*args, episodes=2, runs=5, validation_boards=1)
    self.assertEqual(first, ((path / "learning_curve.csv").read_bytes(),
                             (path / "training_summary.json").read_bytes()))
    self.assertGreater(check_environment_metadata(self.root), 0)
    with self.assertRaises(ValueError):
      train_with_curve(*args, episodes=1, runs=5, seed=1_000_000,
                       validation_boards=1)

  def test_missing_model_and_board_charts(self):
    with self.assertRaises(FileNotFoundError):
      evaluate_agent(self.root, self.spec, "cell", "center", 1)
    self.assertFalse((self.root / "artifacts").exists())
    train_with_curve(self.root, self.spec, "cell", "center", 1,
                     runs=5, validation_boards=1)
    evaluate_agent(self.root, self.spec, "cell", "center", 1)
    from reports.plots import generate_board_charts
    from reports import plots
    real_subplots = plots.plt.subplots
    titles = []
    def capture(*args, **kwargs):
      fig, ax = real_subplots(*args, **kwargs)
      original = ax.set_title
      def title(value, *more, **options):
        titles.append(value)
        return original(value, *more, **options)
      ax.set_title = title
      return fig, ax
    with patch.object(plots.plt, "subplots", side_effect=capture):
      generate_board_charts(self.root, self.spec, "cell", "center")
    self.assertEqual(len(titles), 2)
    self.assertTrue(all("4x4-1" in t and "cell" in t and "center" in t for t in titles))
    self.assertGreater(check_environment_metadata(self.root), 0)

  def test_cli_evaluation_and_chart_routes(self):
    import main
    commands = (("train-agent", "--episodes=1", "--runs=5", "--validation-boards=1"),
                ("evaluate-agent", "--boards=1"), ("report-charts",))
    with patch.object(main, "ROOT", self.root):
      for parts in commands:
        argv = ["main.py", parts[0], "--board=4x4-1", "--start=cell", *parts[1:]]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
          main.main()
    self.assertGreater(check_environment_metadata(self.root), 0)

  def test_new_charts_subprocess_uses_only_board_artifacts(self):
    source = Path(__file__).resolve().parents[1]
    for path in source.glob("*.py"):
      shutil.copy2(path, self.root / path.name)
    (self.root / "reports").mkdir()
    for path in (source / "reports").glob("*.py"):
      shutil.copy2(path, self.root / "reports" / path.name)
    spec = BoardSpec(5, 5, 3)
    train_with_curve(self.root, spec, "cell", "center", 1,
                     runs=5, validation_boards=1)
    evaluate_agent(self.root, spec, "cell", "center", 1)
    environment_vars = os.environ.copy()
    environment_vars.pop("MPLCONFIGDIR", None)
    result = subprocess.run(
      [sys.executable, "main.py", "report-charts", "--board=5x5-3", "--start=cell"],
      cwd=self.root, env=environment_vars, capture_output=True, text=True, check=False)
    self.assertEqual(result.returncode, 0, result.stderr)
    artifacts = self.root / "artifacts"
    outside = [path.relative_to(artifacts) for path in artifacts.rglob("*")
               if not path.relative_to(artifacts).parts[0] == "boards"]
    self.assertEqual(outside, [])
    self.assertGreater(check_environment_metadata(self.root), 0)

  def test_explicit_legacy_chart_options_use_legacy_route(self):
    import main
    from reports import plots
    for option in ((), ("--board=5x5-3",),
                   ("--board=5x5-3", "--start=zone", "--first-click=center")):
      with patch.object(sys, "argv", ["main.py", "report-charts", *option]), \
           patch.object(main, "ROOT", self.root), \
           patch.object(plots, "generate_charts", return_value={"legado": True}) as legacy, \
           patch.object(plots, "generate_board_charts", side_effect=AssertionError), \
           contextlib.redirect_stdout(io.StringIO()):
        main.main()
        legacy.assert_called_once_with(self.root)

  def test_curve_uses_full_epsilon_and_disjoint_seeds(self):
    from evaluate_boards import epsilon_at
    seen, validation, epsilons = [], [], []
    from boards import game_for_board_seed as real_game

    def game(spec, start, first, seed):
      seen.append(seed)
      return real_game(spec, start, first, seed)

    def episode(values, game, engine, rng, epsilon):
      epsilons.append(epsilon)
      return False

    def evaluate(spec, start, first, seed, policy, values, tie_seed, engine):
      validation.append(seed)
      return {"victoria": False}

    with patch("evaluate_boards.game_for_board_seed", side_effect=game), \
         patch("evaluate_boards.train_game_episode", side_effect=episode), \
         patch("evaluate_boards.play_policy", side_effect=evaluate):
      train_with_curve(self.root, self.spec, "cell", "center", 3,
                       runs=5, validation_boards=1)
    self.assertTrue(all(seed in TRAIN_SEEDS for seed in seen))
    self.assertTrue(all(seed in VALIDATION_SEEDS for seed in validation))
    self.assertEqual(epsilons[:3], [epsilon_at(i, 3) for i in range(3)])

  def test_minimum_policy_uses_lowest_risk(self):
    from types import SimpleNamespace
    safe, risky = (0, 0), (0, 1)
    class Game:
      finished = False
      won = True
      opened = {}
      def observation(self):
        return object()
      def neighbors(self, cell):
        return []
      def reveal(self, row, col):
        self.chosen = (row, col)
        self.finished = True
    class Engine:
      def calculate(self, observation):
        return SimpleNamespace(probabilities={safe: 0, risky: 1}, exact=True)
    for policy, expected in (("probabilidad_minima", safe), ("solo_logica", safe),
                             ("aleatoria", risky), ("q_sin_entrenar", risky),
                             ("q_entrenada", safe)):
      game = Game()
      with patch("evaluate_boards.game_for_board_seed", return_value=game):
        play_policy(self.spec, "cell", "center", 2_000_000, policy,
                    {"0:0": 10, "20:0": -10}, 0, Engine())
      self.assertEqual(game.chosen, expected, policy)
    class ForcedEngine:
      def calculate(self, observation):
        return SimpleNamespace(probabilities={safe: .5, risky: .5}, exact=True)
    with patch("evaluate_boards.game_for_board_seed", return_value=Game()):
      result = play_policy(self.spec, "cell", "center", 2_000_000,
                           "probabilidad_minima", engine=ForcedEngine())
    self.assertEqual(result["adivinanzas_forzadas"], 1)

  def test_untrained_evaluation_does_not_receive_saved_q(self):
    save_model(self.root, self.spec, "cell", "center", {"0:0": 9}, 1, 42, {})
    seen = {}
    def capture(spec, start, first, seed, policy, values, tie_seed):
      seen[policy] = values.copy()
      return {"victoria": False, "jugadas": 1, "adivinanzas_forzadas": 0,
              "decisiones_no_exactas": 0, "decisiones": 1, "tiempos_ms": [1]}
    with patch("evaluate_boards.play_policy", side_effect=capture):
      evaluate_agent(self.root, self.spec, "cell", "center", 1)
    self.assertEqual(seen["q_sin_entrenar"], {})
    self.assertEqual(seen["q_entrenada"], {"0:0": 9})

  def test_final_checkpoint_and_no_orphan_model(self):
    self.assertIn(650, checkpoints(650, 100))
    calls = 0
    def fail_on_fourth(values, game, engine, rng, epsilon):
      nonlocal calls
      calls += 1
      if calls == 4:
        raise RuntimeError("fallo simulado")
    with patch("evaluate_boards.train_game_episode", side_effect=fail_on_fourth), \
         patch("evaluate_boards.play_policy", return_value={"victoria": False}):
      with self.assertRaises(RuntimeError):
        train_with_curve(self.root, self.spec, "cell", "center", 1,
                         runs=5, validation_boards=1)
    self.assertFalse((self.root / "artifacts/boards/4x4-1/cell_center/q_values.json").exists())

  def test_tie_seed_resets_for_each_board(self):
    from types import SimpleNamespace
    class Game:
      def __init__(self):
        self.finished = False
        self.won = True
        self.opened = {}
      def observation(self):
        return object()
      def reveal(self, row, col):
        self.chosen = (row, col)
        self.finished = True
    class Engine:
      def calculate(self, observation):
        return SimpleNamespace(probabilities={(0, 0): 0, (0, 1): 0}, exact=True)
    chosen = []
    for seed in (2_000_004, 2_000_000, 2_000_004):
      game = Game()
      with patch("evaluate_boards.game_for_board_seed", return_value=game):
        play_policy(self.spec, "cell", "center", seed, "probabilidad_minima",
                    tie_seed=7, engine=Engine())
      chosen.append(game.chosen)
    self.assertEqual(chosen[0], chosen[2])
    self.assertEqual(chosen[0], chosen[1])

  def test_paired_discordance_and_guess_counts(self):
    values = paired([True, True, False, False], [False, False, True, False])
    self.assertEqual(values["gana_solo_politica"], 2)
    self.assertEqual(values["gana_solo_referencia"], 1)
    self.assertEqual(values["diferencia"], .25)
    self.assertLessEqual(values["ic95"][0], values["diferencia"])
    self.assertGreaterEqual(values["ic95"][1], values["diferencia"])
    self.assertEqual(paired([True, False], [False, True])["ic95"], [-1, 1])

  def test_first_run_model_is_saved(self):
    def mark(values, game, engine, rng, epsilon):
      values["corrida"] = float(rng.random())
      return False
    with patch("evaluate_boards.train_game_episode", side_effect=mark), \
         patch("evaluate_boards.play_policy", return_value={"victoria": False}):
      train_with_curve(self.root, self.spec, "cell", "center", 1,
                       seed=42, runs=5, validation_boards=1)
    from model_io import load_model
    from random import Random
    expected = Random(42)
    expected.randrange(TRAIN_SEEDS.start, TRAIN_SEEDS.stop)
    self.assertEqual(load_model(self.root, self.spec, "cell", "center")["corrida"],
                     expected.random())

  def test_5x5_minimum_policy_matches_published_optimum_interval(self):
    spec = BoardSpec(5, 5, 3)
    wins = sum(play_policy(spec, "zone", "center", seed,
                           "probabilidad_minima")["victoria"]
               for seed in TEST_SEEDS)
    low, high = wilson(wins, len(TEST_SEEDS))
    self.assertLessEqual(low, 512 / 560)
    self.assertGreaterEqual(high, 512 / 560)


if __name__ == "__main__":
  unittest.main()
