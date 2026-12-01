"""Equivalencia, límites y salidas del motor de riesgo."""

import json
from collections import Counter
import probability
import tempfile
import tracemalloc
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from adaptive_game import BoardSpec, Observation
from types import MappingProxyType
from board_rules import all_layouts, game_for_layout, game_for_seed
from engine_commands import (bench_engine, brute_probabilities,
                             check_environment_metadata, game_for_case,
                             output_dir, verify_engine)
from probability import ProbabilityEngine, RiskResult, _LimitReached


class PreviousCountEngine(ProbabilityEngine):
  """Referencia congelada antes de introducir contadores incrementales."""

  def _count(self, cells: list[Cell], rules: list, nodes: list[int]) -> tuple:
    position = {cell: index for index, cell in enumerate(cells)}
    indexed = [(tuple(position[cell] for cell in group), target) for group, target in rules]
    totals = Counter()
    mines = {cell: Counter() for cell in cells}
    assignment = [0] * len(cells)

    def search(index: int, used: int) -> None:
      nodes[0] += 1
      if nodes[0] > self.max_nodes:
        raise _LimitReached
      for indices, target in indexed:
        assigned = sum(assignment[i] for i in indices if i < index)
        pending = sum(i >= index for i in indices)
        if assigned > target or assigned + pending < target:
          return
      if index == len(cells):
        totals[used] += 1
        for i, cell in enumerate(cells):
          if assignment[i]:
            mines[cell][used] += 1
        return
      for value in (0, 1):
        assignment[index] = value
        search(index + 1, used + value)
      assignment[index] = 0

    search(0, 0)
    return totals, mines


class ProbabilityEngineTest(unittest.TestCase):
  def test_reference_states_and_metadata(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      cases = ((BoardSpec(5, 5, 3), "zone", 5000),
               (BoardSpec(5, 5, 3), "cell", 200),
               (BoardSpec(4, 7, 5), "zone", 200))
      for spec, start, count in cases:
        with self.subTest(board=spec.board_id, start=start):
          report = verify_engine(root, spec, start)
          self.assertGreaterEqual(report["estados_verificados"], count)
          self.assertEqual(report["estados_distintos"], report["estados_verificados"])
          self.assertGreaterEqual(report["llamadas_al_motor"], count)
          if spec.board_id == "5x5-3" and start == "zone":
            self.assertGreater(report["llamadas_al_motor"], report["estados_distintos"])
          self.assertEqual(report["discrepancias"], 0)
          path = root / "artifacts/boards" / spec.board_id / f"{start}_center"
          saved = json.loads((path / "verify_engine.json").read_text())
          self.assertEqual(saved["entorno"], report["entorno"])
          self.assertEqual(saved["entorno"]["schema_version"], 2)
      self.assertEqual(check_environment_metadata(root), 3)

  def test_cell_random_uses_multiple_first_clicks(self):
    with tempfile.TemporaryDirectory() as tmp:
      report = verify_engine(Path(tmp), BoardSpec(5, 5, 3), "cell", "random")
      self.assertGreaterEqual(report["estados_distintos"], 200)
      self.assertGreater(report["primeros_clics_distintos"], 1)
      self.assertEqual(report["entorno"]["first_click_rule"],
                       "uniforme, derivada de la semilla del tablero")

  def test_false_engine_is_detected(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      def false_result(observation):
        closed = {(r, c) for r in range(5) for c in range(5)} - set(observation.opened)
        return RiskResult({cell: Fraction(0) for cell in closed}, True, 0)
      game = game_for_case(BoardSpec(5, 5, 3), "zone", "center", 0)
      cases = [game, AssertionError("No se detectó antes de la segunda partida")]
      with patch.object(ProbabilityEngine, "calculate", side_effect=false_result), \
           patch("engine_commands.game_for_case", side_effect=cases):
        with self.assertRaisesRegex(ValueError, "Discrepancia"):
          verify_engine(root, BoardSpec(5, 5, 3))
      self.assertEqual(list(root.rglob("*")), [])

  def test_closed_zone_neighbors_are_exactly_safe(self):
    observation = Observation(5, 5, 3, MappingProxyType({(2, 2): 0}),
                              (2, 2), "zone")
    result = ProbabilityEngine().calculate(observation)
    self.assertTrue(result.exact)
    protected = {(r, c) for r in range(1, 4) for c in range(1, 4)}
    closed = {(r, c) for r in range(5) for c in range(5)} - {(2, 2)}
    self.assertEqual(set(result.probabilities), closed)
    for cell in closed & protected:
      self.assertEqual(result.probabilities[cell], 0)
    for cell in closed - protected:
      self.assertEqual(result.probabilities[cell], Fraction(3, 16))

  def test_large_reference_rejected_before_writing(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      with patch("engine_commands.ProbabilityEngine", side_effect=AssertionError("calculó")):
        with self.assertRaisesRegex(ValueError, "bench-engine"):
          verify_engine(root, BoardSpec(8, 8, 10))
      self.assertEqual(list(root.rglob("*")), [])

  def test_api_rules_and_metadata_reject_invalid_values(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      spec = BoardSpec(5, 5, 3)
      for command in (bench_engine, verify_engine):
        for start, first in (("player", "center"), ("zone", "player"),
                             ("unknown", "random")):
          with self.subTest(command=command.__name__, start=start, first=first):
            with self.assertRaises(ValueError):
              command(root, spec, start, first)
      with self.assertRaises(ValueError):
        output_dir(root, spec, "zone", "player")
      self.assertEqual(list(root.rglob("*")), [])
      bad = root / "artifacts/boards/5x5-3/zone_player"
      bad.mkdir(parents=True)
      (bad / "result.json").write_text("{}")
      with self.assertRaisesRegex(ValueError, "Ruta de entorno inválida"):
        check_environment_metadata(root)

  def test_incremental_count_matches_previous_on_every_decision(self):
    cases = (("10x10-15", "cell", "center"), ("8x8-10", "cell", "random"),
             ("5x5-3", "zone", "center"))
    for board, start, first in cases:
      for seed in range(10):
        game = game_for_case(BoardSpec.parse(board), start, first, seed)
        while not game.finished:
          observation = game.observation()
          for limit in (200_000, 0, 10):
            expected = PreviousCountEngine(max_nodes=limit).calculate(observation)
            actual = ProbabilityEngine(max_nodes=limit).calculate(observation)
            self.assertEqual(actual, expected, (board, seed, limit))
          # La trayectoria usa siempre el motor sin límite reducido.
          result = ProbabilityEngine().calculate(observation)
          minimum = min(result.probabilities.values())
          game.reveal(*min(c for c, risk in result.probabilities.items() if risk == minimum))

  def test_clock_does_not_affect_exact_or_fallback_results(self):
    self.assertFalse(hasattr(probability, "monotonic"))
    observation = Observation(8, 8, 10, MappingProxyType({(3, 3): 1}),
                              (3, 3), "cell")
    for max_nodes, exact in ((200_000, True), (0, False)):
      engine = ProbabilityEngine(max_nodes=max_nodes)
      expected = engine.calculate(observation)
      with patch("time.monotonic", side_effect=(10 * i for i in range(10000))):
        self.assertEqual(engine.calculate(observation), expected)
      self.assertEqual(expected.exact, exact)
      self.assertEqual(engine.calculate(observation), expected)

  def test_node_limit_and_fallback_values(self):
    no_frontier = Observation(8, 8, 10, MappingProxyType({}), None, "cell")
    result = ProbabilityEngine(max_nodes=0).calculate(no_frontier)
    self.assertTrue(result.exact)
    self.assertEqual(result.nodes, 0)
    self.assertEqual(set(result.probabilities.values()), {Fraction(10, 64)})

    with_frontier = Observation(8, 8, 10, MappingProxyType({(3, 3): 1}),
                                (3, 3), "cell")
    result = ProbabilityEngine(max_nodes=0).calculate(with_frontier)
    self.assertFalse(result.exact)
    self.assertEqual(result.nodes, 1)
    self.assertEqual(result, ProbabilityEngine(max_nodes=0).calculate(with_frontier))
    self.assertEqual(result.probabilities[(3, 4)], Fraction(1, 8))
    self.assertEqual(result.probabilities[(0, 0)], Fraction(10, 63))

    overlapping = Observation(4, 4, 2, MappingProxyType({(0, 0): 1, (0, 1): 1}),
                              (0, 0), "cell")
    result = ProbabilityEngine(max_nodes=0).calculate(overlapping)
    self.assertFalse(result.exact)
    self.assertEqual(result.probabilities[(1, 0)], Fraction(1, 2))
    self.assertEqual(result.probabilities[(0, 2)], Fraction(1, 4))
    self.assertEqual(result.probabilities[(3, 3)], Fraction(2, 14))

  def test_incompatible_clue_and_closed_protected_neighbor(self):
    too_large = Observation(5, 5, 3, MappingProxyType({(2, 2): 9}),
                            (2, 2), "cell")
    with self.assertRaisesRegex(ValueError, "Pista incompatible"):
      ProbabilityEngine().calculate(too_large)
    impossible = Observation(5, 5, 3, MappingProxyType({(2, 2): 2}),
                             (2, 2), "zone")
    with self.assertRaisesRegex(ValueError, "Pista incompatible"):
      ProbabilityEngine().calculate(impossible)
    valid = Observation(5, 5, 3, MappingProxyType({(2, 2): 0}), (2, 2), "zone")
    result = ProbabilityEngine(max_nodes=0).calculate(valid)
    self.assertTrue(result.exact)
    self.assertEqual(result.probabilities[(2, 3)], 0)
    self.assertEqual(result.probabilities[(0, 0)], Fraction(3, 16))

  def test_minimum_risk_reaches_512_of_560(self):
    engine = ProbabilityEngine()
    wins = 0
    for layout in all_layouts():
      game = game_for_layout(layout)
      while not game.finished:
        result = engine.calculate(game.observation())
        self.assertTrue(result.exact)
        minimum = min(result.probabilities.values())
        cell = max((c for c, risk in result.probabilities.items() if risk == minimum),
                   key=lambda c: (sum(n not in game.opened for n in game.neighbors(c)), c))
        game.reveal(*cell)
      wins += game.won
    self.assertEqual(wins, 512)

  def test_mines_are_not_read_and_fallback_is_marked(self):
    game = game_for_seed(3)
    visible = game.observation()
    game.mines = object()  # La vista ya está capturada; el motor no recibe el juego.
    result = ProbabilityEngine().calculate(visible)
    self.assertTrue(result.exact)
    fallback = ProbabilityEngine(max_nodes=0).calculate(visible)
    self.assertFalse(fallback.exact)
    self.assertEqual(set(fallback.probabilities), set(result.probabilities))

  def test_benchmark_reports_targets_and_isolated_environment(self):
    with tempfile.TemporaryDirectory() as tmp:
      passes = {False: [], True: []}
      calculate = ProbabilityEngine.calculate
      def recorded(engine, observation):
        passes[tracemalloc.is_tracing()].append(observation)
        return calculate(engine, observation)
      with patch.object(ProbabilityEngine, "calculate", recorded):
        report = bench_engine(Path(tmp), BoardSpec(5, 5, 3), samples=5)
      self.assertTrue(passes[False])
      self.assertEqual(passes[False], passes[True])
      self.assertEqual(report["decisiones_limite_nodos"], 0)
      for key in ("p50_ms", "p95_ms", "p99_ms", "max_ms", "pico_bytes",
                  "fraccion_exacta", "objetivo_100ms_cumplido", "objetivo_64mb_cumplido"):
        self.assertIn(key, report)
      self.assertEqual(report["entorno"]["board_id"], "5x5-3")

  def test_mutations_break_reference(self):
    observation = Observation(5, 5, 3, MappingProxyType({(2, 2): 1}), (2, 2), "cell")
    expected = brute_probabilities(observation)
    engine = ProbabilityEngine()
    with patch.object(engine, "_components", return_value=[]):
      self.assertNotEqual(engine.calculate(observation).probabilities, expected)
    original_combine = engine._combine
    def wrong_mine_count(components, interior, mines):
      return original_combine(components, interior, mines + 1)
    with patch.object(engine, "_combine", side_effect=wrong_mine_count):
      self.assertNotEqual(engine.calculate(observation).probabilities, expected)
    def wrong_interior(components, interior, mines):
      result = original_combine(components, interior, mines)
      result[next(iter(interior))] = Fraction(0)
      return result
    with patch.object(engine, "_combine", side_effect=wrong_interior):
      self.assertNotEqual(engine.calculate(observation).probabilities, expected)
