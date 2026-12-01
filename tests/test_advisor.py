"""Contrato público y deducciones verificadas desde observaciones."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

import main
from adaptive_game import BoardSpec, Observation
from advisor import analizar, observacion_desde_json, pista, recomendar
from boards import VALIDATION_SEEDS, game_for_board_seed
from probability import ProbabilityEngine


def payload(obs):
  return {"schema_version": 1, "rows": obs.rows, "cols": obs.cols, "mines": obs.mines,
          "start": obs.start, "first_click": list(obs.first_click) if obs.first_click else None,
          "opened": [[*cell, n] for cell, n in sorted(obs.opened.items())]}


def adjacent(obs, cell):
  return {(cell[0] + r, cell[1] + c) for r in (-1, 0, 1) for c in (-1, 0, 1)
          if (r or c) and 0 <= cell[0] + r < obs.rows and 0 <= cell[1] + c < obs.cols}


class AdvisorTest(unittest.TestCase):
  def verify_explanation(self, obs, advice, risk):
    cell = tuple(advice["casilla"])
    self.assertEqual(Fraction(advice["p_mina"]), risk[cell])
    clues = advice["explicacion"]["pistas"]
    for r, c, n in clues:
      self.assertEqual(obs.opened[(r, c)], n)
    rule = advice["explicacion"]["regla"]
    known = {c for c, p in risk.items() if p == 1}
    closed = set(risk)
    if advice["tipo"] == "deduccion":
      self.assertEqual(risk[cell], 0)
    else:
      self.assertEqual(rule, "menor_riesgo")
      self.assertEqual(cell, min(risk, key=lambda c: (risk[c], c)))
    if rule == "zona_inicial":
      self.assertEqual(obs.start, "zone")
      self.assertIn(cell, {obs.first_click} | adjacent(obs, obs.first_click))
    elif rule == "pista_cumplida":
      self.assertTrue(any(cell in adjacent(obs, (r, c)) and
                          len(adjacent(obs, (r, c)) & known) == n for r, c, n in clues))
      if "pista llena" in advice["explicacion"]["texto"]:
        self.assertTrue(any(len(adjacent(obs, (r, c)) & closed) == n and n > 0
                            for r, c, n in clues))
    elif rule == "par_de_pistas":
      a, b = clues
      ca, cb = adjacent(obs, tuple(a[:2])) & closed, adjacent(obs, tuple(b[:2])) & closed
      ua, ub = ca - known, cb - known
      valid = ((ua < ub and cell in ub - ua) or (ub < ua and cell in ua - ub))
      self.assertTrue(valid)
      self.assertEqual(a[2] - len(ca & known), b[2] - len(cb & known))
    elif rule == "conteo_global":
      self.assertEqual(risk[cell], 0)

  def test_handmade_states_without_game_cover_rules(self):
    cases = HANDMADE_CASES
    for name, data in cases.items():
      obs = Observation(data["rows"], data["cols"], data["mines"],
                        MappingProxyType({(r, c): n for r, c, n in data["opened"]}),
                        tuple(data["first_click"]), data["start"])
      advice = recomendar(obs)
      expected = "pista_cumplida" if name == "pista_llena" else name
      self.assertEqual(advice["explicacion"]["regla"], expected)
      if name == "pista_llena":
        self.assertIn("pista llena", advice["explicacion"]["texto"])
      self.verify_explanation(obs, advice, ProbabilityEngine().calculate(obs).probabilities)
    zone = Observation(5, 5, 3, MappingProxyType({(2, 2): 0}), (2, 2), "zone")
    self.assertEqual(recomendar(zone)["explicacion"]["regla"], "zona_inicial")
    self.assertIn("(2, 2)", recomendar(zone)["explicacion"]["texto"])

  def test_json_boundary_rejects_invalid_input(self):
    base = payload(Observation(5, 5, 3, MappingProxyType({}), None, "cell"))
    invalid = [None, [], {**base, "mine_positions": []}, {**base, "minas": []}]
    for key in base:
      value = base.copy()
      del value[key]
      invalid.append(value)
    for key, values in {"schema_version": [0, 2, True, "1"],
                        "rows": [True, 3, 13, 5.0], "cols": [-1, "5"],
                        "mines": [[], True, 0, 100], "start": ["player", [], None],
                        "first_click": [[-1, 0], [0, 5], [True, 1], [1], "1,1"],
                        "opened": [None, {}, [[0, 0, 9]], [[0, 0, -1]],
                                   [[0, 0, True]], [[5, 0, 1]], [[0, 0, 0], [0, 0, 0]],
                                   [[0, 0]], [[0, 0, 8]]]} .items():
      invalid.extend({**base, key: value} for value in values)
    invalid.append({**base, "start": "zone", "first_click": [2, 2],
                    "opened": [[2, 2, 1]]})
    for data in invalid:
      with self.subTest(data=data), self.assertRaises(ValueError):
        observacion_desde_json(data)
    self.assertEqual(observacion_desde_json(base).opened, {})
    for function in (analizar, recomendar, pista):
      with self.assertRaises(ValueError):
        function(base)

  def test_approximate_guess_is_explicit_and_hint_abstains(self):
    from probability import RiskResult
    obs = Observation(4, 4, 1, MappingProxyType({}), None, "cell")
    with patch("advisor.ProbabilityEngine.calculate",
               return_value=RiskResult({(0, 0): Fraction(1, 2)}, False, 1)):
      advice = recomendar(obs)
      self.assertIn("aproximado", advice["explicacion"]["texto"])
      self.assertIn("50.00 %", advice["explicacion"]["texto"])
      self.assertEqual(pista(obs), {"schema_version": 1, "casilla": None,
        "texto": "No hay ninguna casilla segura con lo que se ve; toca arriesgar."})
    finished = Observation(4, 4, 1, MappingProxyType({(r, c): 0 for r in range(4)
                            for c in range(4)}), None, "cell")
    with self.assertRaises(ValueError):
      recomendar(finished)

  def test_validation_games_have_safe_deductions_and_verified_explanations(self):
    cases = [(board, "cell", 200) for board in ("5x5-3", "6x6-6", "8x8-10", "10x10-15")]
    cases += [("6x6-6", "zone", 50), ("4x7-5", "cell", 50)]
    for board, start, count in cases:
      for seed in range(VALIDATION_SEEDS.start, VALIDATION_SEEDS.start + count):
        game = game_for_board_seed(BoardSpec.parse(board), start, "center", seed)
        while not game.finished:
          obs = game.observation()
          advice = recomendar(obs)
          self.assertEqual(advice, recomendar(obs))
          self.assertEqual(json.loads(json.dumps(advice)), advice)
          restored = observacion_desde_json(json.loads(json.dumps(payload(obs))))
          self.assertEqual(restored, obs)
          self.assertEqual(recomendar(restored), advice)
          analysis = analizar(obs)
          self.assertEqual(analizar(restored), analysis)
          self.assertEqual(json.loads(json.dumps(analysis)), analysis)
          risk = { (x["fila"], x["columna"]): Fraction(x["p_mina"])
                   for x in analysis["casillas"] }
          self.verify_explanation(obs, advice, risk)
          hint = pista(obs)
          self.assertEqual(pista(restored), hint)
          if advice["tipo"] == "deduccion":
            self.assertNotIn(tuple(advice["casilla"]), game.mines)
            self.assertEqual(hint, advice)
            self.assertNotIn(tuple(hint["casilla"]), game.mines)
          else:
            self.assertIsNone(hint["casilla"])
          game.reveal(*advice["casilla"])

  def test_demo_is_deterministic_and_writes_nothing(self):
    with tempfile.TemporaryDirectory() as tmp:
      outputs = []
      for _ in range(2):
        with patch.object(main, "ROOT", Path(tmp)), \
             patch.object(sys, "argv", ["main.py", "demo-advisor", "--board=6x6-6",
                                        "--seed=42"]), \
             contextlib.redirect_stdout(io.StringIO()) as output:
          main.main()
        outputs.append(output.getvalue())
      self.assertEqual(outputs[0], outputs[1])
      self.assertIn("inicio cell, primer clic center", outputs[0])
      self.assertEqual(list(Path(tmp).rglob("*")), [])


HANDMADE_CASES = { 'conteo_global': { 'cols': 5,
                     'first_click': [2, 2],
                     'mines': 3,
                     'opened': [[0, 0, 1], [0, 2, 2], [1, 0, 2], [2, 2, 2]],
                     'rows': 5,
                     'schema_version': 1,
                     'start': 'cell'},
  'menor_riesgo': { 'cols': 5,
                    'first_click': [2, 2],
                    'mines': 3,
                    'opened': [ [1, 0, 1],
                                [1, 1, 2],
                                [1, 2, 2],
                                [1, 3, 2],
                                [1, 4, 1],
                                [2, 0, 0],
                                [2, 1, 0],
                                [2, 2, 0],
                                [2, 3, 0],
                                [2, 4, 0],
                                [3, 0, 0],
                                [3, 1, 0],
                                [3, 2, 0],
                                [3, 3, 0],
                                [3, 4, 0],
                                [4, 0, 0],
                                [4, 1, 0],
                                [4, 2, 0],
                                [4, 3, 0],
                                [4, 4, 0]],
                    'rows': 5,
                    'schema_version': 1,
                    'start': 'cell'},
  'par_de_pistas': { 'cols': 5,
                     'first_click': [2, 2],
                     'mines': 3,
                     'opened': [ [0, 0, 1],
                                 [0, 2, 1],
                                 [0, 3, 0],
                                 [0, 4, 0],
                                 [1, 2, 1],
                                 [1, 3, 0],
                                 [1, 4, 0],
                                 [2, 2, 1],
                                 [2, 3, 1],
                                 [2, 4, 1]],
                     'rows': 5,
                     'schema_version': 1,
                     'start': 'cell'},
  'pista_cumplida': { 'cols': 5,
                      'first_click': [2, 2],
                      'mines': 3,
                      'opened': [ [0, 0, 0],
                                  [0, 1, 1],
                                  [0, 3, 1],
                                  [0, 4, 0],
                                  [1, 0, 1],
                                  [1, 1, 2],
                                  [1, 3, 1],
                                  [1, 4, 0],
                                  [2, 2, 1],
                                  [2, 3, 2],
                                  [2, 4, 1]],
                      'rows': 5,
                      'schema_version': 1,
                      'start': 'cell'},
  'pista_llena': { 'cols': 5,
                   'first_click': [2, 2],
                   'mines': 3,
                   'opened': [ [0, 0, 1],
                               [1, 0, 1],
                               [1, 1, 2],
                               [1, 2, 2],
                               [1, 3, 2],
                               [1, 4, 1],
                               [2, 0, 0],
                               [2, 1, 0],
                               [2, 2, 0],
                               [2, 3, 0],
                               [2, 4, 0],
                               [3, 0, 0],
                               [3, 1, 0],
                               [3, 2, 0],
                               [3, 3, 0],
                               [3, 4, 0],
                               [4, 0, 0],
                               [4, 1, 0],
                               [4, 2, 0],
                               [4, 3, 0],
                               [4, 4, 0]],
                   'rows': 5,
                   'schema_version': 1,
                   'start': 'cell'}}
