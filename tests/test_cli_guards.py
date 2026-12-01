"""Opciones futuras no deben activar generadores legados por accidente."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import main


class CliGuardTest(unittest.TestCase):
  def test_engine_commands_write_only_in_temporary_board_paths(self):
    with tempfile.TemporaryDirectory() as tmp:
      with patch.object(main, "ROOT", main.Path(tmp)):
        for command, option in (("bench-engine", "--board=5x5-3"),
                                ("verify-engine", "--board=5x5-3")):
          with self.subTest(command=command), \
               patch.object(sys, "argv", ["main.py", command, option]), \
               contextlib.redirect_stdout(io.StringIO()) as output:
            main.main()
          self.assertEqual(json.loads(output.getvalue())["entorno"]["board_id"], "5x5-3")
      self.assertTrue((main.Path(tmp) / "artifacts/boards/5x5-3/zone_center"
                       / "verify_engine.json").exists())

  def test_agent_and_engine_commands_reject_levels_without_writing(self):
    commands = ("train-agent", "demo-agent", "evaluate-agent", "report-charts",
                "bench-engine", "verify-engine")
    with tempfile.TemporaryDirectory() as tmp:
      root = main.Path(tmp)
      for command in commands:
        with self.subTest(command=command), patch.object(main, "ROOT", root), \
             patch.object(sys, "argv", ["main.py", command, "--level=2"]), \
             contextlib.redirect_stderr(io.StringIO()) as stderr:
          with self.assertRaises(SystemExit) as error:
            main.main()
          self.assertEqual(error.exception.code, 2)
          self.assertIn("--level solo está disponible en play", stderr.getvalue())
      self.assertEqual(list(root.rglob("*")), [])

  def test_empty_board_rejected_before_play(self):
    with patch.object(sys, "argv", ["main.py", "play", "--board="]), \
         patch.object(main, "play", side_effect=AssertionError), \
         contextlib.redirect_stderr(io.StringIO()) as stderr:
      with self.assertRaises(SystemExit) as error:
        main.main()
    self.assertEqual(error.exception.code, 2)
    self.assertIn("Formato de tablero inválido", stderr.getvalue())

  def test_board_and_level_rejected_before_any_command_runs(self):
    commands = ("prepare", "train",
                "verify-optimal", "compare-policies", "probe-early")
    for command in commands:
      for option in ("--board=6x6-6", "--level=2"):
        with self.subTest(command=command, option=option):
          with patch.object(sys, "argv", ["main.py", command, option]), \
               patch.object(main, "run_training", side_effect=AssertionError), \
               patch.object(main, "train_classifier", side_effect=AssertionError), \
               patch.object(main, "prepare_dataset", side_effect=AssertionError), \
               patch.object(main, "verify_optimal", side_effect=AssertionError), \
               patch.object(main, "compare_policies", side_effect=AssertionError), \
               patch.object(main, "run_early_probe", side_effect=AssertionError), \
               patch.object(main, "demo_agent", side_effect=AssertionError), \
               contextlib.redirect_stderr(io.StringIO()) as stderr:
            with self.assertRaises(SystemExit) as error:
              main.main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn("no admite --board ni --level", stderr.getvalue())

  def test_new_agent_and_legacy_option_guards_do_not_write(self):
    cases = (("train-agent", "--board=4x7-5", "--first-click=player"),
             ("demo-agent", "--board=4x7-5", "--first-click=player"),
             ("train-agent", "--board=4x7-5", "--level=2"),
             ("report-charts", "--start=cell"),
             ("compare-policies", "--first-click=random"))
    with tempfile.TemporaryDirectory() as tmp:
      root = main.Path(tmp)
      with patch.object(main, "ROOT", root):
        for case in cases:
          with self.subTest(case=case), patch.object(sys, "argv", ["main.py", *case]), \
               contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
              main.main()
            self.assertEqual(error.exception.code, 2)
      self.assertEqual(list(root.rglob("*")), [])
