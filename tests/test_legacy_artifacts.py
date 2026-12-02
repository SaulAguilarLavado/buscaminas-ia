"""Protege los resultados publicados del experimento 5x5."""

import json
import subprocess
import shutil
import unittest
from hashlib import sha256
from pathlib import Path

from rl_agent import demo_agent


ROOT = Path(__file__).resolve().parents[1]


class LegacyArtifactsTest(unittest.TestCase):
  def test_seed_42_demo_matches_reference(self):
    expected = (ROOT / "docs/demo_agent_seed_42.txt").read_text()
    self.assertEqual(demo_agent(ROOT, 42) + "\n", expected)

  def test_published_artifacts_match_manifest(self):
    manifest = json.loads((ROOT / "docs/legacy_5x5_manifest.json").read_text())
    self.assertEqual(manifest["entorno"], {
      "board_id": "5x5-3", "start": "zone", "first_click": "center"
    })
    self.assertEqual(len(manifest["archivos"]), 15)
    for name, expected in manifest["archivos"].items():
      with self.subTest(name=name):
        self.assertEqual(sha256((ROOT / name).read_bytes()).hexdigest(), expected)

  def test_tracked_file_list_matches_manifest(self):
    if not (ROOT / ".git").exists() or shutil.which("git") is None:
      self.skipTest("Comparación git omitida: no hay repositorio o ejecutable git")
    manifest = json.loads((ROOT / "docs/legacy_5x5_manifest.json").read_text())
    tracked = subprocess.check_output(
      ["git", "ls-files", "artifacts"], cwd=ROOT, text=True).splitlines()
    # Los resultados por entorno (artifacts/boards/**) también están versionados.
    legacy = {name for name in tracked if not name.startswith("artifacts/boards/")}
    self.assertEqual(set(manifest["archivos"]), legacy)
