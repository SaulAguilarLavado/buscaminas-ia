"""Persistencia y validación de tablas Q por entorno."""

import json
from math import isfinite
from hashlib import sha256
from pathlib import Path

from adaptive_game import BoardSpec
from engine_commands import environment, output_dir

FEATURE_VERSION = "v1"
SOURCE_FILES = ("adaptive_game.py", "boards.py", "engine_commands.py", "main.py",
                "probability.py", "rl_agent.py", "model_io.py")


def _validate_values(values: object) -> dict[str, float]:
  """Acepta solo claves de estado y valores Q numéricos finitos."""
  if not isinstance(values, dict) or any(
      not isinstance(key, str) or isinstance(value, bool) or
      not isinstance(value, (int, float)) or
      isinstance(value, float) and not isfinite(value)
      for key, value in values.items()):
    raise ValueError("Valores Q inválidos: usa dict[str, número finito]")
  return values


def is_legacy(spec: BoardSpec, start: str, first_click: str) -> bool:
  """Identifica el entorno publicado del agente 5x5."""
  return (spec.board_id, start, first_click) == ("5x5-3", "zone", "center")


def source_hash(root: Path) -> str:
  """Resume el código relevante sin depender del historial de Git."""
  digest = sha256()
  for name in SOURCE_FILES:
    digest.update(name.encode())
    digest.update((root / name).read_bytes())
  return digest.hexdigest()


def save_model(root: Path, spec: BoardSpec, start: str, first_click: str,
               values: dict[str, float], episodes: int, seed: int,
               hyperparameters: dict) -> Path:
  """Guarda una tabla nueva y su tarjeta verificable en su entorno."""
  if episodes < 1:
    raise ValueError("episodes debe ser positivo")
  identifier = environment(spec, start, first_click)
  table = {"entorno": identifier, "feature_version": FEATURE_VERSION,
           "valores": values}
  raw = (json.dumps(table, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
  card = {"entorno": identifier, "feature_version": FEATURE_VERSION,
          "hiperparametros": hyperparameters, "semillas": {"base": seed,
          "rango_entrenamiento": [0, 1_000_000]}, "episodios": episodes,
          "codigo_sha256": source_hash(Path(__file__).resolve().parent),
          "tabla_sha256": sha256(raw).hexdigest()}
  directory = output_dir(root, spec, start, first_click)
  path = directory / "q_values.json"
  path.write_bytes(raw)
  (directory / "model_card.json").write_text(
    json.dumps(card, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
  return path


def load_model(root: Path, spec: BoardSpec, start: str,
               first_click: str) -> dict[str, float]:
  """Carga el modelo pedido y rechaza cambios de entorno, tabla o rasgos."""
  identifier = environment(spec, start, first_click)
  if is_legacy(spec, start, first_click):
    path = root / "artifacts/rl_q_values.json"
    values = json.loads(path.read_text())
    if not isinstance(values, dict) or "entorno" in values:
      raise ValueError("Tabla Q legada inválida")
    return _validate_values(values)
  directory = root / "artifacts/boards" / spec.board_id / f"{start}_{first_click}"
  path = directory / "q_values.json"
  raw = path.read_bytes()
  table = json.loads(raw)
  card = json.loads((directory / "model_card.json").read_text())
  if table.get("entorno") != identifier or card.get("entorno") != identifier:
    raise ValueError("El entorno del modelo no coincide con el solicitado")
  if (table.get("feature_version") != FEATURE_VERSION or
      card.get("feature_version") != FEATURE_VERSION):
    raise ValueError("Versión de rasgos desconocida")
  if card.get("tabla_sha256") != sha256(raw).hexdigest():
    raise ValueError("Hash de la tabla Q incorrecto")
  return _validate_values(table.get("valores"))
