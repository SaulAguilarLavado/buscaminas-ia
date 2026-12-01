"""Comandos de medición del motor sobre observaciones visibles."""

import json
import tracemalloc
from hashlib import sha256
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path
from random import Random
from time import perf_counter

from adaptive_game import BoardSpec, Minesweeper
from probability import ProbabilityEngine, neighbors


def environment(spec: BoardSpec, start: str, first_click: str) -> dict:
  """Identifica las reglas de un resultado nuevo."""
  validate_rules(start, first_click)
  result = {"board_id": spec.board_id, "start": start,
            "first_click": first_click, "schema_version": 2}
  if first_click == "random":
    result["first_click_rule"] = "uniforme, derivada de la semilla del tablero"
  return result


def validate_rules(start: str, first_click: str) -> None:
  """Rechaza reglas que los comandos no pueden ejecutar."""
  if start not in {"cell", "zone"} or first_click not in {"center", "random"}:
    raise ValueError("Usa start=cell|zone y first_click=center|random")


def output_dir(root: Path, spec: BoardSpec, start: str, first_click: str) -> Path:
  """Aísla las salidas nuevas de los artefactos publicados."""
  validate_rules(start, first_click)
  path = root / "artifacts/boards" / spec.board_id / f"{start}_{first_click}"
  path.mkdir(parents=True, exist_ok=True)
  return path


def check_environment_metadata(root: Path) -> int:
  """Comprueba que toda salida nueva identifique su entorno y ubicación."""
  base = root / "artifacts/boards"
  checked = 0
  if not base.exists():
    return checked
  for path in base.rglob("*"):
    if not path.is_file():
      continue
    relative = path.relative_to(base)
    if len(relative.parts) < 3:
      raise ValueError(f"Ruta de entorno incompleta: {relative}")
    board_id, regime = relative.parts[:2]
    start, separator, first_click = regime.partition("_")
    if not separator or start not in {"cell", "zone"} or first_click not in {
        "center", "random"}:
      raise ValueError(f"Ruta de entorno inválida: {relative}")
    try:
      expected = environment(BoardSpec.parse(board_id), start, first_click)
    except ValueError as error:
      raise ValueError(f"Ruta de entorno inválida: {relative}") from error
    if path.suffix == ".json":
      data = json.loads(path.read_text())
      if data.get("entorno") != expected:
        raise ValueError(f"Entorno faltante o incorrecto: {relative}")
    elif path.suffix == ".csv":
      meta = path.with_name(path.name + ".meta.json")
      if not meta.is_file():
        raise ValueError(f"Metadatos CSV faltantes: {relative}")
      data = json.loads(meta.read_text())
      if data.get("entorno") != expected or data.get("sha256") != sha256(path.read_bytes()).hexdigest():
        raise ValueError(f"Metadatos CSV incorrectos: {relative}")
    elif path.suffix == ".png":
      manifest = path.parent / "charts_manifest.json"
      if not manifest.is_file():
        raise ValueError(f"Manifiesto PNG faltante: {relative}")
      chart = json.loads(manifest.read_text()).get("figuras", {}).get(path.name, {})
      if chart.get("entorno") != expected:
        raise ValueError(f"Entorno PNG incorrecto: {relative}")
    else:
      raise ValueError(f"Tipo de archivo nuevo no reconocido: {relative}")
    checked += 1
  return checked


def game_for_case(spec: BoardSpec, start: str, first_click: str,
                  seed: int) -> Minesweeper:
  """Crea un tablero con reglas explícitas para medir el motor."""
  validate_rules(start, first_click)
  game = Minesweeper.from_spec(spec, seed, safe_start=start == "zone")
  first = ((spec.rows // 2, spec.cols // 2) if first_click == "center" else
           (Random(seed).randrange(spec.rows), Random(seed + 1).randrange(spec.cols)))
  game.reveal(*first)
  return game


def _percentile(values: list[float], p: float) -> float:
  ordered = sorted(values)
  return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * p))]


def bench_engine(root: Path, spec: BoardSpec, start: str = "zone",
                 first_click: str = "center", samples: int = 40) -> dict:
  """Mide latencia, memoria y frecuencia de cálculo exacto."""
  if samples < 1:
    raise ValueError("samples debe ser positivo")
  validate_rules(start, first_click)
  engine = ProbabilityEngine()
  timings = []
  exact = 0
  for memory_pass in (False, True):
    if memory_pass:
      tracemalloc.start()
    try:
      for seed in range(samples):
        game = game_for_case(spec, start, first_click, seed)
        while not game.finished:
          start_time = perf_counter()
          result = engine.calculate(game.observation())
          if not memory_pass:
            timings.append((perf_counter() - start_time) * 1000)
            exact += result.exact
          minimum = min(result.probabilities.values())
          game.reveal(*min(c for c, risk in result.probabilities.items()
                           if risk == minimum))
      if memory_pass:
        _, peak = tracemalloc.get_traced_memory()
    finally:
      if memory_pass:
        tracemalloc.stop()
  report = {"entorno": environment(spec, start, first_click),
            "muestras": samples, "decisiones": len(timings),
            "p50_ms": _percentile(timings, 0.5),
            "p95_ms": _percentile(timings, 0.95),
            "p99_ms": _percentile(timings, 0.99), "max_ms": max(timings),
            "pico_bytes": peak, "fraccion_exacta": exact / len(timings),
            "decisiones_limite_nodos": len(timings) - exact,
            "objetivo_100ms_cumplido": _percentile(timings, 0.95) <= 100,
            "objetivo_64mb_cumplido": peak < 64 * 1024 * 1024}
  path = output_dir(root, spec, start, first_click) / "bench_engine.json"
  path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
  return report


def verify_engine(root: Path, spec: BoardSpec, start: str = "zone",
                  first_click: str = "center") -> dict:
  """Comprueba las probabilidades del motor contra una referencia exacta."""
  validate_rules(start, first_click)
  first = (spec.rows // 2, spec.cols // 2) if first_click == "center" else (0, 0)
  protected = {first}
  if start == "zone":
    protected |= neighbors(first, spec.rows, spec.cols)
  possible = comb(spec.rows * spec.cols - len(protected), spec.mines)
  if possible > 2_000_000:
    raise ValueError("Referencia por fuerza bruta demasiado grande; usa bench-engine")
  engine = ProbabilityEngine()
  target = 5000 if spec.board_id == "5x5-3" and start == "zone" else 200
  seen = set()
  first_clicks = set()
  calls = 0
  seed = 0
  while len(seen) < target:
    if seed > 100_000:
      raise ValueError(f"Solo se alcanzaron {len(seen)} estados distintos")
    game = game_for_case(spec, start, first_click, seed)
    rng = Random(seed + 23_117)
    random_safe = seed % 3 != 0
    belief = None
    if spec.board_id == "5x5-3" and start == "zone" and first_click == "center":
      from rl_agent import Belief
      belief = Belief(game)
    seed += 1
    while not game.finished:
      observation = game.observation()
      key = (observation.first_click, tuple(sorted(observation.opened.items())))
      first_clicks.add(observation.first_click)
      calls += 1
      result = engine.calculate(observation)
      if not result.exact:
        raise ValueError("El motor usó respaldo durante la verificación")
      if key not in seen:
        if belief:
          reference = {
            cell: Fraction(sum(bool(mask & belief.bit[cell]) for mask in belief.layouts),
                           len(belief.layouts))
            for cell in belief.probabilities()
          }
        else:
          reference = brute_probabilities(observation)
        for cell, probability in reference.items():
          if result.probabilities[cell] != probability:
            raise ValueError(f"Discrepancia de riesgo en {cell}")
        seen.add(key)
      lowest = min(result.probabilities.values())
      if random_safe:
        safe = sorted(c for c in result.probabilities if c not in game.mines)
        cell = rng.choice(safe)
      else:
        cell = max((c for c, p in result.probabilities.items() if p == lowest),
                   key=lambda c: (sum(n not in game.opened for n in game.neighbors(c)), c))
      game.reveal(*cell)
      if belief:
        belief.update()
      if len(seen) >= target:
        break
  report = {"entorno": environment(spec, start, first_click),
            "estados_verificados": len(seen), "estados_distintos": len(seen),
            "llamadas_al_motor": calls,
            "primeros_clics_distintos": len(first_clicks), "discrepancias": 0}
  path = output_dir(root, spec, start, first_click) / "verify_engine.json"
  path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
  return report


def brute_probabilities(observation) -> dict:
  """Referencia pequeña: enumera distribuciones solo para verificar."""
  cells = {(r, c) for r in range(observation.rows) for c in range(observation.cols)}
  opened = set(observation.opened)
  protected = {observation.first_click} if observation.first_click else set()
  if observation.start == "zone" and observation.first_click:
    protected |= neighbors(observation.first_click, observation.rows, observation.cols)
  free = sorted(cells - protected)
  closed = cells - opened
  counts = {cell: 0 for cell in closed}
  valid = 0
  clues = [(neighbors(cell, observation.rows, observation.cols), number)
           for cell, number in observation.opened.items()]
  for layout in combinations(free, observation.mines):
    mines = set(layout)
    if mines & opened or any(len(mines & near) != number for near, number in clues):
      continue
    valid += 1
    for cell in mines:
      counts[cell] += 1
  if not valid:
    raise ValueError("Observación sin distribuciones compatibles")
  return {cell: Fraction(count, valid) for cell, count in counts.items()}
