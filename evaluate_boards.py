"""Evaluación reproducible y curva de aprendizaje por entorno."""

import csv
import io
import json
from hashlib import sha256
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

from adaptive_game import BoardSpec
from advisor import recomendar
from boards import (TEST_SEEDS, TRAIN_SEEDS, VALIDATION_SEEDS,
                    game_for_board_seed, validate_training_seed)
from engine_commands import environment, output_dir
from model_io import is_legacy, load_model, save_model
from probability import ProbabilityEngine, neighbors
from rl_agent import (ALPHA, GAMMA, choose, epsilon_at, state_key,
                      train_game_episode)

POLICIES = ("aleatoria", "solo_logica", "probabilidad_minima",
            "q_sin_entrenar", "q_entrenada")
LEVEL_POLICIES = ("asesor", "minimo_mas_vecinas")
# Políticas y nombre de salida permitidos por conjunto de semillas.
LEVEL_SPLITS = {"validation": (VALIDATION_SEEDS, LEVEL_POLICIES, "level_selection"),
                "test": (TEST_SEEDS, ("aleatoria", "solo_logica", "probabilidad_minima",
                                      "asesor"), "level_comparison")}
EARLY = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 50, 75,
         100, 150, 200, 300, 400, 500)


def validate_seed_range(first: int, count: int, allowed: range) -> None:
  """Impide cruzar los conjuntos reservados de semillas."""
  if count < 1 or first not in allowed or first + count > allowed.stop:
    raise ValueError(f"Semillas fuera del rango [{allowed.start}, {allowed.stop})")


def wilson(wins: int, total: int) -> tuple[float, float]:
  """Intervalo bilateral de Wilson al 95 %."""
  if total < 1 or not 0 <= wins <= total:
    raise ValueError("Conteos de victorias inválidos")
  z = 1.959963984540054
  p = wins / total
  center = (p + z * z / (2 * total)) / (1 + z * z / total)
  radius = (z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) /
            (1 + z * z / total))
  return max(0.0, min(p, center - radius)), min(1.0, max(p, center + radius))


def paired(wins: list[bool], reference: list[bool]) -> dict:
  """Diferencia pareada e IC por remuestreo de tableros con semilla fija."""
  if not wins or len(wins) != len(reference):
    raise ValueError("Resultados pareados incompatibles")
  deltas = [int(a) - int(b) for a, b in zip(wins, reference)]
  rng = Random(2024)
  estimates = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(1000))
  return {"diferencia": mean(deltas), "ic95": [estimates[25], estimates[974]],
          "gana_solo_politica": deltas.count(1),
          "gana_solo_referencia": deltas.count(-1)}


def play_policy(spec: BoardSpec, start: str, first_click: str, board_seed: int,
                policy: str, values: dict[str, float] | None = None,
                tie_seed: int = 0, engine: ProbabilityEngine | None = None) -> dict:
  """Juega una partida; la política ve únicamente la observación."""
  if policy not in POLICIES + LEVEL_POLICIES:
    raise ValueError("Política desconocida")
  game = game_for_board_seed(spec, start, first_click, board_seed)
  rng = Random(tie_seed)
  engine = engine or ProbabilityEngine()
  moves = guesses = non_exact = decisions = 0
  timings = []
  while not game.finished:
    began = perf_counter()
    result = engine.calculate(game.observation())
    risk = result.probabilities
    cells = list(risk)
    if not cells:
      break
    guesses += min(risk.values()) > 0
    non_exact += not result.exact
    decisions += 1
    if policy == "probabilidad_minima":
      candidates = [cell for cell in cells if risk[cell] == min(risk.values())]
      cell = rng.choice(candidates)
    elif policy == "solo_logica":
      cell = rng.choice([c for c in cells if risk[c] == 0] or cells)
    elif policy in LEVEL_POLICIES:
      cell = level_choice(policy, game.observation(), risk)
    elif policy in {"q_sin_entrenar", "q_entrenada"}:
      states = {c: state_key(game, c, float(risk[c])) for c in cells}
      cell = choose(states, values if policy == "q_entrenada" and values else {}, rng, 0.0)
    else:
      cell = rng.choice(cells)
    timings.append((perf_counter() - began) * 1000)
    game.reveal(*cell)
    moves += 1
  return {"victoria": game.won, "jugadas": moves, "adivinanzas_forzadas": guesses,
          "decisiones_no_exactas": non_exact, "decisiones": decisions,
          "tiempos_ms": timings}


def level_choice(policy: str, observation, risk: dict) -> tuple[int, int]:
  """Casilla del asesor o de su variante; solo recibe la observación y su riesgo."""
  advice = recomendar(observation)
  if policy == "asesor" or advice["tipo"] == "deduccion":
    return tuple(advice["casilla"])
  lowest = min(risk.values())
  def closed(cell):
    return sum(n not in observation.opened
               for n in neighbors(cell, observation.rows, observation.cols))
  return min((c for c in risk if risk[c] == lowest), key=lambda c: (-closed(c), c))


def evaluate_levels(root: Path, spec: BoardSpec, start: str, first_click: str,
                    policies: tuple[str, ...], boards: int, tie_seed: int = 0, *,
                    first_seed: int, seeds_range: range, name: str) -> dict:
  """Compara políticas de nivel en validación (selección) o prueba (final)."""
  split = next((key for key, (seeds, allowed, output) in LEVEL_SPLITS.items()
                if seeds_range == seeds and name == output and
                len(policies) == len(allowed) and set(policies) == set(allowed)), None)
  if split is None:
    raise ValueError("Combinación de semillas, políticas y nombre no permitida")
  validate_seed_range(first_seed, boards, seeds_range)
  identifier = environment(spec, start, first_click)
  directory = root / "artifacts/boards" / spec.board_id / f"{start}_{first_click}"
  paths = [directory / f"{name}.json", directory / f"{name}_games.csv"]
  if any(path.exists() for path in paths + [paths[1].with_name(paths[1].name + ".meta.json")]):
    raise ValueError(f"Ya existe {name} para {spec.board_id}/{start}_{first_click}")
  reference = "probabilidad_minima"
  measured = tuple(policies) + (() if reference in policies else (reference,))
  engine = ProbabilityEngine()
  records, results = [], {}
  for policy in measured:
    games = []
    for seed in range(first_seed, first_seed + boards):
      item = play_policy(spec, start, first_click, seed, policy, None, tie_seed, engine)
      item.pop("tiempos_ms")
      games.append(item)
      records.append({"semilla_tablero": seed, "politica": policy, **item})
    wins = sum(x["victoria"] for x in games)
    results[policy] = {"victorias": wins, "partidas": boards, "tasa": wins / boards,
                       "wilson95": list(wilson(wins, boards)),
                       "jugadas_media": mean(x["jugadas"] for x in games),
                       "adivinanzas_media": mean(x["adivinanzas_forzadas"] for x in games),
                       "fraccion_con_adivinanza": mean(bool(x["adivinanzas_forzadas"])
                                                      for x in games),
                       "decisiones_no_exactas": sum(x["decisiones_no_exactas"] for x in games),
                       "decisiones": sum(x["decisiones"] for x in games),
                       "resultados": [x["victoria"] for x in games]}
  base = results[reference]["resultados"]
  for policy in policies:
    results[policy]["diferencia_pareada"] = paired(results[policy]["resultados"], base)
  selection = (paired(results["minimo_mas_vecinas"]["resultados"],
                      results["asesor"]["resultados"]) if split == "validation" else None)
  for policy in measured:
    del results[policy]["resultados"]
  report = {"entorno": identifier, "split": split, "semillas": [first_seed, first_seed + boards],
            "semilla_desempate": tie_seed, "referencia_pareada": reference,
            "politicas": {policy: results[policy] for policy in policies}}
  if selection is not None:
    report["seleccion_minimo_mas_vecinas_frente_asesor"] = selection
    report["referencia_auxiliar"] = results[reference]
  output_dir(root, spec, start, first_click)
  _write_csv(paths[1], records, list(records[0]), identifier)
  _write_json(paths[0], report)
  return report


def _write_json(path: Path, data: dict) -> None:
  path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def _write_csv(path: Path, rows: list[dict], fields: list[str], identifier: dict) -> None:
  stream = io.StringIO(newline="")
  writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
  writer.writeheader()
  writer.writerows(rows)
  raw = stream.getvalue().encode()
  path.write_bytes(raw)
  _write_json(path.with_name(path.name + ".meta.json"),
              {"entorno": identifier, "sha256": sha256(raw).hexdigest()})


def _percentile(samples: list[float], p: float) -> float:
  ordered = sorted(samples)
  return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * p))]


def evaluate_agent(root: Path, spec: BoardSpec, start: str, first_click: str,
                   boards: int = 5000, tie_seed: int = 0,
                   first_seed: int = TEST_SEEDS.start) -> dict:
  """Compara cinco políticas en idénticas semillas de prueba."""
  validate_seed_range(first_seed, boards, TEST_SEEDS)
  values = load_model(root, spec, start, first_click)
  identifier = environment(spec, start, first_click)
  records, results, all_times = [], {}, []
  for policy in POLICIES:
    records_policy = []
    for seed in range(first_seed, first_seed + boards):
      policy_values = values if policy == "q_entrenada" else {}
      item = play_policy(spec, start, first_click, seed, policy, policy_values, tie_seed)
      records_policy.append(item)
      all_times.extend(item.pop("tiempos_ms"))
      records.append({"semilla_tablero": seed, "politica": policy, **item})
    wins = sum(item["victoria"] for item in records_policy)
    results[policy] = {"victorias": wins, "partidas": boards,
                       "tasa": wins / boards, "wilson95": list(wilson(wins, boards)),
                       "jugadas_media": mean(x["jugadas"] for x in records_policy),
                       "adivinanzas_media": mean(x["adivinanzas_forzadas"] for x in records_policy),
                       "fraccion_con_adivinanza": mean(bool(x["adivinanzas_forzadas"])
                                                      for x in records_policy),
                       "decisiones_no_exactas": sum(x["decisiones_no_exactas"]
                                                     for x in records_policy),
                       "decisiones": sum(x["decisiones"] for x in records_policy)}
    results[policy]["resultados"] = [x["victoria"] for x in records_policy]
  reference = results["probabilidad_minima"]["resultados"]
  for policy in POLICIES:
    results[policy]["diferencia_pareada"] = paired(results[policy].pop("resultados"), reference)
  comparison = {"entorno": identifier, "semillas": [first_seed, first_seed + boards],
                "semilla_desempate": tie_seed, "politicas": results}
  directory = output_dir(root, spec, start, first_click)
  _write_json(directory / "policy_comparison.json", comparison)
  _write_csv(directory / "evaluation_games.csv", records, list(records[0]), identifier)
  _write_json(directory / "evaluation_timing.json",
              {"entorno": identifier, "decisiones": len(all_times),
               "p50_ms": _percentile(all_times, .5) if all_times else None,
               "p95_ms": _percentile(all_times, .95) if all_times else None,
               "p99_ms": _percentile(all_times, .99) if all_times else None,
               "max_ms": max(all_times) if all_times else None,
               "fraccion_exacta": (1 - sum(x["decisiones_no_exactas"]
                                          for x in records) / len(all_times)
                                    if all_times else None)})
  return comparison


def _cell_rate(correct: int, total: int) -> dict:
  return {"n": total, "aciertos": correct,
          "valor": correct / total if total else None,
          "wilson95": list(wilson(correct, total)) if total else None}


def _cell_classification(counts: dict, total: int, mines: int) -> dict:
  tp, fp, tn, fn = (counts[k] for k in ("tp", "fp", "tn", "fn"))
  return {"conteos": counts, "precision_minas": _cell_rate(tp, tp + fp),
          "precision_seguras": _cell_rate(tn, tn + fn),
          "recall_minas": _cell_rate(tp, mines),
          "cobertura": _cell_rate(tp + fp + tn + fn, total)}


def evaluate_cells(root: Path, spec: BoardSpec, start: str, first_click: str,
                   boards: int = 5000, tie_seed: int = 0,
                   first_seed: int = TEST_SEEDS.start) -> dict:
  """Evalúa casillas-decisión sobre la trayectoria fija de probabilidad mínima."""
  validate_seed_range(first_seed, boards, TEST_SEEDS)
  identifier = environment(spec, start, first_click)
  path = root / "artifacts/boards" / spec.board_id / f"{start}_{first_click}/cell_metrics.json"
  if path.exists():
    raise ValueError(f"Ya existe cell_metrics.json para {spec.board_id}/{start}_{first_click}")
  abstention = dict.fromkeys(("tp", "fp", "tn", "fn", "abstencion_mina",
                              "abstencion_segura"), 0)
  forced = dict.fromkeys(("tp", "fp", "tn", "fn"), 0)
  bins = [{"n": 0, "suma_p": 0.0, "minas": 0} for _ in range(10)]
  total = mines = decisions = non_exact = hint_decisions = hint_errors = 0
  brier_sum = 0.0
  engine = ProbabilityEngine()
  for seed in range(first_seed, first_seed + boards):
    game = game_for_board_seed(spec, start, first_click, seed)
    rng = Random(tie_seed)
    while not game.finished:
      result = engine.calculate(game.observation())
      risk = result.probabilities
      if not risk:
        break
      decisions += 1
      non_exact += not result.exact
      minimum = min(risk.values())
      cell = rng.choice([c for c in risk if risk[c] == minimum])
      hint_decisions += any(p == 0 for p in risk.values())
      # Las etiquetas se consultan después de calcular riesgos y elegir la jugada.
      for candidate, p in risk.items():
        mine = candidate in game.mines
        total += 1
        mines += mine
        key = ("tp" if mine else "fp") if p >= .5 else ("fn" if mine else "tn")
        forced[key] += 1
        if p == 0 or p == 1:
          abstention[key] += 1
          hint_errors += p == 0 and mine
        else:
          abstention["abstencion_mina" if mine else "abstencion_segura"] += 1
          value = float(p)
          item = bins[min(9, int(p * 10))]
          item["n"] += 1
          item["suma_p"] += value
          item["minas"] += mine
          brier_sum += (value - mine) ** 2
      game.reveal(*cell)
  selective = _cell_classification(abstention, total, mines)
  forced_report = _cell_classification(forced, total, mines)
  forced_report["exactitud"] = _cell_rate(forced["tp"] + forced["tn"], total)
  forced_report["exactitud_base_todo_seguro"] = _cell_rate(total - mines, total)
  calibration = []
  for k, item in enumerate(bins):
    calibration.append({"intervalo": [k / 10, (k + 1) / 10], "n": item["n"],
                        "p_media": item["suma_p"] / item["n"] if item["n"] else None,
                        "frecuencia_observada": _cell_rate(item["minas"], item["n"])})
  uncertain = sum(item["n"] for item in bins)
  safe_predictions = abstention["tn"] + abstention["fn"]
  error_rate = _cell_rate(hint_errors, safe_predictions)
  report = {"entorno": identifier, "semillas": [first_seed, first_seed + boards],
            "semilla_desempate": tie_seed, "partidas": boards, "decisiones": decisions,
            "decisiones_no_exactas": non_exact, "casillas_decision": total,
            "minas_cerradas": mines, "con_abstencion": selective, "forzada": forced_report,
            "calibracion": {"n": uncertain,
                             "brier": brier_sum / uncertain if uncertain else None,
                             "tramos": calibration},
            "pistas": {"decisiones_con_pista": hint_decisions,
                       "cobertura_pista": _cell_rate(hint_decisions, decisions),
                       "casillas_p0": safe_predictions, "errores_pista": hint_errors,
                       "tasa_error": error_rate,
                       "cota_superior_error_wilson95": (error_rate["wilson95"][1]
                                                         if safe_predictions else None)},
            "definiciones": {
              "unidad": "casilla cerrada en cada decisión (casilla-decisión); positiva: mina",
              "trayectoria": "probabilidad mínima; Random(tie_seed) reiniciado por partida",
              "abstencion": "mina si p=1; segura si p=0; abstención en otro caso",
              "forzada": "mina si p>=1/2; segura en otro caso",
              "recall": "minas identificadas / todas las minas cerradas, incluidas abstenciones",
              "calibracion": "solo 0<p<1; tramos [k/10,(k+1)/10); Brier sin IC binomial",
              "pistas": "cobertura por decisión; error por casilla p=0",
              "intervalos": "Wilson bilateral 95%; descriptivo: casillas-decisión correlacionadas",
              "sin_denominador": "valor e intervalo null cuando n=0"}}
  output_dir(root, spec, start, first_click)
  with path.open("x") as stream:
    stream.write(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
  return report


def checkpoints(episodes: int, interval: int) -> list[int]:
  """Checkpoints tempranos más intervalo regular y último episodio."""
  if episodes < 1 or interval < 1:
    raise ValueError("Episodios e intervalo deben ser positivos")
  return sorted({x for x in EARLY if x <= episodes} |
                set(range(500 + interval, episodes + 1, interval)) | {episodes})


def train_with_curve(root: Path, spec: BoardSpec, start: str, first_click: str,
                     episodes: int = 10000, seed: int = 42, runs: int = 5,
                     checkpoint_every: int = 500, validation_boards: int = 500) -> dict:
  """Entrena corridas independientes y evalúa solo en validación."""
  if is_legacy(spec, start, first_click):
    raise ValueError("Usa el entrenamiento legado")
  if runs < 5:
    raise ValueError("La curva requiere al menos cinco corridas")
  validate_training_seed(seed)
  validate_training_seed(seed + runs - 1)
  validate_seed_range(VALIDATION_SEEDS.start, validation_boards, VALIDATION_SEEDS)
  schedule = checkpoints(episodes, checkpoint_every)
  identifier = environment(spec, start, first_click)
  rows, finals = [], []
  engine = ProbabilityEngine()
  first_values = None
  for run in range(runs):
    run_seed = seed + run
    rng = Random(run_seed)
    values: dict[str, float] = {}
    for episode in range(episodes + 1):
      if episode in schedule:
        wins = sum(play_policy(spec, start, first_click, board_seed, "q_entrenada",
                               values, 0, engine)["victoria"]
                   for board_seed in range(VALIDATION_SEEDS.start,
                                           VALIDATION_SEEDS.start + validation_boards))
        rows.append({"corrida": run + 1, "semilla": run_seed, "episodio": episode,
                     "victorias": wins, "partidas": validation_boards,
                     "tasa": wins / validation_boards})
        if episode == episodes:
          finals.append(wins / validation_boards)
      if episode < episodes:
        board_seed = rng.randrange(TRAIN_SEEDS.start, TRAIN_SEEDS.stop)
        validate_training_seed(board_seed)
        game = game_for_board_seed(spec, start, first_click, board_seed)
        train_game_episode(values, game, engine, rng, epsilon_at(episode, episodes))
    if run == 0:
      first_values = values.copy()
  summary = {"entorno": identifier, "episodios": episodes, "corridas": runs,
             "semillas_entrenamiento": [seed, seed + runs],
             "semillas_validacion": [VALIDATION_SEEDS.start,
                                       VALIDATION_SEEDS.start + validation_boards],
             "checkpoint_every": checkpoint_every, "tasas_finales": finals}
  directory = output_dir(root, spec, start, first_click)
  _write_csv(directory / "learning_curve.csv", rows, list(rows[0]), identifier)
  _write_json(directory / "training_summary.json", summary)
  save_model(root, spec, start, first_click, first_values, episodes, seed,
             {"alpha": ALPHA, "gamma": GAMMA, "epsilon": "calendario completo"})
  return summary
