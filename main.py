"""Punto de entrada para el análisis y el prototipo adaptativo de Buscaminas."""

import argparse
import json
from pathlib import Path
from time import monotonic

from advisor import recomendar
from boards import game_for_board_seed
from adaptive_game import AdaptiveSession, BoardSpec, GameResult, LEVELS, Minesweeper
from dataset_pipeline import prepare_dataset, train_classifier
from evaluate import compare_policies, run_early_probe, run_training
from evaluate_boards import (LEVEL_SPLITS, evaluate_agent, evaluate_cells, evaluate_levels,
                             train_with_curve)
from engine_commands import bench_engine, verify_engine
from optimal_solver import verify_optimal
from rl_agent import demo_agent, demo_agent_board, train_board_agent
from model_io import is_legacy


ROOT = Path(__file__).resolve().parent


def show_board(game: Minesweeper) -> None:
  """Muestra únicamente el tablero visible para el jugador."""
  print("   " + " ".join(f"{column:2}" for column in range(1, game.cols + 1)))
  for row, cells in enumerate(game.visible_board(), start=1):
    print(f"{row:2} " + " ".join(f"{cell:>2}" for cell in cells))


def run_game(session: AdaptiveSession, seed: int | None,
             spec: BoardSpec | None = None) -> None:
  """Ejecuta una partida y registra sus resultados para la adaptación."""
  game = (Minesweeper.from_spec(spec, seed, safe_start=True) if spec else
          Minesweeper.for_level(session.level, seed))
  name = ("Práctica" if spec else
          {1: "Fácil", 2: "Intermedio (sorteado)", 3: "Difícil"}[session.level])
  print(f"\n{name}: {game.rows}x{game.cols}, {game.mine_count} minas")
  print("Comandos: abrir fila columna | bandera fila columna | pista | salir")
  started = monotonic()
  moves = 0
  while not game.finished:
    show_board(game)
    command = input("> ").strip().lower().split()
    if command == ["salir"]:
      if spec is None:
        session.record_abandonment()
      return
    message = handle_command(game, command)
    if command and command[0] == "abrir" and message in {
      "Casilla abierta.", "Tablero completado.", "Había una mina."
    }:
      moves += 1
    print(message)
  show_board(game)
  print("¡Ganaste!" if game.won else "Partida terminada: encontraste una mina.")
  if not spec:
    result = GameResult(session.level, f"{game.rows}x{game.cols}-{game.mine_count}",
                        game.won, game.hints_used, moves, monotonic() - started)
    print(session.record_result(result))


def handle_command(game: Minesweeper, command: list[str]) -> str:
  """Valida y ejecuta una acción ingresada por el jugador."""
  if command == ["pista"]:
    return game.hint()
  if len(command) != 3 or command[0] not in {"abrir", "bandera"}:
    return "Comando inválido. Usa abrir, bandera, pista o salir."
  if not all(value.isdigit() for value in command[1:]):
    return "Fila y columna deben ser números positivos."
  row, column = (int(value) - 1 for value in command[1:])
  if command[0] == "abrir":
    return game.reveal(row, column)
  return game.toggle_flag(row, column)


def play(seed: int | None, level: int = 1, spec: BoardSpec | None = None) -> None:
  """Inicia partidas sucesivas con dificultad adaptativa."""
  session = AdaptiveSession(level=level)
  index = 0
  while True:
    run_game(session, None if seed is None else seed + index, spec)
    index += 1
    if input("¿Jugar otra partida? [s/N]: ").strip().lower() != "s":
      break


def demo_advisor(spec: BoardSpec, start: str, first: str, seed: int) -> None:
  """Muestra al asesor jugar sin modelo ni archivos de salida."""
  game = game_for_board_seed(spec, start, first, seed)
  print(f"Asesor: {spec.board_id}, inicio {start}, primer clic {first}, semilla {seed}")
  moves = 0
  while not game.finished:
    show_board(game)
    advice = recomendar(game.observation())
    row, col = advice["casilla"]
    moves += 1
    print(f"Jugada {moves}: ({row + 1}, {col + 1}), {advice['tipo']}, "
          f"riesgo {advice['p_mina']}, exacto={advice['exacto']}")
    print(advice["explicacion"]["texto"])
    game.reveal(row, col)
  print("Resultado: victoria" if game.won else "Resultado: derrota")


def main() -> None:
  """Procesa argumentos y ejecuta la función elegida."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "command", choices=["prepare", "train", "train-agent", "demo-agent", "play",
                        "report-charts", "verify-optimal", "compare-policies",
                        "probe-early", "bench-engine", "verify-engine", "evaluate-agent", "evaluate-cells", "demo-advisor",
                        "evaluate-levels"]
  )
  parser.add_argument("--dataset", type=Path, default=None)
  parser.add_argument("--seed", type=int, default=None)
  parser.add_argument("--board", type=str, default=None)
  parser.add_argument("--level", type=int, choices=LEVELS, default=None)
  parser.add_argument("--start", choices=("cell", "zone"), default=None)
  parser.add_argument("--first-click", choices=("center", "random", "player"), default=None)
  parser.add_argument("--episodes", type=int, default=10000)
  parser.add_argument("--evaluation", type=int, default=None,
                      help="obsoleto: train-agent ahora evalúa todas las distribuciones")
  parser.add_argument("--runs", type=int, default=None,
                      help="train-agent: corridas de entrenamiento independientes")
  parser.add_argument("--checkpoint-every", type=int, default=None,
                      help="train-agent: episodios entre evaluaciones voraces")
  parser.add_argument("--early-every", type=int, default=None,
                      help="train-agent: episodios entre checkpoints hasta el 500 (0 = sin)")
  parser.add_argument("--probe-episodes", type=int, default=25,
                      help="probe-early: primeros episodios a repetir uno a uno")
  parser.add_argument("--tie-seeds", type=int, default=None,
                      help="semillas de desempate (train-agent: 5; compare-policies: 30)")
  parser.add_argument("--boards", type=int, default=5000)
  parser.add_argument("--tie-seed", type=int, default=0)
  parser.add_argument("--validation-boards", type=int, default=500)
  parser.add_argument("--split", choices=("validation", "test"), default=None,
                      help="evaluate-levels: validation (selección) o test (final)")
  args = parser.parse_args()
  if (args.split is None) != (args.command != "evaluate-levels"):
    parser.error("--split es obligatorio en evaluate-levels y solo vale allí")
  engine_command = args.command in {"bench-engine", "verify-engine"}
  agent_command = args.command in {"train-agent", "demo-agent", "evaluate-agent",
                                   "report-charts", "evaluate-cells", "demo-advisor",
                                   "evaluate-levels"}
  if args.command != "play" and not engine_command and not agent_command and (
      args.board is not None or args.level is not None):
    parser.error("Este comando no admite --board ni --level; usa evaluate-agent")
  if not engine_command and not agent_command and (
      args.start is not None or args.first_click is not None):
    parser.error("Este comando no admite --start ni --first-click; usa evaluate-agent")
  if engine_command or agent_command:
    if args.level is not None:
      parser.error("--level solo está disponible en play; usa --board para este comando")
    if args.first_click == "player":
      parser.error("--first-click player requiere una coordenada; no disponible aquí")
    try:
      if args.board is not None:
        spec = BoardSpec.parse(args.board)
      else:
        spec = BoardSpec(5, 5, 3)
    except ValueError as error:
      parser.error(str(error))
    start = args.start or ("cell" if args.command in {"demo-advisor", "evaluate-levels"}
                           else "zone")
    first = args.first_click or "center"
    if args.command == "demo-advisor":
      demo_advisor(spec, start, first, args.seed if args.seed is not None else 42)
      return
    if engine_command:
      try:
        result = (bench_engine(ROOT, spec, start, first) if args.command == "bench-engine"
                  else verify_engine(ROOT, spec, start, first))
      except ValueError as error:
        parser.error(str(error))
      print(json.dumps(result, ensure_ascii=False, indent=2))
      return
    if args.command in {"evaluate-cells", "evaluate-levels"}:
      try:
        result = (evaluate_cells(ROOT, spec, start, first, args.boards, args.tie_seed)
                  if args.command == "evaluate-cells" else
                  evaluate_levels(ROOT, spec, start, first, LEVEL_SPLITS[args.split][1],
                                  args.boards, args.tie_seed,
                                  first_seed=LEVEL_SPLITS[args.split][0].start,
                                  seeds_range=LEVEL_SPLITS[args.split][0],
                                  name=LEVEL_SPLITS[args.split][2]))
      except (ValueError, FileExistsError) as error:
        parser.error(str(error))
      print(json.dumps(result, ensure_ascii=False, indent=2))
      return
    if not is_legacy(spec, start, first):
      if args.command == "train-agent" and (
          args.evaluation is not None or args.early_every is not None or
          args.tie_seeds is not None):
        parser.error("El entrenamiento nuevo no admite --evaluation, --early-every ni --tie-seeds")
      try:
        if args.command == "train-agent":
          result = train_with_curve(ROOT, spec, start, first, args.episodes,
                                    args.seed if args.seed is not None else 42,
                                    args.runs if args.runs is not None else 5,
                                    args.checkpoint_every if args.checkpoint_every is not None else 500,
                                    args.validation_boards)
        elif args.command == "evaluate-agent":
          result = evaluate_agent(ROOT, spec, start, first, args.boards, args.tie_seed)
        elif args.command == "report-charts":
          import os
          import tempfile
          previous_cache = os.environ.get("MPLCONFIGDIR")
          try:
            with tempfile.TemporaryDirectory(prefix="buscaminas-plots-") as cache:
              os.environ["MPLCONFIGDIR"] = cache
              from reports.plots import generate_board_charts
              result = generate_board_charts(ROOT, spec, start, first)
          finally:
            if previous_cache is None:
              os.environ.pop("MPLCONFIGDIR", None)
            else:
              os.environ["MPLCONFIGDIR"] = previous_cache
        else:
          result = demo_agent_board(ROOT, spec, start, first,
                                    args.seed if args.seed is not None else 42)
      except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
      print(json.dumps(result, ensure_ascii=False, indent=2)
            if args.command != "demo-agent" else result)
      return
    if args.command == "evaluate-agent":
      try:
        result = evaluate_agent(ROOT, spec, start, first, args.boards, args.tie_seed)
      except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
      print(json.dumps(result, ensure_ascii=False, indent=2))
      return
  if args.command == "play":
    if args.board is not None and args.level is not None:
      parser.error("Usa --board o --level, no ambos")
    try:
      spec = BoardSpec.parse(args.board) if args.board is not None else None
    except ValueError as error:
      parser.error(str(error))
    play(args.seed, args.level or 1, spec)
    return
  if args.command == "demo-agent":
    print(demo_agent(ROOT, args.seed if args.seed is not None else 42))
    return
  if args.command == "report-charts":
    from reports.plots import generate_charts

    print(json.dumps(generate_charts(ROOT), ensure_ascii=False, indent=2))
    return
  if args.command == "verify-optimal":
    print(json.dumps(verify_optimal(ROOT), ensure_ascii=False, indent=2))
    return
  if args.command == "probe-early":
    print(json.dumps(run_early_probe(ROOT, args.probe_episodes),
                     ensure_ascii=False, indent=2))
    return
  if args.command == "compare-policies":
    result = compare_policies(ROOT, args.tie_seeds or 30)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return
  if args.command == "train-agent":
    if args.evaluation is not None:
      print("Aviso: --evaluation está obsoleto y se ignora.")
    result = run_training(ROOT, args.episodes,
                          10 if args.runs is None else args.runs,
                          500 if args.checkpoint_every is None else args.checkpoint_every,
                          args.tie_seeds or 5, args.seed or 42,
                          early_every=25 if args.early_every is None else args.early_every)
  elif args.command == "prepare":
    result = prepare_dataset(ROOT, args.dataset)
  else:
    result = train_classifier(ROOT, args.dataset)
  print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
  main()

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
