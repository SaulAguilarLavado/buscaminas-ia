"""Tableros y semillas para los entornos nuevos del agente."""

from random import Random

from adaptive_game import BoardSpec, Minesweeper
from engine_commands import validate_rules
from probability import neighbors

TRAIN_SEEDS = range(0, 1_000_000)
VALIDATION_SEEDS = range(1_000_000, 1_002_000)
TEST_SEEDS = range(2_000_000, 2_005_000)

if not (TRAIN_SEEDS.stop <= VALIDATION_SEEDS.start and
        VALIDATION_SEEDS.stop <= TEST_SEEDS.start):
  raise ValueError("Los rangos de semillas de entrenamiento, validación y prueba se solapan")


def board_cells(spec: BoardSpec) -> tuple[tuple[int, int], ...]:
  """Enumera casillas en orden de filas."""
  return tuple((row, col) for row in range(spec.rows) for col in range(spec.cols))


def first_cell(spec: BoardSpec, rule: str, seed: int) -> tuple[int, int]:
  """Selecciona el primer clic central o derivado de la semilla."""
  validate_rules("cell", rule)
  if rule == "center":
    return spec.rows // 2, spec.cols // 2
  return Random(seed).randrange(spec.rows), Random(seed + 1).randrange(spec.cols)


def protected_cells(spec: BoardSpec, start: str,
                    first: tuple[int, int]) -> frozenset[tuple[int, int]]:
  """Devuelve las casillas excluidas al colocar minas."""
  validate_rules(start, "center")
  if first not in board_cells(spec):
    raise ValueError("Primer clic fuera del tablero")
  protected = {first}
  if start == "zone":
    protected |= neighbors(first, spec.rows, spec.cols)
  return frozenset(protected)


def game_for_board_seed(spec: BoardSpec, start: str, rule: str,
                        seed: int) -> Minesweeper:
  """Crea una partida reproducible con el primer clic ya abierto."""
  validate_rules(start, rule)
  game = Minesweeper.from_spec(spec, seed, safe_start=start == "zone")
  game.reveal(*first_cell(spec, rule, seed))
  return game


def validate_training_seed(seed: int) -> None:
  """Impide usar semillas reservadas para validación o prueba al entrenar."""
  if seed not in TRAIN_SEEDS:
    raise ValueError("La semilla de entrenamiento debe estar en [0, 1000000)")
