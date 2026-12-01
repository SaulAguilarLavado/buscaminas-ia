"""Buscaminas de consola y adaptación explicable de dificultad."""

from collections import deque
from dataclasses import dataclass, field
from math import floor
from random import Random
import re
from types import MappingProxyType
from typing import Mapping


LEVELS = {1: (5, 3), 2: ((6, 6), (8, 9)), 3: (10, 15)}


@dataclass(frozen=True)
class BoardSpec:
  """Dimensiones y minas de un tablero de práctica."""

  rows: int
  cols: int
  mines: int

  def __post_init__(self) -> None:
    cells = self.rows * self.cols
    maximum = min(cells - 9, floor(cells / 4))
    if not (4 <= self.rows <= 12 and 4 <= self.cols <= 12
            and 1 <= self.mines <= maximum):
      raise ValueError("Tablero inválido: filas/columnas 4–12 y minas 1–máximo permitido")

  @property
  def board_id(self) -> str:
    return f"{self.rows}x{self.cols}-{self.mines}"

  @classmethod
  def parse(cls, value: str) -> "BoardSpec":
    """Lee un identificador como 4x7-5."""
    match = re.fullmatch(r"\s*([0-9]+)[xX]([0-9]+)-([0-9]+)\s*", value)
    if not match:
      raise ValueError("Formato de tablero inválido; usa filasxcolumnas-minas, ej. 4x7-5")
    return cls(*(int(part) for part in match.groups()))


@dataclass(frozen=True)
class Observation:
  """Información visible disponible para una política."""

  rows: int
  cols: int
  mines: int
  opened: Mapping[tuple[int, int], int]
  first_click: tuple[int, int] | None
  start: str


@dataclass(frozen=True)
class AdaptationRules:
  """Umbrales actuales para bloques de cinco partidas terminadas."""

  window: int = 5
  wins_to_advance: int = 4
  max_hints_to_advance: float = 1.0
  wins_to_descend: int = 1
  hints_to_descend: float = 3.0


@dataclass(frozen=True)
class GameResult:
  """Resultado anónimo de una partida del jugador."""

  level: int
  board_id: str
  won: bool
  hints: int
  moves: int
  seconds: float


@dataclass
class AdaptiveSession:
  """Ajusta un nivel según una ventana de cinco partidas completas."""

  level: int = 1
  history: list[tuple[bool, int]] = field(default_factory=list)
  rules: AdaptationRules = field(default_factory=AdaptationRules)
  results: list[GameResult] = field(default_factory=list)
  abandoned: int = 0

  def record_result(self, result: GameResult) -> str:
    """Guarda un resultado anónimo y aplica la regla existente."""
    self.results.append(result)
    return self.record(result.won, result.hints)

  def record_abandonment(self) -> None:
    """Cuenta abandonos sin afectar la ventana adaptativa."""
    self.abandoned += 1

  def record(self, won: bool, hints: int) -> str:
    """Registra una partida y ajusta un nivel cuando hay cinco nuevas."""
    self.history.append((won, hints))
    if len(self.history) < self.rules.window:
      return (f"Partidas registradas: {len(self.history)}/{self.rules.window}; "
              f"nivel {self.level}.")
    wins = sum(result for result, _ in self.history)
    mean_hints = sum(used for _, used in self.history) / self.rules.window
    old_level = self.level
    if wins >= self.rules.wins_to_advance and mean_hints <= self.rules.max_hints_to_advance:
      change = 1
      reason = "victorias suficientes y pocas pistas"
    elif wins <= self.rules.wins_to_descend or mean_hints >= self.rules.hints_to_descend:
      change = -1
      reason = ("pocas victorias" if wins <= self.rules.wins_to_descend
                else "demasiadas pistas")
    else:
      change = 0
      reason = "rendimiento intermedio"
    self.level = max(1, min(3, self.level + change))
    if self.level == old_level and change:
      reason += "; nivel mínimo alcanzado" if change < 0 else "; nivel máximo alcanzado"
    self.history.clear()
    return (f"Ventana cerrada: {wins}/{self.rules.window} victorias; "
            f"{reason}; siguiente nivel {self.level}.")


class Minesweeper:
  """Tablero con primer movimiento seguro y pistas sin revelar la solución."""

  def __init__(self, size: int, mine_count: int, seed: int | None = None,
               safe_start: bool = False, *, cols: int | None = None):
    columns = size if cols is None else cols
    if (size < 2 or columns < 2 or not 0 < mine_count < size * columns
            or safe_start and mine_count > size * columns - 9):
      raise ValueError("Dimensiones o número de minas inválidos")
    self.safe_start = safe_start
    self.rows = size
    self.cols = columns
    self.mine_count = mine_count
    self.first_click: tuple[int, int] | None = None
    self.random = Random(seed)
    self.mines: set[tuple[int, int]] = set()
    self.opened: set[tuple[int, int]] = set()
    self.flags: set[tuple[int, int]] = set()
    self.started = False
    self.finished = False
    self.won = False
    self.hints_used = 0

  @property
  def size(self) -> int:
    """Compatibilidad con los tableros cuadrados existentes."""
    if self.rows != self.cols:
      raise ValueError("size solo está disponible en tableros cuadrados")
    return self.rows

  @classmethod
  def for_level(cls, level: int, seed: int | None = None) -> "Minesweeper":
    """Crea un tablero para un nivel válido."""
    if level not in LEVELS:
      raise ValueError("Nivel desconocido")
    board = LEVELS[level]
    if level == 2:
      board = Random(f"intermedio-{seed}" if seed is not None else None).choice(board)
    return cls(*board, seed=seed, safe_start=True)

  @classmethod
  def from_spec(cls, spec: BoardSpec, seed: int | None = None,
                safe_start: bool = False) -> "Minesweeper":
    """Crea un tablero desde una especificación validada."""
    return cls(spec.rows, spec.mines, seed, safe_start, cols=spec.cols)

  def observation(self) -> Observation:
    """Entrega solo números de casillas abiertas y reglas públicas."""
    return Observation(self.rows, self.cols, self.mine_count,
                       MappingProxyType({cell: self.number(cell) for cell in self.opened}),
                       self.first_click, "zone" if self.safe_start else "cell")

  def valid(self, row: int, column: int) -> bool:
    """Comprueba si una posición pertenece al tablero."""
    return 0 <= row < self.rows and 0 <= column < self.cols

  def neighbors(self, cell: tuple[int, int]) -> list[tuple[int, int]]:
    """Devuelve las casillas adyacentes válidas."""
    row, column = cell
    return [
      (row + dr, column + dc)
      for dr in (-1, 0, 1)
      for dc in (-1, 0, 1)
      if (dr or dc) and self.valid(row + dr, column + dc)
    ]

  def place_mines(self, first: tuple[int, int]) -> None:
    """Distribuye minas; con inicio seguro, también libera los vecinos."""
    protected = {first, *self.neighbors(first)} if self.safe_start else {first}
    choices = [
      (row, column)
      for row in range(self.rows)
      for column in range(self.cols)
      if (row, column) not in protected
    ]
    self.mines = set(self.random.sample(choices, self.mine_count))
    self.started = True

  def number(self, cell: tuple[int, int]) -> int:
    """Cuenta minas adyacentes a una casilla."""
    return sum(neighbor in self.mines for neighbor in self.neighbors(cell))

  def reveal(self, row: int, column: int) -> str:
    """Abre una casilla y propaga espacios vacíos."""
    cell = (row, column)
    if not self.valid(row, column) or self.finished:
      return "Casilla fuera de rango o partida finalizada."
    if cell in self.flags or cell in self.opened:
      return "Esa casilla ya está marcada o abierta."
    if self.first_click is None:
      self.first_click = cell
    if not self.started:
      self.place_mines(cell)
    if cell in self.mines:
      self.finished = True
      return "Había una mina."
    self._flood(cell)
    self.won = len(self.opened) == self.rows * self.cols - self.mine_count
    self.finished = self.won
    return "Casilla abierta." if not self.won else "Tablero completado."

  def _flood(self, first: tuple[int, int]) -> None:
    pending = deque([first])
    while pending:
      cell = pending.popleft()
      if cell in self.opened or cell in self.flags:
        continue
      self.opened.add(cell)
      if self.number(cell) == 0:
        pending.extend(neighbor for neighbor in self.neighbors(cell) if neighbor not in self.mines)

  def toggle_flag(self, row: int, column: int) -> str:
    """Marca o desmarca una casilla cerrada."""
    cell = (row, column)
    if not self.valid(row, column) or self.finished or cell in self.opened:
      return "No se puede marcar esa casilla."
    if cell in self.flags:
      self.flags.remove(cell)
      return "Bandera retirada."
    self.flags.add(cell)
    return "Bandera colocada."

  def hint(self) -> str:
    """Sugiere un número observable para razonar, sin consultar minas ocultas."""
    if self.finished:
      return "La partida ya terminó."
    clues = [
      (cell, self.number(cell), len(set(self.neighbors(cell)) - self.opened))
      for cell in self.opened
      if self.number(cell) > 0
    ]
    clues = [item for item in clues if item[2] > 0]
    if not clues:
      return "Abre una casilla y observa los números que aparezcan."
    self.hints_used += 1
    cell, number, hidden = min(clues, key=lambda item: item[2])
    return (
      f"Revisa el {number} en ({cell[0] + 1}, {cell[1] + 1}): "
      f"tiene {hidden} vecinas cerradas."
    )

  def visible_board(self) -> list[list[str]]:
    """Construye la vista del jugador sin revelar minas ocultas."""
    return [
      [self._visible_cell((row, column)) for column in range(self.cols)]
      for row in range(self.rows)
    ]

  def _visible_cell(self, cell: tuple[int, int]) -> str:
    if cell in self.flags:
      return "F"
    if cell in self.opened:
      return str(self.number(cell))
    if self.finished and cell in self.mines:
      return "*"
    return "·"
