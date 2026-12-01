"""Riesgo de mina desde observaciones visibles, sin enumerar tableros completos."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import comb

from adaptive_game import Observation

Cell = tuple[int, int]


@dataclass(frozen=True)
class RiskResult:
  """Probabilidades por casilla y precisión del cálculo."""

  probabilities: dict[Cell, Fraction]
  exact: bool
  nodes: int


def neighbors(cell: Cell, rows: int, cols: int) -> set[Cell]:
  """Devuelve las casillas adyacentes de una posición."""
  row, col = cell
  return {(row + dr, col + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
          if (dr or dc) and 0 <= row + dr < rows and 0 <= col + dc < cols}


class _LimitReached(Exception):
  pass


class ProbabilityEngine:
  """Cuenta soluciones de restricciones por componente de frontera."""

  def __init__(self, max_nodes: int = 200_000):
    self.max_nodes = max_nodes

  def calculate(self, observation: Observation) -> RiskResult:
    """Calcula riesgo desde la vista pública del tablero."""
    if observation.start not in {"cell", "zone"}:
      raise ValueError("Regla de inicio desconocida")
    cells = {(r, c) for r in range(observation.rows) for c in range(observation.cols)}
    opened = set(observation.opened)
    if not opened <= cells or not 0 <= observation.mines < len(cells):
      raise ValueError("Observación inválida")
    protected = set()
    if observation.first_click is not None and observation.start == "zone":
      protected = {observation.first_click}
      protected |= neighbors(observation.first_click, observation.rows, observation.cols)
    closed = cells - opened
    unknown = closed - protected
    constraints = []
    for cell, number in observation.opened.items():
      adjacent = neighbors(cell, observation.rows, observation.cols) & unknown
      if not 0 <= number <= len(adjacent):
        raise ValueError("Pista incompatible con la observación")
      if adjacent:
        constraints.append((adjacent, number))
      elif number:
        raise ValueError("Pista incompatible con la observación")
    frontier = set().union(*(group for group, _ in constraints)) if constraints else set()
    interior = unknown - frontier
    nodes = 0
    component_nodes = [0]
    try:
      components = self._components(frontier, constraints)
      counts = []
      for group, rules in components:
        component_nodes = [0]
        counts.append(self._count(group, rules, component_nodes))
        nodes += component_nodes[0]
        component_nodes = [0]
      probabilities = self._combine(counts, interior, observation.mines)
      probabilities.update({cell: Fraction(0) for cell in closed - unknown})
      return RiskResult(probabilities, True, nodes)
    except _LimitReached:
      return RiskResult(self._fallback(closed, unknown, constraints, observation.mines),
                        False, nodes + component_nodes[0])

  def _components(self, frontier: set[Cell], constraints: list) -> list[tuple]:
    remaining = set(frontier)
    result = []
    while remaining:
      group = {remaining.pop()}
      while True:
        expanded = group | set().union(*(cells for cells, _ in constraints
                                         if cells & group))
        if expanded == group:
          break
        group = expanded
      remaining -= group
      result.append((sorted(group), [(cells, n) for cells, n in constraints if cells & group]))
    return result

  def _count(self, cells: list[Cell], rules: list, nodes: list[int]) -> tuple:
    position = {cell: index for index, cell in enumerate(cells)}
    indexed = [(tuple(position[cell] for cell in group), target) for group, target in rules]
    memberships = [[] for _ in cells]
    for rule, (indices, _) in enumerate(indexed):
      for index in indices:
        memberships[index].append(rule)
    assigned = [0] * len(indexed)
    pending = [len(indices) for indices, _ in indexed]
    totals = Counter()
    mines = {cell: Counter() for cell in cells}
    assignment = [0] * len(cells)

    def search(index: int, used: int) -> None:
      nodes[0] += 1
      if nodes[0] > self.max_nodes:
        raise _LimitReached
      if index > 0:
        for rule in memberships[index - 1]:
          target = indexed[rule][1]
          if assigned[rule] > target or assigned[rule] + pending[rule] < target:
            return
      if index == len(cells):
        totals[used] += 1
        for i, cell in enumerate(cells):
          if assignment[i]:
            mines[cell][used] += 1
        return
      for value in (0, 1):
        assignment[index] = value
        for rule in memberships[index]:
          assigned[rule] += value
          pending[rule] -= 1
        try:
          search(index + 1, used + value)
        finally:
          for rule in memberships[index]:
            assigned[rule] -= value
            pending[rule] += 1
      assignment[index] = 0

    search(0, 0)
    return totals, mines

  def _combine(self, components: list[tuple], interior: set[Cell], total_mines: int) -> dict:
    def ways(excluded: int | None = None) -> Counter:
      result = Counter({0: 1})
      for index, (counts, _) in enumerate(components):
        if index == excluded:
          continue
        result = Counter({a + b: sum(result[x] * counts[y]
                          for x in result for y in counts if x + y == a + b)
                          for a in result for b in counts})
      return result

    all_ways = ways()
    inner_count = len(interior)
    denominator = sum(count * comb(inner_count, total_mines - used)
                      for used, count in all_ways.items()
                      if 0 <= total_mines - used <= inner_count)
    if not denominator:
      raise ValueError("No hay distribuciones compatibles")
    result = {}
    for index, (_, mine_counts) in enumerate(components):
      others = ways(index)
      for cell, by_mines in mine_counts.items():
        numerator = sum(count * other_count * comb(inner_count, total_mines - used - other)
                        for used, count in by_mines.items()
                        for other, other_count in others.items()
                        if 0 <= total_mines - used - other <= inner_count)
        result[cell] = Fraction(numerator, denominator)
    if inner_count:
      numerator = sum(count * comb(inner_count - 1, total_mines - used - 1)
                      for used, count in all_ways.items()
                      if 1 <= total_mines - used <= inner_count)
      result.update({cell: Fraction(numerator, denominator) for cell in interior})
    return result

  def _fallback(self, closed: set[Cell], unknown: set[Cell], constraints: list,
                total_mines: int) -> dict:
    density = Fraction(total_mines, len(unknown)) if unknown else Fraction(0)
    result = {cell: density for cell in unknown}
    constrained = set().union(*(cells for cells, _ in constraints)) if constraints else set()
    result.update({cell: Fraction(0) for cell in constrained})
    for cells, target in constraints:
      local = Fraction(target, len(cells))
      for cell in cells:
        result[cell] = max(result[cell], local)
    result.update({cell: Fraction(0) for cell in closed - unknown})
    return result
