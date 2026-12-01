"""Asesor determinista que explica decisiones desde información visible."""

from types import MappingProxyType

from adaptive_game import BoardSpec, Observation
from probability import ProbabilityEngine, neighbors


def observacion_desde_json(data: dict) -> Observation:
  """Valida el contrato público sin aceptar posiciones de minas ocultas."""
  keys = {"schema_version", "rows", "cols", "mines", "start", "first_click", "opened"}
  if not isinstance(data, dict) or set(data) != keys:
    raise ValueError("Claves de observación inválidas")
  if type(data["schema_version"]) is not int or data["schema_version"] != 1:
    raise ValueError("schema_version debe ser 1")
  if any(type(data[k]) is not int for k in ("rows", "cols", "mines")):
    raise ValueError("Dimensiones y total de minas deben ser enteros")
  spec = BoardSpec(data["rows"], data["cols"], data["mines"])
  if data["start"] not in ("cell", "zone"):
    raise ValueError("Regla de inicio inválida")
  first = data["first_click"]
  if first is not None:
    first = _coordinate(first, spec)
  if not isinstance(data["opened"], list):
    raise ValueError("opened debe ser una lista")
  opened = {}
  for item in data["opened"]:
    if not isinstance(item, list) or len(item) != 3:
      raise ValueError("Cada pista debe tener fila, columna y número")
    cell = _coordinate(item[:2], spec)
    if cell in opened or type(item[2]) is not int or not 0 <= item[2] <= 8:
      raise ValueError("Pista duplicada o número inválido")
    opened[cell] = item[2]
  obs = Observation(spec.rows, spec.cols, spec.mines, MappingProxyType(opened),
                    first, data["start"])
  _risk(obs)
  return obs


def _coordinate(value, spec: BoardSpec) -> tuple[int, int]:
  if (not isinstance(value, list) or len(value) != 2 or
      any(type(x) is not int for x in value) or
      not 0 <= value[0] < spec.rows or not 0 <= value[1] < spec.cols):
    raise ValueError("Coordenadas inválidas")
  return tuple(value)


def _risk(obs: Observation):
  if not isinstance(obs, Observation):
    raise ValueError("Se requiere Observation")
  return ProbabilityEngine().calculate(obs)


def _fraction(p) -> str:
  return f"{p.numerator}/{p.denominator}"


def analizar(obs: Observation) -> dict:
  """Devuelve riesgos ordenados con coordenadas desde cero."""
  result = _risk(obs)
  return {"schema_version": 1, "exacto": result.exact,
          "casillas": [{"fila": r, "columna": c, "p_mina": _fraction(p), "p": float(p),
                        "estado": "segura" if p == 0 else "mina" if p == 1 else "incierta"}
                       for (r, c), p in sorted(result.probabilities.items())]}


def _position(cell) -> str:
  return f"({cell[0] + 1}, {cell[1] + 1})"


def _explanation(rule: str, clues: set, obs: Observation, text: str) -> dict:
  return {"regla": rule, "pistas": [[r, c, obs.opened[(r, c)]] for r, c in sorted(clues)],
          "texto": text}


def _local_explanation(obs: Observation, cell, risk: dict) -> dict:
  adjacent = lambda c: neighbors(c, obs.rows, obs.cols)
  if obs.start == "zone" and obs.first_click is not None:
    if cell in {obs.first_click} | adjacent(obs.first_click):
      return _explanation("zona_inicial", set(), obs,
                          f"El inicio seguro protege {_position(cell)}; puedes abrirla.")
  known = {c for c, p in risk.items() if p == 1}
  rules = [(c, n, adjacent(c) & risk.keys()) for c, n in sorted(obs.opened.items())]
  for clue, number, closed in rules:
    mines = closed & known
    if cell in closed - known and len(mines) == number:
      evidence = {clue}
      reasons = []
      for mine in sorted(mines):
        full = next(((c, n) for c, n, group in rules
                     if mine in group and len(group) == n), None)
        if full:
          c, n = full
          evidence.add(c)
          reason = (f"el {n} en {_position(c)} tiene todas sus vecinas cerradas "
                    "ocupadas por minas (pista llena)")
          if reason not in reasons:
            reasons.append(reason)
      locations = ", ".join(_position(m) for m in sorted(mines))
      text = (f"El {number} en {_position(clue)} ya tiene sus minas en {locations}"
              if mines else f"El 0 en {_position(clue)} no tiene minas alrededor")
      if mines and not reasons:
        text += "; esas minas se deducen considerando todas las combinaciones posibles"
      if reasons:
        text += "; " + "; ".join(reasons)
      text += f". Por eso {_position(cell)} es segura."
      return _explanation("pista_cumplida", evidence, obs, text)
  for a, na, ca in rules:
    ua, remaining_a = ca - known, na - len(ca & known)
    for b, nb, cb in rules:
      ub, remaining_b = cb - known, nb - len(cb & known)
      if ua < ub and cell in ub - ua and remaining_a == remaining_b:
        text = (f"El {na} en {_position(a)} y el {nb} en {_position(b)} necesitan "
                f"el mismo número de minas pendientes ({remaining_a}), "
                "descontando las minas ya deducidas. "
                "Las casillas pendientes del primero están dentro de las del segundo. "
                f"Las casillas que sobran no tienen minas: {_position(cell)} es segura.")
        return _explanation("par_de_pistas", {a, b}, obs, text)
  return _explanation("conteo_global", set(), obs,
                      f"Considerando todas las combinaciones posibles y el total de minas, "
                      f"{_position(cell)} es segura.")


def recomendar(obs: Observation) -> dict:
  """Recomienda una deducción segura o el menor riesgo visible, sin azar."""
  result = _risk(obs)
  risk = result.probabilities
  if not risk:
    raise ValueError("No quedan casillas cerradas para recomendar")
  safe = [c for c in sorted(risk) if risk[c] == 0]
  if safe:
    cell = safe[0]
    explanation = _local_explanation(obs, cell, risk)
    for candidate in safe:
      local = _local_explanation(obs, candidate, risk)
      if local["regla"] != "conteo_global":
        cell, explanation = candidate, local
        break
    kind = "deduccion"
    if not result.exact:
      explanation["texto"] += " El cálculo del motor es aproximado."
  else:
    cell = min(risk, key=lambda c: (risk[c], c))
    qualifier = " aproximado" if not result.exact else ""
    explanation = _explanation("menor_riesgo", set(), obs,
      f"No hay una casilla segura. {_position(cell)} tiene el menor riesgo{qualifier} "
      f"de mina: {float(risk[cell]) * 100:.2f} %. Esta jugada puede perder.")
    kind = "adivinanza"
  return {"schema_version": 1, "casilla": list(cell), "tipo": kind,
          "p_mina": _fraction(risk[cell]), "exacto": result.exact,
          "explicacion": explanation}


def pista(obs: Observation) -> dict:
  """Solo ofrece una casilla cuando el motor permite una deducción."""
  result = recomendar(obs)
  if result["tipo"] == "deduccion":
    return result
  return {"schema_version": 1, "casilla": None,
          "texto": "No hay ninguna casilla segura con lo que se ve; toca arriesgar."}
