"""API de partida sin servidor: mismo protocolo en pruebas y en el navegador (Pyodide).

Solo usa la biblioteca estándar y los módulos del juego, para que corra dentro del
navegador. Devuelve únicamente el tablero visible: las minas ocultas nunca salen de aquí.
"""

import json
from random import Random, SystemRandom

from adaptive_game import LEVELS, AdaptiveSession, BoardSpec, Minesweeper
from advisor import analizar, pista, recomendar

POLICY = "Asesor lógico-probabilístico"
HINT_LIMIT = 5
MODES = ("learn", "race", "demo")
# Una sola partida activa: cada worker del navegador atiende a un jugador.
_session: dict | None = None


def _view(game: Minesweeper) -> dict:
  return {"board": game.visible_board(), "rows": game.rows, "cols": game.cols,
          "mines": game.mine_count, "opened": len(game.opened), "flags": len(game.flags),
          "finished": game.finished, "won": game.won}


def _snapshot() -> dict:
  s = _session
  for game in (s["player"], s["rival"]):
    if game is not None and game.won:
      game.flags |= game.mines  # al ganar, las minas que faltaban se muestran con bandera
  return {"player": _view(s["player"]), "rival": _view(s["rival"]) if s["rival"] else None,
          "message": s["message"], "hint": s["hint"], "policy": POLICY,
          "level": s["adaptive"].level, "hints": s["hints"], "hint_limit": HINT_LIMIT,
          "turns": s["turns"], "mode": s["mode"]}


def _step() -> None:
  """Una jugada del agente en su propio tablero."""
  s = _session
  game = s["rival"]
  if game is None or game.finished:
    return
  if not game.started:
    cell = (s["rng"].randrange(game.rows), s["rng"].randrange(game.cols))
    text = "Primera apertura protegida."
  else:
    advice = recomendar(game.observation())
    cell, text = tuple(advice["casilla"]), advice["explicacion"]["texto"]
  game.reveal(*cell)
  s["turns"] += 1
  s["message"] = f"IA: fila {cell[0] + 1}, columna {cell[1] + 1}. {text}{_flag_sure_mines(game)}"


def _flag_sure_mines(game: Minesweeper) -> str:
  """El agente marca con bandera las casillas que sabe con certeza que son mina."""
  if game.finished:
    return ""
  sure = [(c["fila"], c["columna"]) for c in analizar(game.observation())["casillas"]
          if c["estado"] == "mina" and (c["fila"], c["columna"]) not in game.flags]
  for cell in sure:
    game.toggle_flag(*cell)
  return (" Pone bandera en " + ", ".join(f"({r + 1}, {c + 1})" for r, c in sure) + ".") if sure else ""


def _new(request: dict) -> None:
  global _session
  mode = request.get("mode", "learn")
  if mode not in MODES:
    raise ValueError("Modo desconocido")
  if _session and request.get("continue"):
    adaptive = _session["adaptive"]
  else:
    level = int(request.get("level", 1))
    if level not in LEVELS:
      raise ValueError("Nivel desconocido")
    adaptive = AdaptiveSession(level=level)
  seed = request.get("seed")
  seed = SystemRandom().randrange(10**9) if seed is None else int(seed)
  custom = request.get("board") or None
  player = (Minesweeper.from_spec(BoardSpec.parse(custom), seed, True) if custom
            else Minesweeper.for_level(adaptive.level, seed))
  spec = BoardSpec(player.rows, player.cols, player.mine_count)
  rival = Minesweeper.from_spec(spec, seed + 1, True) if mode != "learn" else None
  _session = {"player": player, "rival": rival, "mode": mode, "adaptive": adaptive,
              "custom": bool(custom), "hints": 0, "turns": 0, "hint": None,
              "rng": Random(seed + 2), "message": "¡Abre una casilla para comenzar!"}


def action(request: dict) -> dict:
  """Ejecuta una operación (new, open, flag, hint, step) y devuelve el estado visible."""
  op = request.get("op")
  if op == "new":
    _new(request)
    return _snapshot()
  if op not in ("open", "flag", "hint", "step"):
    raise ValueError("Operación desconocida")
  s = _session
  if s is None:
    raise ValueError("No hay partida activa")
  game = s["player"]
  s["hint"] = None
  if op == "step":
    _step()
  elif op == "hint":
    if s["mode"] != "learn" or game.finished or not game.started:
      pass
    elif s["hints"] >= HINT_LIMIT:
      s["message"] = f"Ya usaste tus {HINT_LIMIT} pistas."
    else:
      advice = pista(game.observation())
      s["hint"] = advice["casilla"]
      # Solo cuenta como pista usada si de verdad señala una casilla segura.
      s["hints"] += advice["casilla"] is not None
      s["message"] = (advice["explicacion"]["texto"] if advice["casilla"] is not None
                      else advice["texto"])
  elif s["mode"] != "demo":
    row, col = int(request["r"]), int(request["c"])
    before = game.finished
    s["message"] = game.reveal(row, col) if op == "open" else game.toggle_flag(row, col)
    if game.finished and not before and s["mode"] == "learn" and not s["custom"]:
      s["message"] += " " + s["adaptive"].record(game.won, s["hints"])
  return _snapshot()


def action_json(text: str) -> str:
  """Misma operación con texto JSON, para el puente con JavaScript."""
  return json.dumps(action(json.loads(text)), ensure_ascii=False)
