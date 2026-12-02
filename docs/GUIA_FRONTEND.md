# Guía para el frontend

Qué ofrece hoy la parte Python, qué falta y qué reglas no deben romperse al construir la
interfaz React. El frontend todavía no existe; esta guía es el punto de partida.

## Reglas del juego (fuente única: Python)

- **Inicio seguro de zona:** el primer clic, en cualquier casilla, y sus vecinas nunca
  tienen mina; el primer clic siempre muestra 0 y abre una región. Las minas se colocan
  después del primer clic (`Minesweeper.place_mines` en `adaptive_game.py`).
- **Niveles** (`LEVELS` en `adaptive_game.py`):

  | Nivel | Tablero | Minas |
  |---|---|---|
  | Fácil | 5×5 | 3 |
  | Intermedio | 6×6 u 8×8, sorteado por partida | 6 / 9 |
  | Difícil | 10×10 | 15 |
  | Personalizado | 4–12 filas y columnas | 1 a min(casillas − 9, casillas / 4) (`BoardSpec`) |

- Cada partida nueva usa otra semilla, así que el tablero cambia. El Intermedio debe
  mostrar qué tablero tocó (por ejemplo «Intermedio (sorteado): 8x8, 9 minas»).
- **Adaptación automática** (`AdaptiveSession`): cada 5 partidas terminadas sube de nivel
  con ≥4 victorias y ≤1 pista de media, y baja con ≤1 victoria o ≥3 pistas de media.
  El nivel elegido a mano es el inicial; el Personalizado no adapta.

No reimplementes estas reglas en JavaScript: si se duplican, acabarán siendo distintas.

## Contrato del asesor (`advisor.py`)

Funciones puras: reciben solo lo visible y nunca reciben ni devuelven minas ocultas. El
contrato completo está en [ARQUITECTURA_MULTITABLERO.md](ARQUITECTURA_MULTITABLERO.md),
sección «Contrato del asesor». Coordenadas JSON desde 0; los textos para el niño, desde 1.

Entrada (`observacion_desde_json`), estado real de un 5×5 tras abrir la esquina:

```json
{"schema_version": 1, "rows": 5, "cols": 5, "mines": 3, "start": "zone",
 "first_click": [0, 0],
 "opened": [[0,0,0],[0,1,0],[0,2,1],[1,0,0],[1,1,0],[1,2,1],[2,0,1],[2,1,1],[2,2,2]]}
```

- `recomendar(obs)` → la jugada del agente con su explicación:

  ```json
  {"schema_version": 1, "casilla": [2, 3], "tipo": "deduccion", "p_mina": "0/1",
   "exacto": true, "explicacion": {"regla": "par_de_pistas",
   "pistas": [[0, 2, 1], [1, 2, 1]], "texto": "El 1 en (1, 3) y el 1 en (2, 3) ..."}}
  ```

  `tipo` es `deduccion` (casilla segura con certeza) o `adivinanza` (menor riesgo, puede
  perder). `regla`: `pista_cumplida`, `par_de_pistas`, `conteo_global`, `menor_riesgo`
  (y `zona_inicial`, que solo aparece en observaciones construidas a mano).
- `pista(obs)` → lo mismo si hay una casilla segura; si no,
  `{"schema_version": 1, "casilla": null, "texto": "No hay ninguna casilla segura con lo que se ve; toca arriesgar."}`.
  Úsala para el botón de pista del niño: nunca señala una casilla insegura.
- `analizar(obs)` → riesgo de cada casilla cerrada:
  `{"fila": 0, "columna": 3, "p_mina": "1/11", "p": 0.0909, "estado": "incierta"}`
  (`estado`: `segura`, `mina` o `incierta`).
- Entradas inválidas lanzan `ValueError`; muéstralo como error, no lo ignores.

Para ver al asesor jugar: `.venv/bin/python main.py demo-advisor --board 6x6-6 --seed 42`.

## Resultados que se pueden citar

Evaluación final con zona segura y primer clic aleatorio, 5.000 tableros por nivel
([RESULTADOS_MULTITABLERO.md](RESULTADOS_MULTITABLERO.md), sección «Resultado final con
inicio seguro de zona»): el asesor gana 91,08 % en Fácil, 91,98 % en 6×6, 93,20 % en
8×8 y 92,54 % en Difícil; sus pistas seguras tuvieron 0 errores. No hay tasa medida para
el Personalizado, y estas cifras no miden aprendizaje de los niños.

## API de partida (`game_api.py`)

Protocolo de una sola función, sin servidor y solo con la biblioteca estándar, para correr
en el navegador con Pyodide (el agente va dentro del frontend) o en pruebas:
`action({"op": ...})` o `action_json(texto)`. Devuelve siempre el estado visible; las minas
ocultas nunca salen de Python.

| `op` | Parámetros | Qué hace |
|---|---|---|
| `new` | `mode` (`learn`, `race`, `demo`), `level` (1–3) o `board` (`"4x7-5"`), `continue`, `seed` | Crea la partida. `continue: true` conserva la adaptación de nivel. |
| `open` / `flag` | `r`, `c` (desde 0) | Abre o marca una casilla del jugador. |
| `hint` | — | Pista del asesor (solo `learn`; máximo 5; solo cuenta si señala una casilla segura). |
| `step` | — | Una jugada del agente en su propio tablero (`race` y `demo`). Tras abrir, marca con bandera las minas que deduce con certeza. |

- `learn`: el niño solo, con pistas y adaptación de nivel (no aplica al Personalizado).
- `race` (desafío): el niño y el agente juegan tableros **distintos** del mismo nivel
  (semillas distintas), para que el niño no pueda copiar al agente. Juegan a la vez: el
  frontend llama a `step` con el ritmo elegido mientras el niño abre casillas.
- `demo`: el agente juega solo en su tablero, que empieza cerrado; cada `step` avanza una jugada.
- El agente es el asesor probabilístico: no aprende ni usa modelos entrenados.
- Respuesta: `player` y `rival` (`board`, `rows`, `cols`, `mines`, `opened`, `flags`,
  `finished`, `won`), `message`, `hint`, `hints`, `hint_limit`, `turns`, `level`, `mode`
  y `policy`. Los errores de entrada lanzan `ValueError`.


## Reglas que no deben romperse

- El navegador nunca debe recibir las posiciones de minas de una partida en curso.
- Las pistas solo pueden señalar casillas con `tipo: "deduccion"`.
- No cambies reglas, niveles ni minas sin medir de nuevo y actualizar
  `docs/RESULTADOS_MULTITABLERO.md`.
- Antes de subir cambios de Python: `.venv/bin/python -m unittest discover -s tests -q`.
