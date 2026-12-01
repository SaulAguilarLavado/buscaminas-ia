# Arquitectura multitablero para buscaminas-ia

**Estado:** arquitectura con antecedentes del código base y resultados históricos.
La decisión vigente de la etapa 6, paso 3 es zona segura en todo `play` y niveles
5x5-3, 6x6-6/8x8-9 y 10x10-15. Los resultados conservan su entorno y procedencia.
**Base de código:** commit `2f14542` (rama `main`), más un cambio sin commit en `main.py`
(`demo-agent` acepta `--seed 0`).
**Documento principal:** quien implemente debe tratar este archivo como la especificación
y revisar el código actual antes de cada etapa.
**Revisión 2026-11-17:** se resolvió la contradicción entre la identificación obligatoria del
entorno y la conservación intacta de los artefactos publicados del 5×5 (sección 1.3).

## 0. Objetivo y alcance

Un Buscaminas que apoye el razonamiento de estudiantes de primaria mediante pistas
explicativas y dificultad adaptativa. Además, un agente que pueda jugar y ser evaluado en
varios tamaños de tablero.

Dentro del alcance: tableros rectangulares, cálculo de riesgo escalable, modelos y
evaluación por tablero, comandos CLI nuevos, pruebas de aceptación.

Fuera del alcance de esta fase:

- Integrar el clasificador de Kaggle en pistas o en el agente. Sigue separado hasta
  validar su seguridad (recall de minas de 16,5 % en el conjunto de prueba actual).
- Cambiar el frontend (`frontend-buscaminas-ia`, React + Vite).
- Afirmar que una tasa de victorias demuestra mejora cognitiva o educativa. Eso exige una
  evaluación aparte con estudiantes.

## 1. Reglas de inicio: dos regímenes distintos

El motor conserva **dos reglas de inicio** para reproducir los experimentos. `play` usa
actualmente `zone` en todos los modos. No deben mezclarse en resultados,
nombres de archivos ni afirmaciones.

| | Regla A: `start=cell` | Regla B: `start=zone` |
|---|---|---|
| Dónde se usa | Experimentos anteriores y pruebas de compatibilidad | `play` actual y experimentos con zona segura |
| Casillas protegidas | Solo la primera casilla abierta | La primera casilla y sus vecinas (hasta 9) |
| Primer clic | Según el experimento | Cualquiera en `play`; central en el experimento legado; aleatorio en la nueva evaluación |
| Implementación | `Minesweeper(size, mines, seed)` con `safe_start=False` (`adaptive_game.py`, `place_mines`) | `safe_start=True`; el primer clic muestra 0 y abre una región, incluso en bordes y esquinas |
| Distribuciones en 5×5 con 3 minas | C(24, 3) = 2.024 por primer clic | C(16, 3) = 560 con primer clic central |
| Adivinanzas forzadas | Posibles desde la primera jugada | Posibles solo desde la segunda región |

**Decisión aprobada, etapa 6 paso 3: `play` usa la regla B (zona).** El jugador
elige cualquier primera casilla: ella y sus vecinas no tienen minas. Fácil es
5x5-3; Intermedio sortea 6x6-6/8x8-9 por semilla; Difícil es 10x10-15. El
Personalizado conserva `--board` y la práctica sin adaptación, con la misma zona segura.
Los registros `cell/center` anteriores son antecedentes de la regla sustituida.

**Decisión (cerrada): los resultados del agente nombran su entorno.** Un *entorno* es la
terna `board_id`, `start` (`cell|zone`) y `first_click` (`center|random|player`). Los comandos
del agente reciben `--board`, `--start` y `--first-click`; los valores por defecto (`5x5-3`,
`zone`, `center`) reproducen el experimento publicado del 5×5. Dónde y cómo se identifica el
entorno, y a qué artefactos se aplica, está definido en la sección 1.3.

### 1.1 Qué significa el 91,43 % publicado

- **91,43 % = 512/560** es el **óptimo exacto bajo la regla B con primer clic central**,
  sobre las 560 distribuciones equiprobables, ganando al abrir las 22 casillas seguras.
  Está **medido** y verificado (`python main.py verify-optimal`,
  `artifacts/optimal_solution.json`, pruebas en `tests/`).
- No es una propiedad de «el Buscaminas 5×5» en general. Con otra regla de inicio, otro
  primer clic u otro tablero, el máximo posible es otro número.
- El agente Q entrenado y la política de probabilidad mínima alcanzan exactamente 512/560
  en ese entorno. Ese resultado no demuestra que Q-learning supere a la política sin
  aprendizaje: nada puede superar el óptimo.

### 1.2 Efecto de cambiar las reglas sobre ese resultado

**Medido** (exhaustivo sobre todas las distribuciones, 5×5 con 3 minas, política de
probabilidad mínima con desempate fijo, calculada con un script desechable independiente de
`Belief`; el óptimo exacto solo está demostrado para B con clic central). Cada fila agrupa los
primeros clics equivalentes por simetría:

| Primer clic (multiplicidad) | Regla B: victorias / distribuciones | Regla A: victorias / distribuciones |
|---|---|---|
| Esquina (0,0) (×4) | 1207/1330 = 90,75 % | 1763/2024 = 87,10 % |
| Borde junto a esquina (0,1) (×8) | 879/969 = 90,71 % | 1701/2024 = 84,04 % |
| Borde central (0,2) (×4) | 878/969 = 90,61 % | 1700/2024 = 83,99 % |
| Interior (1,1) (×4) | 508/560 = 90,71 % | 1644/2024 = 81,23 % |
| Interior (1,2) (×4) | 510/560 = 91,07 % | 1641/2024 = 81,08 % |
| Centro (2,2) (×1) | **512/560 = 91,43 %** (óptimo exacto) | 1619/2024 = 79,99 % |
| Media con los 25 primeros clics equiprobables | 90,79 % | 83,44 % |

Lectura de la tabla (son tasas de una política concreta, cotas inferiores del óptimo, salvo
la celda en negrita):

| Escenario | Efecto sobre el 91,43 % publicado |
|---|---|
| `play` anterior con regla A (antecedente) | El 91,43 % no describía ese entorno. |
| El agente se evalúa con regla B y otro primer clic | La tasa baja ligeramente (90,6 %–91,1 % en la tabla), porque cambia el número de distribuciones y de casillas protegidas. |
| El agente se evalúa con regla A | La tasa baja de forma clara: 79,99 % con clic central y 87,10 % con clic en esquina; media de 83,44 % con primer clic uniforme. Con regla A el jugador se enfrenta a más adivinanzas forzadas. |
| El experimento 5×5 pasa a regla A | El 91,43 % deja de ser válido: hay que regenerar artefactos nuevos y no presentarlos como mejora ni como pérdida respecto al experimento anterior. |
| `play` actual con regla B | El óptimo 91,43 % solo está demostrado para 5x5-3 con clic central; no es una tasa de cualquier nivel ni de cualquier primer clic. |

El **óptimo exacto bajo la regla A no se calculó**: la búsqueda exacta no terminó tras varios
minutos de ejecución para el primer clic central (2.024 distribuciones, muchos más estados de información que con
560). Las tasas de la columna A son por tanto cotas inferiores del óptimo, y no se sabe
cuánto se alejan de él. Un cálculo exacto exigiría optimizar `optimal_solver.py`.


Consecuencias que debe respetar la implementación:

1. **El 91,43 % tiene alcance limitado.** En `play` con zona solo describe el
   óptimo del 5x5-3 si el jugador abre el centro. La evaluación `zone/random`
   no garantiza esa tasa para una elección arbitraria del jugador.
2. **`Belief` solo es válido para la regla B.** Su constructor lanza `ValueError` si
   `safe_start` es falso (`rl_agent.py`), así que no hay riesgo de mezclar reglas en
   silencio. El motor de probabilidad nuevo (sección 4) debe recibir la regla en su
   `Observation` y soportar ambas.
3. **La tabla Q publicada** (`artifacts/rl_q_values.json`) se entrenó bajo la regla B.
   Sus estados (`cubeta de probabilidad:vecinas cerradas`) tienen el mismo formato bajo
   la regla A, pero **no se ha medido** si transfiere bien. No debe usarse bajo la regla A
   sin evaluarla.
4. **Si el experimento pasara a la regla A**, hay que generar artefactos nuevos y versionados
   en otra ruta, nunca sobrescribir los del 5×5 con regla B, y no compararlos como mejora
   directa (mismo error que ya ocurrió con el 43,7 % de una versión anterior).
5. **Con `play` bajo la regla B**, el 91,43 % solo describe el techo para
   un primer clic central. Para otros primeros clics, la política de probabilidad mínima
   gana entre 90,6 % y 91,1 % (medido); su óptimo exacto no se calculó.
6. **Identificación del entorno:** ver la sección 1.3. Es obligatoria en los artefactos
   nuevos; los artefactos publicados del 5×5 no se modifican y se identifican con un
   manifiesto externo.

### 1.3 Identificación del entorno y artefactos publicados

**Hechos verificados (commit base `2f14542`).** Ninguno de los 15 archivos versionados bajo
`artifacts/` contiene los campos `board_id`, `start` ni `first_click`. Algunos describen el
tablero en prosa (`"tablero": "5x5, 3 minas; inicio seguro central (2, 2)"` en
`rl_metrics.json` y `policy_comparison.json`; sin el primer clic en `optimal_solution.json`).
Los CSV, la tabla Q y las gráficas no llevan ningún dato de entorno. Además, `.gitignore`
contiene `artifacts/`, y esos archivos están versionados porque se añadieron a la fuerza.

**Decisión (cerrada): alcance de la regla de identificación.**

1. **Aplica a todo artefacto nuevo** producido por el código nuevo (regla R-ENT, abajo).
2. **No se aplica retroactivamente** al conjunto legado, que permanece **byte a byte
   intacto**. No se añaden campos a sus JSON, ni columnas a sus CSV, ni texto a sus gráficas.
3. **Los artefactos legados se identifican con un manifiesto externo**, sin tocarlos:
   `docs/legacy_5x5_manifest.json`, creado en la etapa 0. Declara
   `entorno = {board_id: "5x5-3", start: "zone", first_click: "center"}` y el SHA-256 de cada
   archivo del conjunto legado. (Se ubica en `docs/` y no en `artifacts/` porque `.gitignore`
   excluye `artifacts/`.)

**Conjunto legado.** Lista cerrada de los 15 archivos versionados bajo `artifacts/` en el
commit base:

- Del agente (identificados por el manifiesto como `5x5-3 / zone / center`):
  `rl_q_values.json`, `rl_metrics.json`, `learning_curve.csv`, `learning_curve_early.csv`,
  `learning_curve_early.json`, `policy_comparison.json`, `optimal_solution.json`,
  `figures/victorias_agente.png`, `figures/curva_aprendizaje.png`,
  `figures/charts_manifest.json`.
- Del clasificador (sin tablero, fuera de la regla de entorno pero dentro de la verificación
  de hashes): `cell_classifier.joblib`, `data_summary.json`, `model_metrics.json`,
  `figures/matriz_confusion.png`, `figures/metricas_clasificador.png`.

No pertenecen al conjunto legado `artifacts/history/` ni `artifacts/.matplotlib/` (locales y
no versionados).

**Artefactos nuevos: regla R-ENT (obligatoria).** Toda salida bajo `artifacts/boards/**`,
con rutas `artifacts/boards/<board_id>/<start>_<first_click>/`, y toda salida de
`evaluate-agent`, `bench-engine` y `verify-engine`, o de `train-agent`, `report-charts` y
`demo-agent` con un entorno distinto del legado. Cómo lleva el entorno cada tipo:

| Tipo | Identificación obligatoria |
|---|---|
| JSON | Clave de primer nivel `"entorno": {"board_id", "start", "first_click", "schema_version"}` con `schema_version` ≥ 2. |
| Tabla Q (`q_values.json`) | Formato nuevo `{"entorno": {...}, "feature_version": "v1", "valores": {...}}`. `model_card.json` repite `entorno`. |
| CSV | Archivo acompañante `<nombre>.meta.json` con `entorno` y el SHA-256 del CSV. El CSV no cambia de columnas. |
| PNG | Los tres valores en el subtítulo visible, y una entrada con `entorno` por figura en el `charts_manifest.json` de su carpeta. |
| Texto de `demo-agent` (entorno no legado) | Primera línea `Entorno: board_id=..., start=..., first_click=...`. |
| Ruta | La carpeta repite la terna y debe coincidir con el contenido. Para `first_click=random`, `entorno` documenta la regla: «uniforme, derivada de la semilla del tablero». |

**Resolución del entorno por comando** (valores por defecto: `5x5-3`, `zone`, `center`;
`--start` y `--first-click` los aceptan `train-agent`, `demo-agent`, `evaluate-agent`,
`bench-engine` y `report-charts`; `play` no los acepta):

| Comando | Si el entorno resuelto es el legado | Si es otro entorno |
|---|---|---|
| `train-agent`, `report-charts`, `demo-agent` | Comportamiento legado: mismas rutas y esquemas, sin campos nuevos; `demo-agent` imprime exactamente la salida de hoy. | Rutas y esquemas nuevos con `entorno`. |
| `compare-policies`, `probe-early`, `verify-optimal` | Comportamiento legado. | Error claro que remite a `evaluate-agent`. |
| `evaluate-agent`, `bench-engine`, `verify-engine` | Siempre rutas y esquemas nuevos, incluso con el entorno legado (`artifacts/boards/5x5-3/zone_center/`); permite comparar el motor nuevo con los resultados legados. | Rutas y esquemas nuevos. |

**Prohibiciones durante la implementación y la aceptación.**

- Ninguna etapa ejecuta `train-agent`, `compare-policies`, `probe-early`, `verify-optimal` ni
  `report-charts` con el entorno legado contra el `artifacts/` real. Las pruebas usan
  directorios temporales.
- Ningún comando nuevo de la CLI escribe fuera de `artifacts/boards/**`. El manifiesto
  `docs/legacy_5x5_manifest.json` se crea una sola vez en la etapa 0, no con un comando de la CLI.
- Regenerar el conjunto legado es un acto explícito y aparte del dueño del proyecto (archivar
  con `archive_previous`, actualizar el manifiesto con justificación). Queda fuera de los
  criterios de aceptación de esta fase.

**Citas en texto** (README, informes, gráficas nuevas): toda cifra nombra su terna. Para las
cifras del conjunto legado se escribe `5x5-3 / zone / center`.

## 2. Diagnóstico del código base (antecedente)

Verificado leyendo el código en el commit base:

- `LEVELS = {1: (5, 3), 2: (6, 6), 3: (8, 10)}` (`adaptive_game.py:8`). Los tres niveles
  son cuadrados.
- `AdaptiveSession` (`adaptive_game.py:12-33`) cierra una ventana cada cinco partidas
  terminadas. **Sube** con al menos 4 victorias y media de pistas ≤ 1. **Baja** con ≤ 1
  victoria o media de pistas ≥ 3 (se evalúa después de la condición de subir, así que 5
  victorias con media de pistas ≥ 3 bajan de nivel). **Mantiene** en los demás casos. El
  nivel se limita a 1–3 y la ventana se vacía tras cada evaluación.
- Una partida abandonada con `salir` no se registra (`main.py`, `run_game`).
- `play(seed)` pasa la **misma semilla a cada partida** (`main.py`, `play` →
  `run_game`), así que con `--seed` el tablero se repite en cada partida del mismo nivel.
- `train-agent`, `demo-agent`, `compare-policies`, `probe-early` y `verify-optimal` están
  limitados al 5×5 con 3 minas, regla B y primer clic central (`board_rules.py`).
- El clasificador (`dataset_pipeline.py`) no se importa desde el agente ni desde `play`.
- Los artefactos del 5×5 están versionados y varias rutas están fijas en el código:
  `artifacts/rl_q_values.json`, `rl_metrics.json`, `learning_curve*.csv`,
  `policy_comparison.json`, `optimal_solution.json` y las gráficas.
- Ninguno de esos artefactos incluye `board_id`, `start` ni `first_click` (sección 1.3).

### 2.1 Supuestos de tablero cuadrado que hay que cambiar

| Archivo | Lugar | Supuesto |
|---|---|---|
| `adaptive_game.py` | `Minesweeper.__init__` | un solo `size`; validación `size < 2` y `size * size` |
| `adaptive_game.py` | `valid` | `0 <= fila, columna < self.size` |
| `adaptive_game.py` | `place_mines` | recorre `range(self.size)` dos veces |
| `adaptive_game.py` | `reveal` | victoria si `len(opened) == size * size - mine_count` |
| `adaptive_game.py` | `visible_board` | `range(self.size)` para filas y columnas |
| `main.py` | `show_board` | encabezado de columnas con `game.size` |
| `main.py` | `run_game` | mensaje `f"{game.size}x{game.size}"` |
| `board_rules.py` | `SIZE`, `CELLS`, `SAFE_CELLS`, `_PROBE`, `all_layouts`, `game_for_*` | constantes de 5×5 |
| `rl_agent.py` | `_tables` | índice de bit `fila * SIZE + columna`; `Belief` exige (SIZE, MINES) |
| `optimal_solver.py`, `evaluate.py` | importan `SIZE`, `CELLS`, `SAFE_CELLS` | 5×5 fijo |

### 2.2 Escalado del enfoque actual de `Belief`

**Medido** en este equipo con un script desechable (enfoque de máscaras de bits de
`Belief`, 6×6 con 6 minas y zona 3×3 protegida):

| Tablero | Distribuciones con zona 3×3 protegida | Sin proteger vecinas |
|---|---|---|
| 5×5 / 3 minas | 560 | 2.024 |
| 4×7 / 5 minas | 11.628 | 80.730 |
| 6×6 / 6 minas | 296.010 | 1.623.160 |
| 8×8 / 10 minas | 29.248.649.430 | 127.805.525.001 |

En 6×6: unos 33 ms por casilla abierta nueva y 477 ms por cálculo de probabilidades, del
orden de 0,8 s por jugada. **Estimación** (no medida): 10.000 episodios de unas 10 jugadas
serían del orden de 20 horas por corrida. En 8×8 la enumeración es imposible.

## 3. Decisiones de arquitectura

### D1. Dos adaptaciones, separadas

- **Adaptación del niño:** `AdaptiveSession`, basada en reglas y solo en los resultados del
  niño. No usa el agente ni datos de entrenamiento.
- **Entrenamiento del agente:** offline, por tablero, solo con semillas de tableros. No usa
  datos de niños.
- Reglas de nivel (valores por defecto idénticos a los actuales): ventana de 5 partidas
  terminadas en el nivel actual; **sube** con ≥ 4 victorias y media de pistas ≤ 1;
  **baja** con ≤ 1 victoria o media de pistas ≥ 3; **mantiene** en los demás casos.
- Cambios propuestos:
  - Los umbrales pasan a una dataclass `AdaptationRules` con los valores actuales.
  - Las partidas abandonadas se cuentan aparte y no entran en la ventana.
  - Se guarda un `GameResult` (nivel, `board_id`, victoria, pistas, jugadas, segundos) sin
    datos personales.
  - Semilla por partida derivada: la primera partida usa `--seed` tal cual y las siguientes
    `seed + índice`.
  - El mensaje de cambio de nivel explica el motivo.
- Los umbrales actuales **no están validados con estudiantes**. Cambiarlos requiere esa
  prueba.

### D2. Tablero rectangular y modo personalizado

- Se añade `BoardSpec(rows, cols, mines)` con id `RxC-M` (por ejemplo `4x7-5`).
- `Minesweeper(size, mine_count, seed, safe_start)` conserva su firma. Se añade `cols` como
  argumento por palabra clave (`None` significa tablero cuadrado). `LEVELS` define Fácil 5x5-3, Intermedio sorteado 6x6-6/8x8-9 y Difícil 10x10-15. Se añaden propiedades `rows` y `cols`; `size` solo es válido en tableros
  cuadrados.
- **Modo personalizado (sí):** `play --board 4x7-5`, como práctica. No modifica el nivel
  adaptativo y no entrena nada.
- **Límites propuestos:** filas y columnas entre 4 y 12; al menos 16 casillas; minas entre
  1 y `min(casillas − 9, floor(0,25 · casillas))` (para 4×7, máximo 7). Mensajes de error en
  español.
- En un tablero personalizado `demo-agent` usa la política de probabilidad mínima,
  etiquetada como tal, porque no existe modelo Q para ese tamaño.

### D3. Cálculo de riesgo escalable (`ProbabilityEngine`)

Se crea un módulo `probability.py` que **no enumera distribuciones completas**.

- **Entrada:** `Observation` con filas, columnas, minas, casillas abiertas con su número,
  primer clic y regla de inicio (`start`). Las banderas se ignoran, porque el jugador puede
  colocarlas mal.
- **Puente único:** `Minesweeper.observation()` es la única vía del motor hacia el juego.
  Nunca debe leer `game.mines` para decidir. Una prueba con `game.mines` envenenado lo
  verifica.
- **Algoritmo:**
  1. Cada número abierto con vecinas cerradas da una restricción: suma de minas en esas
     vecinas = número.
  2. Las casillas cerradas junto a una abierta forman la frontera, dividida en componentes
     conectados por restricciones compartidas. El resto es el interior.
  3. Por componente, una búsqueda con retroceso y propagación cuenta las asignaciones
     válidas según su número de minas `k` y, por casilla, cuántas la incluyen.
  4. Se combinan los componentes con la cuenta global de minas: el interior recibe las minas
     restantes de C(interior, restantes) maneras.
  5. Salen probabilidades exactas (enteros o fracciones), con el mismo comportamiento de
     igualdad que `Belief` para los desempates.
- **Regla de inicio:** `start=zone` marca como seguras las vecinas protegidas; `start=cell`
  solo la casilla abierta. Ambas deben probarse.
- **Límites de tiempo y memoria:**
  - Tope de 200.000 nodos de búsqueda por componente y unos 100 ms por decisión.
  - Si se supera, cae a un respaldo local con `exact=False` (por casilla, el máximo de
    «minas restantes / cerradas» entre sus restricciones; para el interior, la densidad
    global). Toda evaluación informa la fracción de decisiones no exactas.
  - Memoria O(casillas de frontera × minas por componente), sin listas de distribuciones.
    El benchmark verifica un pico por debajo de 64 MB con `tracemalloc`.
  - Que un 8×8 típico quede en milisegundos es una **expectativa no medida**.
- `Belief` y `optimal_solver.py` se conservan como referencia exacta del 5×5 con regla B.

### D4. Entrenamiento y modelos por nivel

- **Una tabla Q por tablero y por regla** (`board_id`, `start`, `first_click`). El estado
  actual (cubeta de probabilidad + vecinas cerradas) no depende del tamaño, pero las
  densidades difieren (12,0 %, 16,7 % y 15,6 % en los tres niveles) y no hay evidencia de
  transferencia entre tableros.
- La política compartida es **solo un experimento**: se entrena con una mezcla de tableros
  y se acepta si en cada nivel no es peor que la separada por más de 1 punto porcentual
  (diferencia pareada con intervalo de confianza). No se acepta por defecto.
- **Rasgos versionados** (`feature_version`). La versión `v1` es la actual y mantiene válido
  el modelo del 5×5. Una `v2` (rasgos de frontera/interior y densidad) solo se añade si la
  evaluación demuestra que `v1` es insuficiente.
- **Guardado:** `artifacts/boards/<board_id>/<start>_<first_click>/q_values.json` más
  `model_card.json`, ambos con `entorno` (formato de la sección 1.3). La tarjeta añade versión
  de rasgos, hiperparámetros, semillas, hash del código y hash de la tabla. El cargador
  rechaza un modelo cuyo `entorno` no coincida con el solicitado.
- **Compatibilidad:** el modelo del 5×5 con regla B sigue en `artifacts/rl_q_values.json`
  sin cambios, en su formato legado (tabla plana sin `entorno`). El cargador nuevo acepta
  ambos formatos y trata el legado como el entorno `5x5-3 / zone / center`.
- **Valor del aprendizaje:** en el 5×5, Q solo iguala a la política de probabilidad mínima.
  En los niveles nuevos puede ocurrir lo mismo. Si no hay ganancia medida, el producto usa
  el motor de probabilidad y Q queda como artefacto de investigación.

### D5. Protocolo de evaluación por tamaño

- **5×5 con regla B:** exhaustivo sobre 560 distribuciones, sin cambios.
- **Otros tableros:** semillas de tableros disjuntas:
  - entrenamiento: `[0, 1.000.000)`;
  - validación (curva de aprendizaje): `[1.000.000, 1.002.000)`;
  - prueba (solo al final): `[2.000.000, 2.000.000 + N)` con N = 5.000 (unos ±1,2 puntos
    porcentuales con p ≈ 0,8).
- Todas las políticas usan las **mismas semillas de tablero**. Las semillas de desempate son
  independientes y cada partida reinicia `Random(semilla_de_desempate)`, como en el 5×5.
- **Entornos de evaluación, siempre separados:**
  - primario: `start=zone`, `first_click=center` (comparable con el 5×5 publicado);
  - secundario: `start=cell`, `first_click=random` derivado de la semilla del tablero
    (representativo de `play`).
  - Cada entorno escribe en su propia carpeta y sus archivos llevan `entorno` (sección 1.3).
- **Políticas:** aleatoria, solo lógica (abre casillas con probabilidad 0 y, si no hay,
  elige al azar), probabilidad mínima, Q sin entrenar, Q entrenada.
- **Métricas:** victorias con intervalo de Wilson y diferencias pareadas con la política de
  probabilidad mínima; jugadas por partida; adivinanzas forzadas; tiempo por jugada
  (p50, p95, p99, máximo); fracción de decisiones exactas.
- **Curva de aprendizaje:** al menos 5 corridas, epsilon calculado con el calendario
  completo, checkpoints densos al inicio y espaciados después (como en el 5×5), evaluados
  en las semillas de validación.
- **No se promete ≥ 90 %.** Fuera del 5×5 no hay óptimo exacto; el informe da la brecha
  respecto a la política de probabilidad mínima, nunca un techo teórico.

### D6. Comandos CLI

Ninguna opción actual se elimina ni cambia de significado. Con el entorno por defecto (`--board
5x5-3`, `--start zone`, `--first-click center`), `train-agent`, `demo-agent` y `report-charts`
producen las mismas rutas y los mismos esquemas de hoy, sin campos nuevos; con cualquier otro
entorno escriben en `artifacts/boards/**` con `entorno` obligatorio. La tabla completa de
resolución está en la sección 1.3. `--level` solo existe en `play`: 1 Fácil 5x5-3, 2 Intermedio sorteado 6x6-6/8x8-9, 3 Difícil 10x10-15; los comandos del agente y del motor usan `--board` (por defecto 5x5-3).

| Comando | Función |
|---|---|
| `play` | Progresión adaptativa con zona segura en cualquier primer clic. Con `--board 4x7-5`, práctica sin adaptación y con la misma protección. |
| `train-agent --board 6x6-6 [--start zone] [--first-click center]` | Entrena por semillas; salida en `artifacts/boards/6x6-6/zone_center/`. |
| `evaluate-agent --board 6x6-6 [--start ...] [--first-click ...]` | Compara las 5 políticas con el protocolo D5. |
| `demo-agent --board 6x6-6 --seed S` | Partida automática con el modelo de ese tablero. |
| `bench-engine --board B` | Tiempo, memoria y fracción exacta del motor. |
| `verify-engine` | Compara el motor con `Belief` y con fuerza bruta. |
| `report-charts --board B` | Gráficas por tablero. |

`compare-policies`, `probe-early` y `verify-optimal` siguen siendo solo 5×5 con regla B y
primer clic central. Con otro entorno devuelven un error claro que remite a
`evaluate-agent`.

## 4. Plan de implementación por etapas

Cada etapa termina con sus pruebas en verde y sin modificar ningún archivo del conjunto
legado (sección 1.3), lo que se comprueba contra `docs/legacy_5x5_manifest.json`.

- **Etapa 0 – Línea base.** Guardar un resultado de referencia de `demo-agent --seed 42`.
  Crear `docs/legacy_5x5_manifest.json` con el `entorno` legado y el SHA-256 de cada uno de
  los 15 archivos del conjunto legado, calculados sin modificarlos. Añadir una prueba que
  compare los hashes actuales con el manifiesto. Confirmar que pasan los tests actuales.
  Resolver el cambio sin commit de `main.py`.
- **Etapa 1 – Motor rectangular** (`adaptive_game.py`, `main.py`): `BoardSpec` con
  validación; `Minesweeper(..., cols=None)`; ajustar `valid`, `place_mines`, `reveal`,
  `visible_board`, `show_board` y `run_game`; añadir `observation()` y `from_spec`.
- **Etapa 2 – Adaptación del niño** (`adaptive_game.py`, `main.py`): `AdaptationRules`,
  `GameResult`, abandonos, semillas por partida, `play --level/--board`.
- **Etapa 3 – Motor de probabilidad** (`probability.py` nuevo, tests, `bench-engine`,
  `verify-engine`).
- **Etapa 4 – Núcleo del agente por tablero** (`boards.py` nuevo, `rl_agent.py`,
  `model_io.py` nuevo): helpers por `BoardSpec` y regla, `keys` con el motor, guardado y carga
  con `model_card`, ambos con `entorno`. El 5×5 con regla B sigue usando `Belief` y sus rutas
  legadas.
- **Etapa 5 – Evaluación** (`evaluate_boards.py` nuevo, `reports/plots.py`): política de
  solo lógica, rangos de semillas, intervalos de Wilson, tiempos, gráficas por tablero. Si se
  quiere el óptimo exacto bajo la regla A, parametrizar `optimal_solver.py` por primer clic y
  regla (ver sección 6.1 sobre su coste). Escribir `entorno` en cada JSON, el `.meta.json` de
  cada CSV y la entrada por figura en `charts_manifest.json`; añadir la función de comprobación
  `check_environment_metadata` (prueba 10).
- **Etapa 6 – Medición** (ejecución, no código): `bench-engine` primero; luego 6×6 y 8×8; el
  experimento de política compartida solo tras tener ambos.
- **Etapa 7 – Opcional, fuera de esta fase:** pistas escalonadas basadas en el motor y una API
  para el frontend React.

## 5. Pruebas de aceptación

1. **Compatibilidad y conjunto legado intacto.** Los tests actuales pasan sin cambios.
   `demo-agent --seed 42` reproduce el resultado de referencia. Los 15 archivos del conjunto
   legado conservan sus hashes SHA-256 contra `docs/legacy_5x5_manifest.json` tras ejecutar
   todas las pruebas de cada etapa, y `git status` no muestra cambios en ellos. Ninguna prueba
   ni comando de etapa ejecuta los generadores legados contra el `artifacts/` real.
   `verify-optimal` sigue dando 512/560 (en un directorio temporal).
2. **Reglas de inicio.** En 2.000 semillas por nivel y por personalizado 4x7-5,
   el centro, un borde y una esquina abren número 0 y protegen su zona. Para
   compatibilidad, el constructor con `safe_start=False` conserva la protección
   de una sola casilla y `Belief` sigue rechazando ese modo.
3. **Motor rectangular.** En 4×7 las esquinas tienen 3 vecinas; pruebas de flood, victoria y
   dimensiones de `visible_board`; los límites de `BoardSpec` devuelven error claro.
4. **Adaptación.** Una tabla de escenarios de 5 partidas cubre subir, bajar y mantener, y los
   casos límite: nivel 1 que baja, nivel 3 que sube, 5 victorias con media de pistas ≥ 3 que
   baja, un abandono que no cuenta y semillas distintas por partida.
5. **Motor de probabilidad.**
   - Igualdad exacta con `Belief` en al menos 5.000 estados alcanzables del 5×5 con regla B.
   - Igualdad con fuerza bruta en al menos 200 estados parciales de 4×7/5 y en el 5×5 con
     regla A (2.024 distribuciones por primer clic).
   - La política de probabilidad mínima basada en el motor gana 512/560 en el 5×5 con regla
     B, exhaustivo.
   - No lee minas ocultas (prueba con `game.mines` envenenado).
6. **Rendimiento.** `bench-engine` informa p95 por jugada, pico de memoria y fracción de
   decisiones exactas. El umbral de 100 ms por decisión es un objetivo que se mide; si no se
   cumple, se documenta.
7. **Reproducibilidad.** Dos ejecuciones con la misma configuración producen JSON idéntico.
   Las semillas de entrenamiento, validación y prueba son disjuntas (aserción en el código).
8. **Modelos.** El cargador rechaza un modelo cuyo `entorno` no coincida con el solicitado y
   acepta el formato legado como `5x5-3 / zone / center`; el resultado guarda el hash del
   código y de la tabla.
9. **Sin promesas.** `evaluate-agent` incluye todas las métricas de D5, y el README no afirma
   ningún porcentaje para 6×6 ni 8×8 antes de medirlo.
10. **Identificación del entorno (regla R-ENT, solo artefactos nuevos).**
    - `check_environment_metadata(raíz)` recorre `artifacts/boards/**` y falla si algún JSON
      carece de `entorno` con `board_id`, `start`, `first_click` y `schema_version`, si algún
      CSV carece de `.meta.json`, si alguna PNG carece de su entrada en `charts_manifest.json`,
      o si el `entorno` no coincide con la ruta de la carpeta.
    - Un comando de cada tipo (`evaluate-agent`, `bench-engine`, `verify-engine`,
      `train-agent` y `report-charts` con otro entorno) se ejecuta en un directorio temporal y
      se comprueba que todo lo escrito está bajo `artifacts/boards/**` y pasa esa comprobación.
    - `compare-policies`, `probe-early` y `verify-optimal` con otro entorno devuelven el error
      esperado y no escriben nada.
    - `evaluate-agent` con el entorno legado escribe en `artifacts/boards/5x5-3/zone_center/`
      del directorio temporal y no toca rutas legadas.

## 6. Resultados medidos y no medidos

### 6.1 Medido

- 512/560 (91,43 %) es el óptimo exacto con regla B y primer clic central en el 5×5 con 3
  minas; el agente Q entrenado y la política de probabilidad mínima lo alcanzan en las 10
  corridas (`artifacts/`, `tests/`).
- Tamaños de los espacios de distribuciones de la tabla de la sección 2.2 y el coste de
  `Belief` en 6×6.
- Tasa de la política de probabilidad mínima, exhaustiva, en las reglas A y B para seis
primeros clics distintos por simetría (tabla de la sección 1.2). Con regla B y clic central
coincide con el óptimo exacto de 512/560.
- Una búsqueda exacta bajo la regla A con clic central no terminó tras varios minutos
  (**no medido** el óptimo exacto).
- Etapa 6: cuatro entrenamientos de 5.000 episodios y cinco corridas por entorno, cuatro
  evaluaciones finales de 5.000 semillas de prueba y seis benchmarks del motor. Los
  comandos, tiempos, intervalos y datos completos constan en `docs/RESULTADOS_MULTITABLERO.md`.
  En 6x6-6 `zone/center`, Q entrenada obtuvo 94,66 % y probabilidad mínima 95,02 %;
  en `cell/random`, 76,50 % y 75,68 %. En 8x8-10 `zone/center`, 89,44 % y
  89,56 %; en `cell/random`, 70,46 % y 72,98 %. Tres IC pareados incluyen cero;
  en `8x8-10/cell_random` el IC excluye cero en sentido negativo para Q.
  Son realizaciones con desempate de semilla 0; tres
  entornos registraron decisiones no exactas y dependen del tiempo de esta máquina.

### 6.2 No medido (no afirmar nada sobre esto)

- Tasas de victoria en tableros rectangulares personalizados y otros entornos distintos
  de los cuatro medidos en la etapa 6.
- Superioridad de Q-learning sobre probabilidad mínima: ninguna comparación medida
  la demuestra; tres IC pareados incluyen cero y uno favorece a probabilidad mínima.
- Si una tabla Q entrenada con regla B funciona bajo la regla A.
- Si un solo modelo compartido es aceptable entre niveles.
- Tiempos y memoria del motor en otros equipos o entornos; los seis benchmarks de esta
  máquina están en `docs/RESULTADOS_MULTITABLERO.md`.
- Que el 8×8 en consola sea manejable para niños de primaria.
- Que los umbrales de nivel y las pistas actuales mejoren el aprendizaje de los estudiantes.
- El rendimiento en Python 3.12 (las mediciones se hicieron con otra versión).

## 7. Riesgos técnicos

- **Corrección del motor de probabilidad.** Es el mayor riesgo; lo cubren las pruebas de
  equivalencia exacta del apartado 5.
- **Explosión de la búsqueda** en fronteras grandes. El respaldo local la acota, pero degrada
  la calidad de las decisiones.
- **Velocidad de entrenamiento** en Python puro.
- **Rasgos del estado insuficientes** en tableros grandes (posible `feature_version v2`).
- **Desempates por igualdad** con probabilidades inexactas: por eso el motor devuelve valores
  exactos.
- **Mezcla de reglas** entre `play` y el agente: mitigada con `entorno` en todos los
  artefactos nuevos y, para los legados, con el manifiesto externo (sección 1.3).
- **Rutas fijas en el código** (`plots.py`, `demo_agent`, tests): cualquier reorganización de
  `artifacts/` debe conservar las rutas y los archivos del conjunto legado.

## 8. Decisiones cerradas y pendientes

Cerradas:

- `play` usa zona segura en niveles y personalizado, sin opción para desactivarla.
- Modo personalizado como práctica, sin efecto en la adaptación.
- Un modelo por tablero y regla por defecto; el modelo compartido es un experimento.
- El motor de probabilidad nuevo se valida contra `Belief` y contra fuerza bruta.
- El 5×5 con regla B conserva rutas, formatos y bytes actuales (conjunto legado, sección 1.3).
- La identificación del entorno es obligatoria solo en artefactos nuevos; los legados se
  identifican con `docs/legacy_5x5_manifest.json`.

Pendientes (necesitan decisión de producto antes de implementarse):

- Tamaño final de la prueba (N = 5.000) y número de corridas por tablero.
- Límite de 12 filas/columnas y el 25 % de densidad en el modo personalizado.
- Si se calcula el óptimo exacto bajo la regla A (coste alto, ver 6.1).
- Cómo versionar `artifacts/boards/**`: `.gitignore` excluye `artifacts/` y los archivos
  legados se añadieron con `git add -f`. Quien implemente no debe editar `.gitignore` sin que
  se le pida; debe proponerlo en su informe.

## 9. Historial de cambios

- **Etapa 6, paso 3:** se aprueba zona segura para todo `play`, con primer clic
  libre, y el Intermedio 6x6-6/8x8-9. Se conservan las reglas adaptativas, el
  agente legado y todos los artefactos anteriores; la evaluación nueva es `zone/random`.

- **2026-11-18 – etapa 6 medida.** Se añadieron las cuatro evaluaciones finales, cinco
  corridas de entrenamiento por entorno y seis benchmarks. La sección 6 distingue
  resultados medidos de preguntas aún abiertas; los valores y fuentes completos están
  en `docs/RESULTADOS_MULTITABLERO.md`. No se cambiaron decisiones de arquitectura.

- **2026-11-17 – contradicción resuelta.** La regla de identificación del entorno
  (`board_id`, `start`, `first_click`) se aplica solo a artefactos nuevos. El conjunto legado
  del 5×5 (15 archivos) permanece intacto y se identifica con el manifiesto externo
  `docs/legacy_5x5_manifest.json`. Cambios: sección 1 (decisión), 1.2 (punto 6), nueva 1.3,
  sección 2, D4, D5, D6, etapas 0, 4 y 5, pruebas 1, 8, 9 y 10, riesgos y decisiones. También
  se corrigió la referencia «secciones 3 a 9» de la cabecera a «3 a 8».

## Contrato del asesor

`advisor.py` es la interfaz prevista para el futuro frontend. Sus funciones
`analizar`, `recomendar` y `pista` reciben solo `Observation`. No reciben la partida
ni las posiciones de minas ocultas; únicamente pueden citar pistas abiertas y
minas deducidas por el motor. El total público `mines` sí forma parte del contrato.

Entrada de `observacion_desde_json`, versión 1 (claves obligatorias y sin extras):

```json
{"schema_version": 1, "rows": 5, "cols": 5, "mines": 3, "start": "cell",
 "first_click": [2, 2], "opened": [[2, 2, 1]]}
```

`first_click` puede ser null; `opened` contiene `[fila, columna, número]` sin
repetidos. Se validan dimensiones y minas con `BoardSpec`, coordenadas, números
enteros de 0 a 8 y compatibilidad con el motor. Datos inválidos generan `ValueError`.
Todas las coordenadas JSON empiezan en 0; el texto para el jugador empieza en 1.

`analizar` devuelve `{"schema_version": 1, "exacto": true, "casillas": [...]}`,
ordenado por fila y columna. Cada casilla contiene `fila`, `columna`, `p_mina`
(fracción exacta como `"1/3"`), `p` (float) y `estado` (`segura`, `mina` o `incierta`).
`exacto=false` identifica el respaldo aproximado del motor.

`recomendar` devuelve `schema_version`, `casilla: [fila, columna]`,
`tipo: "deduccion"|"adivinanza"`, `p_mina`, `exacto` y
`explicacion: {"regla": ..., "pistas": [[fila, columna, número], ...], "texto": ...}`.
Primero busca p=0 con explicación local, luego desempata por fila y columna;
si no hay p=0, recomienda el riesgo mínimo con el mismo desempate. Las reglas son
`zona_inicial`, `pista_cumplida`, `par_de_pistas`, `conteo_global` y `menor_riesgo`.
`pista_llena` justifica las minas deducidas citadas en una pista cumplida, sin
recomendar abrirlas. Sin casillas cerradas, recomendar y pista generan `ValueError`.

`pista` devuelve la misma deducción o, si hay que adivinar:

```json
{"schema_version": 1, "casilla": null,
 "texto": "No hay ninguna casilla segura con lo que se ve; toca arriesgar."}
```

La demostración `demo-advisor` no necesita modelo ni escribe archivos. Este
contrato no implica que las probabilidades aproximadas sean certezas ni prueba
aprendizaje educativo en niños.
