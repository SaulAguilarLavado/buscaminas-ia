# Buscaminas adaptativo

Prototipo de consola para practicar Buscaminas con pistas explicativas y dificultad
adaptativa. Todas las partidas de `play` protegen el primer clic y sus vecinas
(sin minas), con apertura inicial de número 0 en cualquier casilla. Incluye preparación del dataset público y un clasificador exploratorio
de casillas. El clasificador todavía no se usa para recomendar jugadas al estudiante:
en prueba, su precisión de minas fue 69,47 % y su recall de minas 16,50 %;
la meta de precisión ≥ 90 % no se alcanzó.

## Instalación y prueba

El repositorio es privado: cada integrante necesita acceso en GitHub antes de clonarlo.
Se requiere Python 3.12 o posterior. En macOS o Linux:

```bash
git clone https://github.com/SaulAguilarLavado/buscaminas-ia.git
cd buscaminas-ia
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -q
.venv/bin/python main.py demo-agent --seed 42
```

En Windows, crea el entorno con `py -m venv .venv` y usa
`.venv\Scripts\python.exe` en lugar de `.venv/bin/python`. Puedes abrir la carpeta
clonada en PyCharm y configurar `.venv` como intérprete del proyecto.
El modelo y las métricas finales ya están en el repositorio: `demo-agent` no requiere
reentrenar ni descargar el dataset. Para jugar manualmente, ejecuta
`.venv/bin/python main.py play` (o el equivalente de Windows); ese modo está separado
del agente entrenado.

### Ejecutar el juego y el agente

Para ver al asesor sin modelo con la nueva regla:
`.venv/bin/python main.py demo-advisor --board 6x6-6 --start zone --first-click random --seed 42`.
Explica cada deducción o adivinanza desde el tablero visible. Esta demostración usa
`zone/random`; no modifica la partida interactiva ni guarda archivos.

Desde la raíz del proyecto, después de instalar las dependencias:

```bash
.venv/bin/python main.py play --seed 42             # juego con dificultad adaptativa
.venv/bin/python main.py play --level 2 --seed 42   # Intermedio: 6×6-6 u 8×8-9 sorteado por semilla
.venv/bin/python main.py play --level 3 --seed 42   # Difícil: 10×10, 15 minas
.venv/bin/python main.py play --board 4x7-5 --seed 42  # práctica personalizada: filas×columnas×minas
.venv/bin/python main.py demo-agent --seed 42       # agente 5×5 incluido en el repositorio
```

`--board` activa una partida de práctica y no cambia el nivel adaptativo. No combines
`--board` con `--level`. En Windows sustituye `.venv/bin/python` por
`.venv\Scripts\python.exe`. Para demostrar un agente multitablero ya entrenado
en esta máquina:

```bash
.venv/bin/python main.py demo-agent --board 6x6-6 --start zone --first-click center --seed 42
```

Esta demostración necesita el modelo local en
`artifacts/boards/6x6-6/zone_center/`; un clon nuevo no lo incluye.

La carga sigue la opción **Code → kagglehub - pandas DataFrame** de Kaggle. Se usa
`minesweeper_dataset.csv` como `file_path`; KaggleHub gestiona su caché. No necesitas
copiar el CSV al proyecto. También puedes pasar un CSV existente con `--dataset`.

## Comandos

```bash
python main.py prepare
python main.py train
python main.py verify-optimal
python main.py train-agent --episodes 10000 --runs 10 --checkpoint-every 500 --early-every 25
python main.py probe-early --probe-episodes 25
python main.py compare-policies --tie-seeds 30
python main.py demo-agent --seed 42
python main.py report-charts
python main.py play
```

`prepare` valida las 26 columnas, cuenta filas nulas y duplicadas, y guarda solo un
resumen en `artifacts/data_summary.json`. La vista previa del portal Kaggle muestra
10 de 26 columnas; esa limitación visual no reduce el dataset que lee el programa.
`train` usa 24 variables visibles, divide 70/15/15 y guarda un modelo exploratorio
y sus métricas en `artifacts/`. `play` inicia el juego de consola; después de cada
cinco partidas ajusta como máximo un nivel según victorias y pistas solicitadas.
Las pistas señalan números del tablero para razonar y no consultan las minas ocultas.

## Experimento del agente (5x5, 3 minas, inicio seguro)

Reglas de referencia: la casilla central se abre primero y ella y sus ocho vecinas
nunca tienen mina, así que existen exactamente C(16, 3) = 560 distribuciones de minas.
`play` también protege la zona inicial, pero el jugador elige el primer clic; no
fuerza el centro ni usa el agente Q. Fácil es 5x5-3, Intermedio sortea 6x6-6/8x8-9
y Difícil es 10x10-15. Personalizado usa la misma protección, como práctica sin adaptación.

- `verify-optimal` calcula con una búsqueda exacta (expectimax en `optimal_solver.py`)
  el máximo de distribuciones que cualquier jugador que solo ve el tablero puede ganar,
  y lo valida contra la clase `Minesweeper` real. Resultado en
  `artifacts/optimal_solution.json`. Pruebas: `python -m unittest discover -s tests -t .`.
- `train-agent` entrena `--runs` corridas independientes de Q-Learning tabular con
  448 distribuciones de entrenamiento y deja 112 retenidas que nunca se usan para
  entrenar. Cada `--early-every` episodios hasta el 500 y luego cada `--checkpoint-every` evalúa la política voraz (sin
  exploración) en las 112 retenidas y, por separado, en las 560, y lo guarda en
  `artifacts/learning_curve.csv`. Guarda `artifacts/rl_metrics.json` (ajustes y
  resultados por corrida) y `artifacts/rl_q_values.json` (modelo de la primera corrida).
- `probe-early` repite solo los primeros `--probe-episodes` episodios de cada corrida,
  evaluando tras cada episodio, con el mismo entrenamiento y semillas pero con epsilon
  calculado sobre el calendario completo de `train-agent`. Antes de guardar
  `artifacts/learning_curve_early.csv` y `.json`, exige que los episodios 0 y 25 coincidan
  exactamente con `learning_curve.csv`; la gráfica de la curva usa ambos archivos.
- `compare-policies` evalúa con las mismas reglas la política aleatoria, la de
  probabilidad mínima (sin aprendizaje; con desempate aleatorio y con desempate fijo), la
  Q sin entrenar y la Q entrenada, en las 560 y en las 112 retenidas, con `--tie-seeds`
  semillas de desempate. Resultado en `artifacts/policy_comparison.json`.
- El estado del agente incluye la probabilidad de mina calculada con las pistas visibles
  (`Belief` en `rl_agent.py`). Qué aporta el aprendizaje respecto a ese cálculo es lo que
  mide la comparación; no se asume.
- Solo los 15 artefactos legados del 5×5 y los resultados finales de `artifacts/`
  de nivel superior están versionados. `artifacts/boards/**` es local e ignorado;
  `artifacts/history/` y la caché `artifacts/.matplotlib/` tampoco se versionan.
- `demo-agent` reproduce una partida automática con el modelo guardado.
- `report-charts` genera con Matplotlib, en `artifacts/figures/`, las gráficas de
  políticas, curva de aprendizaje, clasificador y matriz de confusión, y un
  `charts_manifest.json` con los valores exactos graficados. Ejecuta antes
  `verify-optimal`, `train-agent`, `compare-policies` y `train` si faltan sus archivos.
- El agente no controla la partida interactiva; es un experimento separado.

`prepare`, `train` y `play`: ver arriba. `train-agent` ya no admite `--evaluation`.

## Datos y alcance

- Fuente: [Dataset minesweeper game de Michele Chierchia](https://www.kaggle.com/datasets/michelechierchia/dataset-minesweeper-game).
- No se recogen nombres, correos ni datos de menores.
- Las métricas del modelo miden clasificación de casillas, no aprendizaje escolar.
- La adaptación educativa con estudiantes aún requiere una prueba supervisada.
# Evaluación multitablero (etapa 5)

Los experimentos nuevos guardan cada entorno por separado en
`artifacts/boards/<board_id>/<start>_<first_click>/`. Ejemplo:

```bash
.venv/bin/python main.py train-agent --board 6x6-6 --start zone --first-click center --episodes 10000 --runs 5 --checkpoint-every 500 --validation-boards 500
.venv/bin/python main.py evaluate-agent --board 6x6-6 --start zone --first-click center --boards 5000 --tie-seed 0
.venv/bin/python main.py report-charts --board 6x6-6 --start zone --first-click center
# Segundo entorno, con primera casilla aleatoria derivada de cada semilla:
.venv/bin/python main.py train-agent --board 6x6-6 --start cell --first-click random --episodes 10000 --runs 5
.venv/bin/python main.py evaluate-agent --board 6x6-6 --start cell --first-click random --boards 5000
```

El entrenamiento usa semillas de `[0, 1000000)` y la curva utiliza solo
`[1000000, 1002000)`. La evaluación final usa `[2000000, 2005000)`.
Los resultados de `zone/center` y `cell/random` se publican en carpetas distintas.

## Resultados multitablero medidos

Con 5.000 tableros de prueba por entorno, Q entrenada obtuvo 94,66 % en
`6x6-6/zone_center`, 76,50 % en `6x6-6/cell_random`, 89,44 % en
`8x8-10/zone_center` y 70,46 % en `8x8-10/cell_random`. Tres intervalos pareados
frente a probabilidad mínima incluyen cero. En `8x8-10/cell_random`, la diferencia
fue −2,52 puntos porcentuales [IC 95 %: −4,04, −0,92], a favor de probabilidad
mínima. `6x6-6/cell_random`, `8x8-10/zone_center` y `8x8-10/cell_random`
registraron decisiones no exactas del motor: esas realizaciones dependen de la
máquina. Los resultados de `artifacts/boards/**` son locales y no están
versionados. Configuración, límites y fuentes: [resultados multitablero](docs/RESULTADOS_MULTITABLERO.md).

La meta de ≥ 90 % de victorias de Q se alcanzó en solo uno de cuatro entornos:
`6x6-6/zone_center`. La precisión de minas del clasificador fue 69,47 % y su
recall 16,50 % en prueba; la meta independiente de precisión ≥ 90 % no se alcanzó.
Definiciones y evidencia: [metas del 90 %](docs/RESULTADOS_MULTITABLERO.md#metas-del-90--y-su-estado).

El motor obtuvo 100 % de precisión con abstención en ambos tipos de casilla,
con cobertura de 37,73–43,73 % en los cuatro tableros `cell/center`; la clasificación
forzada no llegó al 90 % en ambas clases: [meta 2 por nivel](docs/RESULTADOS_MULTITABLERO.md#meta-2-por-nivel).

Antecedente con la regla anterior: victorias del asesor (`cell/center`): Fácil 5×5 81.38 %;
Intermedio: 6×6 75.34 % y 8×8 72.84 %; Difícil 10×10 74.22 %.
Metas ≥90 % y ≥95 %: [estado y evaluación final por nivel](docs/RESULTADOS_MULTITABLERO.md#meta-1-por-nivel).

## Resultado final con zona segura

En `zone/random`, sobre 5.000 tableros de prueba por configuración, el asesor obtuvo 5x5-3: 91.08 %, 6x6-6: 91.98 %, 8x8-9: 93.20 %, 10x10-15: 92.54 %.
Los estados frente a ≥90 % y ≥95 %, la meta 2 con cobertura y los límites de alcance están en el [resultado final con zona](docs/RESULTADOS_MULTITABLERO.md#resultado-final-con-inicio-seguro-de-zona). Los resultados `cell/center` anteriores son antecedentes, no tasas de la regla vigente.
