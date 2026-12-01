# Resultados multitablero

**Regla vigente:** zona segura en todo `play`; ver «Resultado final con inicio seguro de zona».
Las secciones `cell/center` previas quedan como antecedentes de la regla anterior.

## Entorno y protocolo

- Fecha de inicio: 2026-11-18, zona America/Lima.
- Sistema: macOS Darwin 27.2.0, arm64 (kernel `RELEASE_ARM64_T8103`).
- CPU: Apple Silicon, identificador T8103; el nombre comercial no estuvo disponible mediante `sysctl` en este entorno.
- Python del `.venv`: 3.14.6. El README pide Python 3.12 o posterior; estas mediciones usan 3.14.6 y no verifican 3.12.
- Hash de código calculado por `model_io.source_hash`, el mismo campo `codigo_sha256` de las tarjetas nuevas: `b5f59a672e952940368be513f9399bf442522cef5d7b6a1b224e255d0a62e787`.
- Semillas: entrenamiento `[0, 1000000)`, validación `[1000000, 1002000)`, prueba `[2000000, 2005000)`; semilla de entrenamiento 42 y desempate de evaluación 0.
- Registros de ejecución y respaldos: directorio temporal del sistema, fuera del repositorio.

`artifacts/boards/**` es local, está ignorado por Git y no forma parte del repositorio.
Las cifras solo pueden contrastarse en la copia local donde se midieron o regenerando
los resultados con los comandos documentados. Las evaluaciones con decisiones no
exactas dependen de la máquina y pueden no reproducirse. Solo los 15 artefactos
legados del 5×5 están rastreados por Git.

Las tasas de victoria de esta etapa se incorporan aquí únicamente después de cada medición completa.

## Control del arnés y pilotos

En `artifacts/boards/5x5-3/zone_center/policy_comparison.json`, la política de probabilidad mínima ganó 4570/5000; su IC de Wilson [0,9059, 0,9215] contiene el óptimo publicado 512/560. Comando: `.venv/bin/python main.py evaluate-agent --board 5x5-3 --start zone --first-click center --boards 5000`.

Los seis `bench-engine` (40 muestras por entorno) están en `artifacts/boards/<board_id>/<start>_<first_click>/bench_engine.json`. Todos registraron `fraccion_exacta=1,0` y p95 < 100 ms. Los tiempos piloto de entrenamiento (100 episodios, 5 corridas, 20 tableros de validación) fueron 17,01 s y 37,16 s en 6×6 primario/secundario, y 118,43 s y 118,39 s en 8×8. Las evaluaciones piloto de 50 tableros duraron 3,33 s, 6,63 s, 10,57 s y 12,52 s respectivamente. Pilotos y registros: `/tmp/buscaminas-medicion.tilkt6/`; no son resultados finales.

Proyección previa a las ejecuciones completas: aproximadamente 4–5 horas para cuatro entrenamientos (5000 episodios, 5 corridas, 500 tableros de validación) y cuatro evaluaciones de 5000 tableros. Es una estimación a partir de pilotos pequeños, especialmente incierta para el coste de validación. Los pilotos secundarios y el primario 8×8 registraron decisiones no exactas, por lo que esas realizaciones dependen de la máquina.

### Motor de probabilidad: seis benchmarks

Estas latencias se midieron con `tracemalloc` activo y están infladas por su
instrumentación. El motor actual es determinista, sin límite por tiempo; las
evaluaciones publicadas en este informe corresponden al código anterior.

Comando por fila: `.venv/bin/python main.py bench-engine --board BOARD --start START --first-click CLICK`. Cada cifra procede del `bench_engine.json` de la carpeta indicada; latencias en ms y memoria pico en bytes. Son 40 tableros de muestra por entorno.

| Entorno (`artifacts/boards/...`) | p50 | p95 | p99 | Máximo | Pico B | Fracción exacta |
|---|---:|---:|---:|---:|---:|---:|
| `5x5-3/zone_center` | 0,787 | 1,521 | 3,095 | 3,632 | 274102 | 1,000 |
| `5x5-3/cell_random` | 0,953 | 2,470 | 5,664 | 6,140 | 413640 | 1,000 |
| `6x6-6/zone_center` | 1,747 | 8,481 | 35,375 | 47,808 | 506840 | 1,000 |
| `6x6-6/cell_random` | 1,835 | 11,562 | 49,280 | 93,971 | 554058 | 1,000 |
| `8x8-10/zone_center` | 3,670 | 18,878 | 35,119 | 70,826 | 572974 | 1,000 |
| `8x8-10/cell_random` | 3,381 | 12,750 | 23,141 | 43,990 | 599538 | 1,000 |

### Entrenamiento 6×6

Comandos: `.venv/bin/python main.py train-agent --board 6x6-6 --start START --first-click CLICK --episodes 5000 --runs 5 --seed 42 --checkpoint-every 500 --validation-boards 500`, con `START/CLICK` como en cada fila. El modelo es el de la primera corrida. Las tasas proceden de `training_summary.json` y la curva de `learning_curve.csv` en cada carpeta.

| Entorno | Tiempo real | Tasas finales de validación por corrida |
|---|---:|---|
| `6x6-6/zone_center` | 643,93 s | 0,952; 0,958; 0,968; 0,952; 0,950 |
| `6x6-6/cell_random` | 1671,64 s | 0,760; 0,748; 0,760; 0,766; 0,736 |

Los tiempos proceden de `/tmp/buscaminas-medicion.tilkt6/train_6x6_*.log`. Las dos tarjetas `model_card.json` registran `codigo_sha256=b5f59a672e952940368be513f9399bf442522cef5d7b6a1b224e255d0a62e787`.

### Entrenamiento 8×8

Se usó el mismo comando de entrenamiento de la sección 6×6, cambiando `--board 8x8-10`. Las tasas proceden de `training_summary.json` y la curva de `learning_curve.csv` en cada carpeta. El modelo guardado es el de la primera corrida.

| Entorno | Tiempo real | Tasas finales de validación por corrida |
|---|---:|---|
| `8x8-10/zone_center` | 7677,66 s | 0,912; 0,892; 0,902; 0,918; 0,888 |
| `8x8-10/cell_random` | 12411,38 s | 0,702; 0,722; 0,718; 0,686; 0,710 |

Los tiempos proceden de `/tmp/buscaminas-medicion.tilkt6/train_8x8_*.log`. Ambas tarjetas `model_card.json` registran el mismo `codigo_sha256` indicado al inicio. La proyección piloto de 4–5 horas para todo el plan fue demasiado baja: solo el entrenamiento de `8x8-10/cell_random` duró unas 3,45 horas. La medición completa de los cuatro entrenamientos tardó 22.404,61 s (unas 6,22 horas), sin incluir las evaluaciones finales.

## Evaluaciones finales y curvas

Cada evaluación final usó `.venv/bin/python main.py evaluate-agent --board BOARD --start START --first-click CLICK --boards 5000 --tie-seed 0`, una sola vez por entorno y tablero. Las semillas de prueba fueron `[2000000, 2005000)`. Cada fila de políticas cita `policy_comparison.json` y `evaluation_games.csv` de su carpeta; los tiempos por decisión proceden de `evaluation_timing.json`. Los porcentajes entre corchetes son IC de Wilson del 95 %.

### 6x6-6 / zone / center
Fuentes: `artifacts/boards/6x6-6/zone_center/policy_comparison.json`, `artifacts/boards/6x6-6/zone_center/evaluation_games.csv`, `artifacts/boards/6x6-6/zone_center/evaluation_timing.json`, `artifacts/boards/6x6-6/zone_center/learning_curve.csv`, `artifacts/boards/6x6-6/zone_center/training_summary.json` y `artifacts/boards/6x6-6/zone_center/model_card.json`. Las figuras están en `artifacts/boards/6x6-6/zone_center/figures/`.

| Política | Victorias/5000 | Tasa % [IC 95 %] | Jugadas/partida | Adivinanzas/partida | Partidas con adivinanza % | Decisiones no exactas |
|---|---:|---:|---:|---:|---:|---:|
| `aleatoria` | 17/5000 | 0.34 [0.21, 0.54] | 2.409 | 0.041 | 4.08 | 0 |
| `solo_logica` | 4532/5000 | 90.64 [89.80, 91.42] | 7.953 | 0.169 | 15.08 | 0 |
| `probabilidad_minima` | 4751/5000 | 95.02 [94.38, 95.59] | 8.127 | 0.189 | 15.08 | 0 |
| `q_sin_entrenar` | 18/5000 | 0.36 [0.23, 0.57] | 2.493 | 0.053 | 4.04 | 0 |
| `q_entrenada` | 4733/5000 | 94.66 [94.00, 95.25] | 7.945 | 0.177 | 15.08 | 0 |

Diferencia pareada Q entrenada menos probabilidad mínima: -0.36 puntos porcentuales [IC 95 %: -1.02, +0.26]; discordancias: gana solo Q = 119, gana solo probabilidad mínima = 137 (`policy_comparison.json`).
Tiempo por decisión en evaluación: p50 0.526 ms, p95 2.261 ms, p99 4.198 ms, máximo 114.788 ms; fracción exacta 1.000000 sobre 144637 decisiones (`evaluation_timing.json`).
Curva de validación, media de cinco corridas por episodio (episodio: tasa): 0: 1.00 %, 25: 93.40 %, 500: 95.52 %, 5000: 95.60 %; tasas finales por corrida: 95.20 %, 95.80 %, 96.80 %, 95.20 %, 95.00 % (`learning_curve.csv`, `training_summary.json`).

### 6x6-6 / cell / random
Fuentes: `artifacts/boards/6x6-6/cell_random/policy_comparison.json`, `artifacts/boards/6x6-6/cell_random/evaluation_games.csv`, `artifacts/boards/6x6-6/cell_random/evaluation_timing.json`, `artifacts/boards/6x6-6/cell_random/learning_curve.csv`, `artifacts/boards/6x6-6/cell_random/training_summary.json` y `artifacts/boards/6x6-6/cell_random/model_card.json`. Las figuras están en `artifacts/boards/6x6-6/cell_random/figures/`.

| Política | Victorias/5000 | Tasa % [IC 95 %] | Jugadas/partida | Adivinanzas/partida | Partidas con adivinanza % | Decisiones no exactas |
|---|---:|---:|---:|---:|---:|---:|
| `aleatoria` | 24/5000 | 0.48 [0.32, 0.71] | 3.811 | 1.680 | 74.24 | 53 |
| `solo_logica` | 3205/5000 | 64.10 [62.76, 65.42] | 8.833 | 1.861 | 80.56 | 48 |
| `probabilidad_minima` | 3784/5000 | 75.68 [74.47, 76.85] | 9.965 | 1.862 | 80.56 | 109 |
| `q_sin_entrenar` | 11/5000 | 0.22 [0.12, 0.39] | 3.918 | 1.789 | 74.20 | 225 |
| `q_entrenada` | 3825/5000 | 76.50 [75.30, 77.65] | 9.907 | 1.646 | 80.56 | 13 |

Diferencia pareada Q entrenada menos probabilidad mínima: +0.82 puntos porcentuales [IC 95 %: -0.56, +2.22]; discordancias: gana solo Q = 738, gana solo probabilidad mínima = 697 (`policy_comparison.json`).
Tiempo por decisión en evaluación: p50 0.590 ms, p95 5.978 ms, p99 32.632 ms, máximo 176.263 ms; fracción exacta 0.997541 sobre 182171 decisiones (`evaluation_timing.json`).
Curva de validación, media de cinco corridas por episodio (episodio: tasa): 0: 0.00 %, 25: 53.96 %, 500: 70.16 %, 5000: 75.40 %; tasas finales por corrida: 76.00 %, 74.80 %, 76.00 %, 76.60 %, 73.60 % (`learning_curve.csv`, `training_summary.json`).

### 8x8-10 / zone / center
Fuentes: `artifacts/boards/8x8-10/zone_center/policy_comparison.json`, `artifacts/boards/8x8-10/zone_center/evaluation_games.csv`, `artifacts/boards/8x8-10/zone_center/evaluation_timing.json`, `artifacts/boards/8x8-10/zone_center/learning_curve.csv`, `artifacts/boards/8x8-10/zone_center/training_summary.json` y `artifacts/boards/8x8-10/zone_center/model_card.json`. Las figuras están en `artifacts/boards/8x8-10/zone_center/figures/`.

| Política | Victorias/5000 | Tasa % [IC 95 %] | Jugadas/partida | Adivinanzas/partida | Partidas con adivinanza % | Decisiones no exactas |
|---|---:|---:|---:|---:|---:|---:|
| `aleatoria` | 0/5000 | 0.00 [0.00, 0.08] | 3.145 | 0.062 | 3.42 | 40 |
| `solo_logica` | 4133/5000 | 82.66 [81.59, 83.68] | 15.872 | 0.302 | 23.36 | 35 |
| `probabilidad_minima` | 4478/5000 | 89.56 [88.68, 90.38] | 16.243 | 0.354 | 23.42 | 60 |
| `q_sin_entrenar` | 1/5000 | 0.02 [0.00, 0.11] | 3.203 | 0.052 | 3.12 | 26 |
| `q_entrenada` | 4472/5000 | 89.44 [88.56, 90.26] | 16.522 | 0.334 | 23.38 | 49 |

Diferencia pareada Q entrenada menos probabilidad mínima: -0.12 puntos porcentuales [IC 95 %: -0.92, +0.74]; discordancias: gana solo Q = 232, gana solo probabilidad mínima = 238 (`policy_comparison.json`).
Tiempo por decisión en evaluación: p50 1.386 ms, p95 11.185 ms, p99 30.975 ms, máximo 190.478 ms; fracción exacta 0.999236 sobre 274923 decisiones (`evaluation_timing.json`).
Curva de validación, media de cinco corridas por episodio (episodio: tasa): 0: 0.00 %, 25: 58.60 %, 500: 83.88 %, 5000: 90.24 %; tasas finales por corrida: 91.20 %, 89.20 %, 90.20 %, 91.80 %, 88.80 % (`learning_curve.csv`, `training_summary.json`).

### 8x8-10 / cell / random
Fuentes: `artifacts/boards/8x8-10/cell_random/policy_comparison.json`, `artifacts/boards/8x8-10/cell_random/evaluation_games.csv`, `artifacts/boards/8x8-10/cell_random/evaluation_timing.json`, `artifacts/boards/8x8-10/cell_random/learning_curve.csv`, `artifacts/boards/8x8-10/cell_random/training_summary.json` y `artifacts/boards/8x8-10/cell_random/model_card.json`. Las figuras están en `artifacts/boards/8x8-10/cell_random/figures/`.

| Política | Victorias/5000 | Tasa % [IC 95 %] | Jugadas/partida | Adivinanzas/partida | Partidas con adivinanza % | Decisiones no exactas |
|---|---:|---:|---:|---:|---:|---:|
| `aleatoria` | 0/5000 | 0.00 [0.00, 0.08] | 4.295 | 1.656 | 71.14 | 682 |
| `solo_logica` | 3052/5000 | 61.04 [59.68, 62.38] | 14.423 | 1.901 | 79.12 | 622 |
| `probabilidad_minima` | 3649/5000 | 72.98 [71.73, 74.19] | 16.422 | 1.992 | 79.10 | 322 |
| `q_sin_entrenar` | 0/5000 | 0.00 [0.00, 0.08] | 4.127 | 1.831 | 70.70 | 598 |
| `q_entrenada` | 3523/5000 | 70.46 [69.18, 71.71] | 15.560 | 2.020 | 79.04 | 415 |

Diferencia pareada Q entrenada menos probabilidad mínima: -2.52 puntos porcentuales [IC 95 %: -4.04, -0.92]; discordancias: gana solo Q = 691, gana solo probabilidad mínima = 817 (`policy_comparison.json`).
Tiempo por decisión en evaluación: p50 1.382 ms, p95 17.032 ms, p99 95.797 ms, máximo 176.040 ms; fracción exacta 0.990373 sobre 274137 decisiones (`evaluation_timing.json`).
Curva de validación, media de cinco corridas por episodio (episodio: tasa): 0: 0.00 %, 25: 22.36 %, 500: 60.16 %, 5000: 70.76 %; tasas finales por corrida: 70.20 %, 72.20 %, 71.80 %, 68.60 %, 71.00 % (`learning_curve.csv`, `training_summary.json`).

## Qué muestra / qué no muestra

Las tasas describen únicamente el tablero, la regla de inicio y el primer clic indicados. No se calculó un techo teórico para 6×6 u 8×8: la referencia es probabilidad mínima, no un óptimo. Los intervalos pareados incluyen cero en tres entornos. En `8x8-10/cell_random`, el intervalo excluye cero en sentido negativo: Q entrenada obtuvo menos victorias que probabilidad mínima en esta realización. No hay evidencia de superioridad de Q.

Los IC de Wilson no capturan la variación del desempate cuando se usa una sola semilla. En una comprobación independiente del 5×5, la política aleatoria osciló entre 12,7 % y 24,4 % según la semilla, pese a un IC aproximado de ±2,2 puntos. Por eso estas tasas son una realización con semilla de desempate 0, no una estimación completa de su esperanza.

En los entornos con decisiones no exactas, el respaldo del motor depende del tiempo disponible en esta máquina: esas realizaciones no son totalmente reproducibles en otro equipo. La curva usa solo validación; la evaluación final usa el modelo guardado de la primera corrida y las semillas de prueba una sola vez. No se entrenó un modelo compartido.

Estas tasas no garantizan el 90 % en otros tableros ni con otra semilla de desempate.
No prueban mejora cognitiva ni aprendizaje educativo en estudiantes. Tampoco se
extrapolan a otros entornos ni al modo `play`, cuya regla de inicio es distinta.

## Metas del 90 % y su estado

**Meta 1 actual: zona segura y evaluación `zone/random`.** `5x5-3`: 91.08 % (Alcanzada frente al 90 %), `6x6-6`: 91.98 % (Alcanzada frente al 90 %), `8x8-9`: 93.20 % (Alcanzada frente al 90 %), `10x10-15`: 92.54 % (Alcanzada frente al 90 %). La aspiración ≥95 % se informa por separado en la sección final.

**Antecedente del asesor con la regla anterior: victorias del asesor ≥ 90 %, con aspiración ≥95 %.** En `cell/center`, las tasas finales del asesor son `5x5-3`: 81.38 %, `6x6-6`: 75.34 %, `8x8-10`: 72.84 %, `10x10-15`: 74.22 %. Véase la sección «Meta 1 por nivel» para los intervalos, referencias y el estado de cada meta.

**Antecedente histórico de Q (motor anterior y otras reglas).** Se mide como partidas completas ganadas
entre 5.000 tableros de prueba, con semilla de desempate 0 y el entorno indicado.
Q entrenada alcanza la meta solo en `6x6-6/zone_center`: 94,66 % (IC de Wilson
95 % [94,00, 95,25]). En `8x8-10/zone_center` obtuvo 89,44 % [88,56, 90,26]:
la estimación puntual no alcanza 90 % y el intervalo lo incluye, por lo que no
se distingue de ese umbral. En `6x6-6/cell_random` obtuvo 76,50 % y en
`8x8-10/cell_random`, 70,46 %; ninguno alcanza la meta. Es una realización con
una semilla de desempate, no una garantía para otros tableros, reglas o semillas.
Fuente: `policy_comparison.json` de cada entorno bajo `artifacts/boards/**`.

**Meta 2: precisión del modelo ≥ 90 %.** La medición previa de precisión de minas
corresponde al clasificador de casillas (`dataset_pipeline.py`, líneas 97–111), evaluado
en 160.489 registros de prueba sin duplicados. Los agentes Q no son
clasificadores: su tasa de victorias no sustituye la precisión. Según
`artifacts/model_metrics.json`, la precisión de minas fue 69,47 % y el recall de
minas 16,50 % (5.368 de 32.540 minas); 27.172 minas se clasificaron como
seguras. La exactitud global fue 81,60 % frente al 79,72 % de la base «siempre
segura», una diferencia pequeña que no demuestra detección fiable de minas.
**La meta de precisión no se alcanzó** (medición: 69,47 %). El artefacto no
incluye un intervalo de precisión ni mediciones del clasificador sobre 6×6 u
8×8. Precisión mide qué proporción de las casillas predichas como minas son
minas; recall, qué proporción de las minas reales se detecta; exactitud, qué
proporción de todas las casillas se clasifica bien. El porcentaje de movimientos
seguros del agente es otra métrica y no reemplaza ninguna de ellas.

Gráficas adicionales con porcentajes visibles: [victorias de Q por entorno](figures/victorias_multitablero_meta90.png)
y [métricas del clasificador](figures/clasificador_meta90.png). Las figuras anteriores
permanecen intactas.

## Meta 2 por nivel

**Antecedente:** esta sección mide la regla anterior `cell/center`; los resultados vigentes de zona se presentan en la sección final.

Esta medición evalúa el **motor de probabilidad**, no el clasificador de Kaggle, que mantiene precisión de minas 69,47 % y recall 16,50 % en prueba. La unidad es **casilla-decisión**: una misma casilla cerrada puede contarse varias veces mientras evoluciona la partida. La clase positiva es mina.

Comando final por tablero: `.venv/bin/python main.py evaluate-cells --board BOARD --start cell --first-click center --boards 5000 --tie-seed 0`. Cada entorno se midió una sola vez, con semillas de prueba `[2000000, 2005000)` y desempate reiniciado por partida. No se entrenó ni se ejecutó `evaluate-agent`. El motor actual no tiene límite por tiempo; el respaldo se activa únicamente por nodos.

Con abstención, solo se identifica mina con p=1 o segura con p=0. Con cálculo exacto, su precisión es 100 % por construcción; por eso la cobertura es obligatoria. Esto no garantiza el comportamiento del respaldo aproximado. En estas mediciones no hubo errores en esas identificaciones, incluidas las decisiones no exactas. La clasificación forzada usa p≥1/2 para mina. El recall incluye todas las minas cerradas, también las abstenciones.

Todos los intervalos de proporciones son Wilson bilateral al 95 %. Son intervalos descriptivos: las casillas-decisión están correlacionadas y no equivalen a muestras independientes ni a intervalos por partida. Un denominador cero se representa como null. Brier y p media son valores continuos y no tienen IC binomial. La cota de error de pistas es el extremo superior del Wilson bilateral, sobre casillas p=0; no es una garantía absoluta.

### 5x5-3 / cell / center
Fuente: `artifacts/boards/5x5-3/cell_center/cell_metrics.json`. Tiempo real: 9.61 s, registrado en `/tmp/buscaminas-cells-final-5x5-3.log`.

| Conteo | Valor |
|---|---:|
| `partidas` | 5000 |
| `decisiones` | 27019 |
| `decisiones_no_exactas` | 0 |
| `casillas_decision` | 308012 |
| `minas_cerradas` | 81057 |
| `con_abstencion.abstencion_mina` | 32528 |
| `con_abstencion.abstencion_segura` | 140779 |
| `con_abstencion.fn` | 0 |
| `con_abstencion.fp` | 0 |
| `con_abstencion.tn` | 86176 |
| `con_abstencion.tp` | 48529 |
| `forzada.fn` | 21343 |
| `forzada.fp` | 9840 |
| `forzada.tn` | 217115 |
| `forzada.tp` | 59714 |
| `pistas.decisiones_con_pista` | 20701 |
| `pistas.casillas_p0` | 86176 |
| `pistas.errores_pista` | 0 |

| Métrica | Valor [IC 95 %] |
|---|---:|
| `con_abstencion.precision_minas` | 100.0000 % [99.9921, 100.0000] |
| `con_abstencion.precision_seguras` | 100.0000 % [99.9955, 100.0000] |
| `con_abstencion.recall_minas` | 59.8702 % [59.5323, 60.2072] |
| `con_abstencion.cobertura` | 43.7337 % [43.5586, 43.9089] |
| `forzada.precision_minas` | 85.8527 % [85.5917, 86.1097] |
| `forzada.precision_seguras` | 91.0496 % [90.9343, 91.1635] |
| `forzada.recall_minas` | 73.6691 % [73.3648, 73.9712] |
| `forzada.cobertura` | 100.0000 % [99.9988, 100.0000] |
| `forzada.exactitud` | 89.8760 % [89.7690, 89.9821] |
| `forzada.exactitud_base_todo_seguro` | 73.6838 % [73.5280, 73.8390] |
| `pistas.cobertura_pista` | 76.6165 % [76.1080, 77.1173] |
| `pistas.tasa_error` | 0.0000 % [0.0000, 0.0045] |
| Cota superior de error de pistas | 0.004457 % |
| Brier (solo 0<p<1; n=173307) | 0.129053 (sin IC binomial) |

| Tramo de p | n | p media | Frecuencia de minas [IC 95 %] |
|---|---:|---:|---:|
| [0.0, 0.1) | 40884 | 0.064001 | 6.4646 % [6.2303, 6.7071] |
| [0.1, 0.2) | 80632 | 0.121958 | 12.1304 % [11.9069, 12.3576] |
| [0.2, 0.3) | 17277 | 0.239835 | 24.0956 % [23.4637, 24.7390] |
| [0.3, 0.4) | 12058 | 0.341157 | 34.3589 % [33.5164, 35.2114] |
| [0.4, 0.5) | 1431 | 0.436105 | 42.8372 % [40.2958, 45.4169] |
| [0.5, 0.6) | 17996 | 0.502730 | 50.2945 % [49.5640, 51.0249] |
| [0.6, 0.7) | 1786 | 0.647280 | 65.0056 % [62.7635, 67.1832] |
| [0.7, 0.8) | 680 | 0.746559 | 73.0882 % [69.6320, 76.2851] |
| [0.8, 0.9) | 414 | 0.844443 | 81.8841 % [77.8864, 85.2955] |
| [0.9, 1.0) | 149 | 0.911680 | 91.9463 % [86.4510, 95.3331] |

### 6x6-6 / cell / center
Fuente: `artifacts/boards/6x6-6/cell_center/cell_metrics.json`. Tiempo real: 25.19 s, registrado en `/tmp/buscaminas-cells-final-6x6-6.log`.

| Conteo | Valor |
|---|---:|
| `partidas` | 5000 |
| `decisiones` | 50034 |
| `decisiones_no_exactas` | 0 |
| `casillas_decision` | 917495 |
| `minas_cerradas` | 300204 |
| `con_abstencion.abstencion_mina` | 125181 |
| `con_abstencion.abstencion_segura` | 446163 |
| `con_abstencion.fn` | 0 |
| `con_abstencion.fp` | 0 |
| `con_abstencion.tn` | 171128 |
| `con_abstencion.tp` | 175023 |
| `forzada.fn` | 91394 |
| `forzada.fp` | 25892 |
| `forzada.tn` | 591399 |
| `forzada.tp` | 208810 |
| `pistas.decisiones_con_pista` | 38473 |
| `pistas.casillas_p0` | 171128 |
| `pistas.errores_pista` | 0 |

| Métrica | Valor [IC 95 %] |
|---|---:|
| `con_abstencion.precision_minas` | 100.0000 % [99.9978, 100.0000] |
| `con_abstencion.precision_seguras` | 100.0000 % [99.9978, 100.0000] |
| `con_abstencion.recall_minas` | 58.3014 % [58.1249, 58.4776] |
| `con_abstencion.cobertura` | 37.7278 % [37.6287, 37.8271] |
| `forzada.precision_minas` | 88.9681 % [88.8408, 89.0942] |
| `forzada.precision_seguras` | 86.6147 % [86.5337, 86.6952] |
| `forzada.recall_minas` | 69.5560 % [69.3912, 69.7204] |
| `forzada.cobertura` | 100.0000 % [99.9996, 100.0000] |
| `forzada.exactitud` | 87.2167 % [87.1482, 87.2849] |
| `forzada.exactitud_base_todo_seguro` | 67.2800 % [67.1840, 67.3760] |
| `pistas.cobertura_pista` | 76.8937 % [76.5223, 77.2610] |
| `pistas.tasa_error` | 0.0000 % [0.0000, 0.0022] |
| Cota superior de error de pistas | 0.002245 % |
| Brier (solo 0<p<1; n=571344) | 0.150043 (sin IC binomial) |

| Tramo de p | n | p media | Frecuencia de minas [IC 95 %] |
|---|---:|---:|---:|
| [0.0, 0.1) | 50239 | 0.071040 | 7.0403 % [6.8199, 7.2674] |
| [0.1, 0.2) | 331898 | 0.153211 | 15.3354 % [15.2132, 15.4584] |
| [0.2, 0.3) | 77685 | 0.233309 | 23.2709 % [22.9751, 23.5694] |
| [0.3, 0.4) | 39040 | 0.343434 | 34.4134 % [33.9437, 34.8862] |
| [0.4, 0.5) | 12803 | 0.425130 | 42.5369 % [41.6829, 43.3954] |
| [0.5, 0.6) | 43931 | 0.505648 | 50.5497 % [50.0822, 51.0172] |
| [0.6, 0.7) | 7711 | 0.651038 | 65.2704 % [64.2004, 66.3252] |
| [0.7, 0.8) | 3177 | 0.743137 | 74.4098 % [72.8636, 75.8971] |
| [0.8, 0.9) | 3670 | 0.841996 | 83.5150 % [82.2796, 84.6803] |
| [0.9, 1.0) | 1190 | 0.925534 | 93.9496 % [92.4484, 95.1680] |

### 8x8-10 / cell / center
Fuente: `artifacts/boards/8x8-10/cell_center/cell_metrics.json`. Tiempo real: 88.34 s, registrado en `/tmp/buscaminas-cells-final-8x8-10.log`.

| Conteo | Valor |
|---|---:|
| `partidas` | 5000 |
| `decisiones` | 80793 |
| `decisiones_no_exactas` | 11 |
| `casillas_decision` | 2406201 |
| `minas_cerradas` | 807930 |
| `con_abstencion.abstencion_mina` | 293079 |
| `con_abstencion.abstencion_segura` | 1164034 |
| `con_abstencion.fn` | 0 |
| `con_abstencion.fp` | 0 |
| `con_abstencion.tn` | 434237 |
| `con_abstencion.tp` | 514851 |
| `forzada.fn` | 218942 |
| `forzada.fp` | 55300 |
| `forzada.tn` | 1542971 |
| `forzada.tp` | 588988 |
| `pistas.decisiones_con_pista` | 68712 |
| `pistas.casillas_p0` | 434237 |
| `pistas.errores_pista` | 0 |

| Métrica | Valor [IC 95 %] |
|---|---:|
| `con_abstencion.precision_minas` | 100.0000 % [99.9993, 100.0000] |
| `con_abstencion.precision_seguras` | 100.0000 % [99.9991, 100.0000] |
| `con_abstencion.recall_minas` | 63.7247 % [63.6198, 63.8295] |
| `con_abstencion.cobertura` | 39.4434 % [39.3817, 39.5052] |
| `forzada.precision_minas` | 91.4169 % [91.3482, 91.4850] |
| `forzada.precision_seguras` | 87.5736 % [87.5248, 87.6222] |
| `forzada.recall_minas` | 72.9009 % [72.8038, 72.9977] |
| `forzada.cobertura` | 100.0000 % [99.9998, 100.0000] |
| `forzada.exactitud` | 88.6027 % [88.5625, 88.6428] |
| `forzada.exactitud_base_todo_seguro` | 66.4230 % [66.3633, 66.4826] |
| `pistas.cobertura_pista` | 85.0470 % [84.7994, 85.2912] |
| `pistas.tasa_error` | 0.0000 % [0.0000, 0.0009] |
| Cota superior de error de pistas | 0.000885 % |
| Brier (solo 0<p<1; n=1457113) | 0.140917 (sin IC binomial) |

| Tramo de p | n | p media | Frecuencia de minas [IC 95 %] |
|---|---:|---:|---:|
| [0.0, 0.1) | 154039 | 0.073304 | 7.2819 % [7.1532, 7.4127] |
| [0.1, 0.2) | 913064 | 0.145891 | 14.5925 % [14.5203, 14.6651] |
| [0.2, 0.3) | 157163 | 0.234667 | 23.5857 % [23.3765, 23.7962] |
| [0.3, 0.4) | 78745 | 0.339740 | 33.9691 % [33.6391, 34.3007] |
| [0.4, 0.5) | 24665 | 0.434149 | 43.2556 % [42.6384, 43.8749] |
| [0.5, 0.6) | 92767 | 0.504711 | 50.4608 % [50.1391, 50.7825] |
| [0.6, 0.7) | 16504 | 0.652801 | 65.2751 % [64.5453, 65.9978] |
| [0.7, 0.8) | 7243 | 0.748331 | 73.3950 % [72.3651, 74.4001] |
| [0.8, 0.9) | 8877 | 0.845728 | 84.3528 % [83.5822, 85.0937] |
| [0.9, 1.0) | 4046 | 0.929109 | 92.6594 % [91.8147, 93.4232] |

### 10x10-15 / cell / center
Fuente: `artifacts/boards/10x10-15/cell_center/cell_metrics.json`. Tiempo real: 175.24 s, registrado en `/tmp/buscaminas-cells-final-10x10-15.log`.

| Conteo | Valor |
|---|---:|
| `partidas` | 5000 |
| `decisiones` | 120583 |
| `decisiones_no_exactas` | 12 |
| `casillas_decision` | 5332748 |
| `minas_cerradas` | 1808745 |
| `con_abstencion.abstencion_mina` | 598625 |
| `con_abstencion.abstencion_segura` | 2599702 |
| `con_abstencion.fn` | 0 |
| `con_abstencion.fp` | 0 |
| `con_abstencion.tn` | 924301 |
| `con_abstencion.tp` | 1210120 |
| `forzada.fn` | 464908 |
| `forzada.fp` | 91807 |
| `forzada.tn` | 3432196 |
| `forzada.tp` | 1343837 |
| `pistas.decisiones_con_pista` | 109264 |
| `pistas.casillas_p0` | 924301 |
| `pistas.errores_pista` | 0 |

| Métrica | Valor [IC 95 %] |
|---|---:|
| `con_abstencion.precision_minas` | 100.0000 % [99.9997, 100.0000] |
| `con_abstencion.precision_seguras` | 100.0000 % [99.9996, 100.0000] |
| `con_abstencion.recall_minas` | 66.9038 % [66.8352, 66.9724] |
| `con_abstencion.cobertura` | 40.0248 % [39.9832, 40.0664] |
| `forzada.precision_minas` | 93.6052 % [93.5650, 93.6451] |
| `forzada.precision_seguras` | 88.0704 % [88.0382, 88.1026] |
| `forzada.recall_minas` | 74.2967 % [74.2329, 74.3603] |
| `forzada.cobertura` | 100.0000 % [99.9999, 100.0000] |
| `forzada.exactitud` | 89.5604 % [89.5345, 89.5864] |
| `forzada.exactitud_base_todo_seguro` | 66.0823 % [66.0421, 66.1225] |
| `pistas.cobertura_pista` | 90.6131 % [90.4472, 90.7764] |
| `pistas.tasa_error` | 0.0000 % [0.0000, 0.0004] |
| Cota superior de error de pistas | 0.000416 % |
| Brier (solo 0<p<1; n=3198327) | 0.133940 (sin IC binomial) |

| Tramo de p | n | p media | Frecuencia de minas [IC 95 %] |
|---|---:|---:|---:|
| [0.0, 0.1) | 364108 | 0.075332 | 7.5535 % [7.4681, 7.6398] |
| [0.1, 0.2) | 2128402 | 0.141620 | 14.1574 % [14.1106, 14.2043] |
| [0.2, 0.3) | 296452 | 0.234813 | 23.5077 % [23.3554, 23.6607] |
| [0.3, 0.4) | 140305 | 0.340635 | 33.9867 % [33.7393, 34.2350] |
| [0.4, 0.5) | 43536 | 0.435093 | 42.9644 % [42.5001, 43.4300] |
| [0.5, 0.6) | 150030 | 0.505140 | 50.5632 % [50.3102, 50.8162] |
| [0.6, 0.7) | 28063 | 0.654092 | 65.6452 % [65.0874, 66.1986] |
| [0.7, 0.8) | 16357 | 0.749887 | 74.6531 % [73.9807, 75.3138] |
| [0.8, 0.9) | 21813 | 0.848321 | 85.1281 % [84.6498, 85.5941] |
| [0.9, 1.0) | 9261 | 0.929643 | 93.4564 % [92.9345, 93.9423] |

La precisión con abstención supera el 95 % observado para ambas clases en los cuatro entornos, pero solo identifica alrededor del 38–44 % de las casillas-decisión. Con clasificación forzada, ninguna configuración llega al 90 % de precisión simultáneamente para minas y seguras. Estas métricas no son tasas de victoria. No se extrapolan a otras reglas de inicio, tableros ni al modo personalizado, y no miden aprendizaje de niños. Los cuatro JSON son locales e ignorados por Git, como los demás resultados de `artifacts/boards/**`.

## Asesor explicable: medición de validación

Medición informativa, **no resultado final**: 200 partidas por entorno `cell/center`, semillas de validación `[1000000, 1000200)`. La trayectoria usa `recomendar` con desempate por fila y columna. No se usaron semillas de prueba. Cada proporción tiene como denominador el número de recomendaciones (decisiones), no el de partidas. No mide aprendizaje de niños ni una tasa de victorias.

`pista_llena` aparece como justificación dentro de `pista_cumplida`, por lo que se cuenta como apoyo aparte y no se suma a las reglas principales. `zona_inicial` tiene proporción cero aquí porque el inicio es `cell`.

| Entorno | Decisiones | Zona inicial | Pista cumplida | Par de pistas | Conteo global | Menor riesgo | Apoyo de pista llena | No exactas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `5x5-3/cell_center` | 1254 | 0.00 % | 59.97 % | 14.75 % | 3.59 % | 21.69 % | 50.72 % | 0 |
| `6x6-6/cell_center` | 2104 | 0.00 % | 68.35 % | 10.46 % | 1.62 % | 19.58 % | 59.79 % | 0 |
| `8x8-10/cell_center` | 3277 | 0.00 % | 77.11 % | 7.93 % | 0.82 % | 14.13 % | 69.73 % | 0 |
| `10x10-15/cell_center` | 4981 | 0.00 % | 84.96 % | 6.32 % | 0.46 % | 8.25 % | 78.74 % | 0 |

Fuentes temporales (fuera del repositorio): `/var/folders/4m/9jp438_d0pqffcz69jkk3dc80000gn/T/buscaminas-advisor-validacion-jho3tuah/<board_id>.json`; registro `/tmp/buscaminas-advisor-validation.log`. Las proporciones redondeadas pueden no sumar exactamente 100 %. Estos resultados corresponden al asesor determinista actual y no sustituyen las evaluaciones anteriores del agente.

## Meta 1 por nivel

**Antecedente:** esta sección corresponde al anterior producto `cell/center`. No se reutilizan estas tasas para la zona segura.

Esta evaluación corresponde al **asesor determinista actual**, con inicio `cell/center`: solo el primer clic central está protegido. No usa modelos Q. Las tasas anteriores de Q usan el motor anterior y otros entornos (`zone/center` o `cell/random`), por lo que no se reutilizan como resultados del producto actual.

### Selección del desempate: solo validación

Comando por tablero: `.venv/bin/python main.py evaluate-levels --board BOARD --start cell --first-click center --split validation --boards 2000 --tie-seed 0`. Se usaron únicamente las semillas `[1000000, 1002000)`. La comparación de adopción es `minimo_mas_vecinas` menos `asesor`; el JSON también conserva las diferencias frente a probabilidad mínima como referencia auxiliar, incluida en el CSV. Esta referencia auxiliar no interviene en la decisión de adopción.

La regla fijada antes de medir exigía una diferencia ≥0 en los cuatro tableros y un IC excluyendo cero a favor de la variante en al menos uno. **No se adopta**: las cuatro diferencias son negativas y sus IC excluyen cero en contra. `advisor.py` conserva el desempate previo por fila y columna en las adivinanzas.

| Tablero / inicio / clic | Asesor | Mínimo + vecinas | Diferencia pareada [IC 95 %] | Solo variante / solo asesor |
|---|---:|---:|---:|---:|
| `5x5-3/cell_center` | 1634/2000 (81.70 %) | 1589/2000 (79.45 %) | -2.25 pp [-4.15, -0.35] | 159 / 204 |
| `6x6-6/cell_center` | 1495/2000 (74.75 %) | 1439/2000 (71.95 %) | -2.80 pp [-4.80, -1.05] | 158 / 214 |
| `8x8-10/cell_center` | 1447/2000 (72.35 %) | 1396/2000 (69.80 %) | -2.55 pp [-4.45, -0.75] | 145 / 196 |
| `10x10-15/cell_center` | 1537/2000 (76.85 %) | 1494/2000 (74.70 %) | -2.15 pp [-4.00, -0.45] | 139 / 182 |

Fuentes por fila: `artifacts/boards/<board_id>/cell_center/level_selection.json` y `level_selection_games.csv` (+ `.meta.json`). Los registros y tiempos están en `/tmp/buscaminas-level-selection-<board_id>.log`.

### Evaluación final: una ejecución por tablero

Comando por tablero: `.venv/bin/python main.py evaluate-levels --board BOARD --start cell --first-click center --split test --boards 5000 --tie-seed 0`. Semillas `[2000000, 2005000)`, con `Random(0)` reiniciado por partida en las políticas aleatorias. El asesor es determinista. No se ajustó ningún parámetro después de ver estas pruebas. Los IC de tasa son Wilson 95 %; los IC de diferencias son el remuestreo pareado por tablero de `paired`, con semilla fija 2024.

| Entorno | Política | Victorias | Tasa [Wilson 95 %] | Diferencia frente a probabilidad mínima [IC 95 %] | Solo política / solo referencia | Jugadas media | Adivinanzas media | Partidas con adivinanza | Decisiones no exactas |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `5x5-3/cell_center` | `aleatoria` | 349/5000 | 6.98 % [6.31, 7.72] | -74.62 pp [-75.84, -73.40] | 13 / 3744 | 3.227 | 1.019 | 70.14 % | 0 |
| `5x5-3/cell_center` | `solo_logica` | 4009/5000 | 80.18 % [79.05, 81.26] | -1.42 pp [-2.44, -0.42] | 304 / 375 | 5.340 | 1.166 | 73.78 % | 0 |
| `5x5-3/cell_center` | `probabilidad_minima` | 4080/5000 | 81.60 % [80.50, 82.65] | +0.00 pp [+0.00, +0.00] | 0 / 0 | 5.404 | 1.264 | 73.78 % | 0 |
| `5x5-3/cell_center` | `asesor` | 4069/5000 | 81.38 % [80.28, 82.43] | -0.22 pp [-1.52, +1.00] | 506 / 517 | 5.966 | 1.248 | 73.78 % | 0 |
| `6x6-6/cell_center` | `aleatoria` | 15/5000 | 0.30 % [0.18, 0.49] | -73.82 pp [-75.06, -72.54] | 4 / 3695 | 3.756 | 1.953 | 81.06 % | 0 |
| `6x6-6/cell_center` | `solo_logica` | 2987/5000 | 59.74 % [58.37, 61.09] | -14.38 pp [-16.04, -12.58] | 680 / 1399 | 8.099 | 2.073 | 83.32 % | 0 |
| `6x6-6/cell_center` | `probabilidad_minima` | 3706/5000 | 74.12 % [72.89, 75.32] | +0.00 pp [+0.00, +0.00] | 0 / 0 | 10.007 | 2.312 | 83.32 % | 0 |
| `6x6-6/cell_center` | `asesor` | 3767/5000 | 75.34 % [74.13, 76.51] | +1.22 pp [-0.42, +2.86] | 854 / 793 | 10.291 | 2.073 | 83.32 % | 0 |
| `8x8-10/cell_center` | `aleatoria` | 0/5000 | 0.00 % [0.00, 0.08] | -71.98 pp [-73.16, -70.72] | 0 / 3599 | 4.270 | 1.609 | 77.62 % | 50 |
| `8x8-10/cell_center` | `solo_logica` | 3144/5000 | 62.88 % [61.53, 64.21] | -9.10 pp [-10.54, -7.52] | 616 / 1071 | 14.701 | 1.854 | 82.36 % | 84 |
| `8x8-10/cell_center` | `probabilidad_minima` | 3599/5000 | 71.98 % [70.72, 73.21] | +0.00 pp [+0.00, +0.00] | 0 / 0 | 16.159 | 2.416 | 82.36 % | 11 |
| `8x8-10/cell_center` | `asesor` | 3642/5000 | 72.84 % [71.59, 74.05] | +0.86 pp [-0.44, +2.30] | 779 / 736 | 16.827 | 2.156 | 82.36 % | 0 |
| `10x10-15/cell_center` | `aleatoria` | 0/5000 | 0.00 % [0.00, 0.08] | -75.06 pp [-76.26, -73.84] | 0 / 3753 | 4.423 | 1.303 | 75.04 % | 136 |
| `10x10-15/cell_center` | `solo_logica` | 3455/5000 | 69.10 % [67.80, 70.37] | -5.96 pp [-7.48, -4.46] | 678 / 976 | 23.093 | 1.596 | 80.20 % | 24 |
| `10x10-15/cell_center` | `probabilidad_minima` | 3753/5000 | 75.06 % [73.84, 76.24] | +0.00 pp [+0.00, +0.00] | 0 / 0 | 24.117 | 2.264 | 80.20 % | 12 |
| `10x10-15/cell_center` | `asesor` | 3711/5000 | 74.22 % [72.99, 75.41] | -0.84 pp [-2.36, +0.82] | 746 / 788 | 25.133 | 2.011 | 80.20 % | 0 |

Fuentes: `artifacts/boards/<board_id>/cell_center/level_comparison.json` y `level_comparison_games.csv` (+ `.meta.json`). Son archivos locales ignorados por Git. Los tiempos se registraron fuera del repositorio:

| Entorno | Tiempo real | Estado de la meta del asesor (estimación puntual) |
|---|---:|---|
| `5x5-3/cell_center` | 35.96 s | Meta ≥90 % y aspiración ≥95 % no alcanzadas |
| `6x6-6/cell_center` | 128.99 s | Meta ≥90 % y aspiración ≥95 % no alcanzadas |
| `8x8-10/cell_center` | 541.11 s | Meta ≥90 % y aspiración ≥95 % no alcanzadas |
| `10x10-15/cell_center` | 3435.51 s | Meta ≥90 % y aspiración ≥95 % no alcanzadas |

Registros de tiempo: `/tmp/buscaminas-level-final-<board_id>.log`. Fácil corresponde a `5x5-3`; Intermedio se informa por separado en `6x6-6` y `8x8-10`; Difícil corresponde a `10x10-15`. No se calcula una tasa mezclada de Intermedio.

El **91,43 % demostrado** corresponde exclusivamente al **5×5 con inicio de zona segura y primer clic central** (`zone/center`). No es el óptimo del Fácil, que usa `cell/center`: ese óptimo no está calculado. Ninguna cifra de esta sección es un techo teórico.

Las adivinanzas forzadas son inevitables en situaciones con información insuficiente: incluso un razonamiento correcto puede perder. El conteo operativo marca una adivinanza cuando todas las cerradas tienen p>0; en decisiones aproximadas no constituye por sí solo una prueba de imposibilidad lógica. Esta es una sola realización con `tie_seed=0`; los IC de las políticas aleatorias no capturan variación entre semillas de desempate. No se extrapola al modo personalizado ni a otras reglas de inicio. No mide aprendizaje de niños ni demuestra que el asesor haya aprendido mediante entrenamiento.

## Resultado final con inicio seguro de zona

**Regla vigente del juego:** zona segura alrededor del primer clic elegido por el jugador, en cualquier casilla. Fácil 5x5-3; Intermedio sorteado entre 6x6-6 y 8x8-9; Difícil 10x10-15; Personalizado con `--board`. No se usa Q ni se entrenó un modelo. Las secciones anteriores `cell/center` son antecedentes de la regla anterior; no se reutilizan sus tasas para esta regla.

La selección de 8x8-9 y de la regla se hizo únicamente con validación `[1000000, 1002000)`. La evaluación final se ejecutó **una sola vez por tablero y comando**, con semillas de prueba `[2000000, 2005000)` (5.000 partidas), `zone/random` y `tie_seed=0`. No se cambiaron decisiones tras ver estos resultados. Las carpetas ya contenían validación; solo se añadieron archivos finales nuevos sin sobrescribirlos.

Comandos por tablero:

```bash
.venv/bin/python main.py evaluate-levels --board BOARD --start zone --first-click random --split test --boards 5000 --tie-seed 0
.venv/bin/python main.py evaluate-cells --board BOARD --start zone --first-click random --boards 5000 --tie-seed 0
```

### Meta 1: victorias

Los IC de tasa son Wilson 95 %; las diferencias son pareadas por tablero frente a probabilidad mínima, con el remuestreo fijo de `paired`. El asesor es determinista. Las otras políticas usan `Random(0)` reiniciado por partida cuando requieren azar.

| Entorno | Política | Victorias/5000 | Tasa [Wilson 95 %] | Diferencia frente a probabilidad mínima [IC 95 %], pp | Decisiones no exactas |
|---|---|---:|---:|---:|---:|
| `5x5-3/zone_random` | `aleatoria` | 445 | 8.9000 % [8.1420, 9.7211] | -83.42 [-84.38, -82.40] | 0 |
| `5x5-3/zone_random` | `solo_logica` | 4525 | 90.5000 % [89.6559, 91.2819] | -1.82 [-2.58, -1.12] | 0 |
| `5x5-3/zone_random` | `probabilidad_minima` | 4616 | 92.3200 % [91.5490, 93.0260] | +0.00 [+0.00, +0.00] | 0 |
| `5x5-3/zone_random` | `asesor` | 4554 | 91.0800 % [90.2581, 91.8388] | -1.24 [-2.08, -0.42] | 0 |
| `6x6-6/zone_random` | `aleatoria` | 19 | 0.3800 % [0.2434, 0.5928] | -91.18 [-91.96, -90.38] | 0 |
| `6x6-6/zone_random` | `solo_logica` | 4222 | 84.4400 % [83.4089, 85.4182] | -7.12 [-8.08, -6.20] | 0 |
| `6x6-6/zone_random` | `probabilidad_minima` | 4578 | 91.5600 % [90.7572, 92.2990] | +0.00 [+0.00, +0.00] | 0 |
| `6x6-6/zone_random` | `asesor` | 4599 | 91.9800 % [91.1945, 92.7010] | +0.42 [-0.44, +1.32] | 0 |
| `8x8-9/zone_random` | `aleatoria` | 2 | 0.0400 % [0.0110, 0.1457] | -93.48 [-94.18, -92.74] | 0 |
| `8x8-9/zone_random` | `solo_logica` | 4380 | 87.6000 % [86.6575, 88.4848] | -5.92 [-6.68, -5.08] | 0 |
| `8x8-9/zone_random` | `probabilidad_minima` | 4676 | 93.5200 % [92.8037, 94.1695] | +0.00 [+0.00, +0.00] | 1 |
| `8x8-9/zone_random` | `asesor` | 4660 | 93.2000 % [92.4685, 93.8651] | -0.32 [-1.02, +0.44] | 0 |
| `10x10-15/zone_random` | `aleatoria` | 0 | 0.0000 % [0.0000, 0.0768] | -91.48 [-92.24, -90.72] | 54 |
| `10x10-15/zone_random` | `solo_logica` | 4224 | 84.4800 % [83.4499, 85.4572] | -7.00 [-7.84, -6.22] | 6 |
| `10x10-15/zone_random` | `probabilidad_minima` | 4574 | 91.4800 % [90.6740, 92.2223] | +0.00 [+0.00, +0.00] | 0 |
| `10x10-15/zone_random` | `asesor` | 4627 | 92.5400 % [91.7786, 93.2361] | +1.06 [+0.24, +1.84] | 0 |

| Tablero / nivel | Meta de victorias ≥90 % del asesor | Aspiración de victorias ≥95 % del asesor |
|---|---|---|
| `5x5-3` | Alcanzada | No alcanzada |
| `6x6-6` | Alcanzada | No alcanzada |
| `8x8-9` | Alcanzada | No alcanzada |
| `10x10-15` | Alcanzada | No alcanzada |

Para cada umbral, «alcanzada» exige el IC completo por encima; «en el límite» significa que el IC incluye el umbral (90 % o 95 %, respectivamente); «no alcanzada» significa que el extremo superior queda por debajo. Una estimación puntual por encima no basta para declarar la meta alcanzada.

Fuentes por tablero: `artifacts/boards/<board_id>/zone_random/level_comparison.json` y `level_comparison_games.csv` (+ `.meta.json`). Los conteos discordantes, movimientos y adivinanzas también se conservan en esos archivos.

### Meta 2: identificación de casillas

La unidad sigue siendo **casilla-decisión**, sobre la trayectoria de probabilidad mínima (no la del asesor). Se mide el motor, no el clasificador de Kaggle, que conserva 69,47 % de precisión de minas y 16,50 % de recall. Una misma casilla puede aparecer en varias decisiones. Los Wilson son descriptivos y marginales: las casillas están correlacionadas y estos IC no equivalen a una garantía independiente por partida.

Con abstención se clasifica solo p=0 o p=1. Con probabilidades exactas, la certeza es por construcción; se exige informar cobertura. El respaldo aproximado no tiene esa garantía. La clasificación forzada usa p≥1/2 para mina.

| Entorno | Precisión minas con abstención [IC 95 %] | Precisión seguras con abstención [IC 95 %] | Recall minas con abstención [IC 95 %] | Cobertura [IC 95 %] | ≥90 % en ambas precisiones | ≥95 % en ambas precisiones |
|---|---:|---:|---:|---:|---|---|
| `5x5-3/zone_random` | 100.0000 % [99.9922, 100.0000] | 100.0000 % [99.9948, 100.0000] | 76.5757 % [76.2466, 76.9015] | 73.3021 % [73.0896, 73.5135] | Alcanzada en ambas | Alcanzada en ambas |
| `6x6-6/zone_random` | 100.0000 % [99.9982, 100.0000] | 100.0000 % [99.9980, 100.0000] | 72.3508 % [72.1888, 72.5123] | 57.8173 % [57.7018, 57.9327] | Alcanzada en ambas | Alcanzada en ambas |
| `8x8-9/zone_random` | 100.0000 % [99.9993, 100.0000] | 100.0000 % [99.9992, 100.0000] | 74.4553 % [74.3534, 74.5569] | 53.0003 % [52.9289, 53.0717] | Alcanzada en ambas | Alcanzada en ambas |
| `10x10-15/zone_random` | 100.0000 % [99.9997, 100.0000] | 100.0000 % [99.9996, 100.0000] | 71.0875 % [71.0255, 71.1495] | 45.0188 % [44.9777, 45.0600] | Alcanzada en ambas | Alcanzada en ambas |

| Entorno | Precisión minas forzada [IC 95 %] | Precisión seguras forzada [IC 95 %] | Recall minas forzado [IC 95 %] | Exactitud [IC 95 %] | Base todo seguro [IC 95 %] | ≥90 % en ambas precisiones | ≥95 % en ambas precisiones |
|---|---:|---:|---:|---:|---:|---|---|
| `5x5-3/zone_random` | 85.7677 % [85.5080, 86.0236] | 96.1195 % [95.9959, 96.2394] | 94.1610 % [93.9771, 94.3397] | 91.7527 % [91.6199, 91.8836] | 61.5762 % [61.3428, 61.8090] | No alcanzada simultáneamente | No alcanzada simultáneamente |
| `6x6-6/zone_random` | 89.6903 % [89.5767, 89.8029] | 89.5384 % [89.4461, 89.6300] | 84.8417 % [84.7116, 84.9709] | 89.5984 % [89.5269, 89.6695] | 58.2444 % [58.1291, 58.3596] | No alcanzada simultáneamente | No alcanzada simultáneamente |
| `8x8-9/zone_random` | 92.5055 % [92.4407, 92.5699] | 90.7277 % [90.6765, 90.7786] | 83.7167 % [83.6304, 83.8027] | 91.3323 % [91.2920, 91.3725] | 62.4217 % [62.3524, 62.4910] | Alcanzada en ambas | No alcanzada simultáneamente |
| `10x10-15/zone_random` | 93.7402 % [93.7039, 93.7763] | 88.7663 % [88.7349, 88.7976] | 78.6633 % [78.6072, 78.7193] | 90.2904 % [90.2659, 90.3149] | 63.4837 % [63.4439, 63.5235] | No alcanzada simultáneamente | No alcanzada simultáneamente |

| Entorno | Decisiones | No exactas | Casillas-decisión | Brier (solo 0<p<1) | Cobertura de pista [IC 95 %] | Errores / casillas p=0 | Cota superior Wilson de error 95 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `5x5-3/zone_random` | 21425 | 0 | 167279 | 0.180663 | 95.7200 % [95.4406, 95.9829] | 0 / 73400 | 0.005233 % |
| `6x6-6/zone_random` | 48949 | 0 | 703364 | 0.166322 | 96.1470 % [95.9728, 96.3139] | 0 / 194176 | 0.001978 % |
| `8x8-9/zone_random` | 78392 | 1 | 1877488 | 0.134420 | 98.1121 % [98.0144, 98.2050] | 0 / 469772 | 0.000818 % |
| `10x10-15/zone_random` | 136818 | 0 | 5620155 | 0.134455 | 98.6471 % [98.5845, 98.7070] | 0 / 1071220 | 0.000359 % |

Fuentes: `artifacts/boards/<board_id>/zone_random/cell_metrics.json`. Incluyen todos los conteos TP/FP/TN/FN, abstenciones, denominadores y los diez tramos de calibración con sus Wilson de frecuencia observada. Brier y p media son continuos y no tienen IC binomial. Cero errores observados de pista no garantiza riesgo cero.

### Alcance y límites

En **5x5-3 con primer clic central**, el máximo posible demostrado es **512/560 = 91,43 %**, por lo que el **95 % es inalcanzable en ese escenario central**. No se ha demostrado un óptimo para el régimen de primer clic aleatorio; no se aplica ese techo indistintamente a `zone/random` ni a otros tamaños.

Es una sola realización con `tie_seed=0`; los IC no capturan la variación entre semillas de desempate de las políticas aleatorias. El primer clic aleatorio de la evaluación no garantiza la misma tasa con cualquier distribución de elecciones humanas, aunque el juego proteja cualquier primera casilla. Las adivinanzas pueden ser inevitables. No se extrapolan tasas al Personalizado y no se mide aprendizaje de niños ni mejora cognitiva.

### Tiempos y verificación de esta etapa

| Entorno | evaluate-levels (s reales) | evaluate-cells (s reales) |
|---|---:|---:|
| `5x5-3/zone_random` | 28.84 | 7.27 |
| `6x6-6/zone_random` | 77.04 | 18.20 |
| `8x8-9/zone_random` | 219.65 | 49.02 |
| `10x10-15/zone_random` | 768.22 | 154.19 |

Registros temporales fuera del repositorio: `/var/folders/4m/9jp438_d0pqffcz69jkk3dc80000gn/T/buscaminas-zona-final-jqe040wy/levels-<board_id>.log` y `cells-<board_id>.log`. Los JSON/CSV nuevos son locales e ignorados por Git. Las pruebas comprueban 2.000 semillas por nivel y por personalizado, en centro, borde y esquina; el primer clic vale 0 y su zona no contiene minas. Los resultados históricos y el conjunto legado se conservan byte a byte.

## Verificación de cierre

Los 117 archivos de `artifacts/boards/**` son locales e ignorados por Git; un clon
no los incluye. Las cifras requieren la copia de medición o una regeneración con
los comandos indicados, que puede diferir donde hubo decisiones no exactas.
Solo los 15 artefactos legados del 5×5 están rastreados.

- Duración de las evaluaciones finales, según los registros de `/tmp/buscaminas-medicion.tilkt6/eval_*.log`: 321,71 s (`6x6-6/zone_center`), 489,24 s (`6x6-6/cell_random`), 1090,62 s (`8x8-10/zone_center`) y 2218,25 s (`8x8-10/cell_random`). Cada evaluación se ejecutó una sola vez.
- `check_environment_metadata` aceptó los 117 archivos nuevos bajo `artifacts/boards/**`. Las ocho PNG de los cuatro entornos se generaron; se inspeccionaron visualmente las dos de `8x8-10/cell_random`.
- Los SHA-256 de los 15 artefactos legados coinciden con `docs/legacy_5x5_manifest.json`. `demo-agent --seed 42` coincide byte a byte con `docs/demo_agent_seed_42.txt`.
- Verificación histórica: la suite anterior pasó en el proyecto (70 pruebas), en un clon superficial (70) y en una copia sin `.git` (70; una comparación con Git omitida explícitamente).
- Etapa 6, paso 3: 92 pruebas pasaron en el proyecto y en una copia sin `.git` (una omitida). Los 15 SHA-256 legados y `demo-agent --seed 42` coinciden con sus referencias; los 117 archivos de `artifacts/boards/**` pasan la comprobación de metadatos.
- En un directorio temporal, un entrenamiento diminuto `4x4-1/zone_center` y dos ejecuciones de `evaluate-agent --boards 200 --tie-seed 0` produjeron `policy_comparison.json` idénticos byte a byte. No se usaron semillas finales ni artefactos reales para esta comprobación.
- Esta etapa modificó solo este informe, `docs/ARQUITECTURA_MULTITABLERO.md` y `README.md`, además de crear los resultados locales en `artifacts/boards/**`. Los resultados, registros y respaldos quedaron fuera del repositorio. No hubo commit ni push.
