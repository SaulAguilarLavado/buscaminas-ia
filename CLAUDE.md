# buscaminas-ia

Buscaminas para niños con pistas explicables y un agente que juega de forma visible.
La lógica del juego y del agente vive en Python; el frontend React aún no existe.

- Para trabajo de frontend, lee primero `docs/GUIA_FRONTEND.md`: reglas, niveles,
  contrato JSON del asesor (`advisor.py`) y lo que falta en Python.
- No reimplementes en JavaScript las reglas del juego ni el cálculo de riesgo; úsalos desde
  Python.
- Nunca envíes al navegador las minas ocultas de una partida en curso; las pistas solo
  señalan casillas con `tipo: "deduccion"`.
- Resultados y su alcance: `docs/RESULTADOS_MULTITABLERO.md`. No cites tasas para
  tableros o reglas no medidos.
- No modifiques los 15 artefactos legados de `artifacts/` (manifiesto en
  `docs/legacy_5x5_manifest.json`) ni sobrescribas resultados de `artifacts/boards/**`.
- Pruebas: `.venv/bin/python -m unittest discover -s tests -q`.
