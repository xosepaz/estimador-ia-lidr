# Session 12 — Hand-rolled agent over the Responses API

## Qué se construyó

- `app/generation/agentic/tools.py`: flat Responses-API tool schemas (`strict: true`) for `search_budgets` (wraps `app.generation.rag.retrieval.pipeline.retrieve` — Session 09-10's hybrid+rerank retriever, not reimplemented) and `calculate_estimate` (pure Python, median + 15% contingency, `unbudgeted` flag instead of inventing a number for components with no historical precedent — adapted from the provided `calculate_estimate_skeleton.py`).
- `app/generation/agentic/agent.py`: the manual reasoning → action → observation loop. `client.responses.create` with `tools=` and `reasoning={"effort": "medium", "summary": "auto"}`; scans `response.output` for `function_call` items, executes them, returns `function_call_output` items keyed by `call_id`, re-calls with `previous_response_id`. `MAX_ITERATIONS=8` safeguard in addition to natural termination (no more `function_call` items).
- Debugged the loop mechanics cheaply with `gpt-5-mini` + `sample_transcript_simple.txt` first, then ran the real deliverable with `gpt-5` (`reasoning.effort=medium`) + `sample_transcript_complex.txt`.

## Traza real — `sample_transcript_complex.txt` (`gpt-5`, effort=medium)

Ver [`../../exercises/session-12/agent_trace_complex.txt`](../../exercises/session-12/agent_trace_complex.txt) para la traza completa. Resumen: 2 iteraciones, 4 llamadas a `search_budgets` (una por componente: backend, integración SAP, app móvil, panel de analítica — **lanzadas en paralelo dentro de la misma iteración**, algo que el modelo decidió por sí mismo, no algo que yo programé), 1 llamada a `calculate_estimate` con los 4 componentes, terminación limpia (el modelo deja de llamar tools y devuelve el texto final). Cumple los cinco criterios de aceptación del enunciado.

## Bug real encontrado y arreglado: reranker recargado por cada llamada

La primera ejecución mostró 4 líneas `reranker_loaded` (una por cada `search_budgets`, ~5.5s cada una) — el mismo bug de la Sesión 10 (`CrossEncoderReranker.from_settings()` construye una instancia nueva si no se le pasa una), reintroducido aquí porque `search_budgets` llama a `retrieve()` directamente, fuera del sistema de dependencias de FastAPI que ya tenía el fix. Arreglado pasando el singleton cacheado (`app.dependencies.get_reranker()`) explícitamente — la segunda ejecución solo carga el modelo una vez y reutiliza la instancia en las 4 llamadas.

## Hallazgo honesto: el agente no siempre cura bien los `reference_amounts` cuando el precedente no existe

Ejecuté el agente dos veces sobre la misma transcripción compleja (antes y después del fix del reranker, mismo modelo y prompt). En la primera ejecución, el modelo razonó explícitamente sobre qué importes de los devueltos por `search_budgets` eran relevantes para "Integración con SAP" y concluyó que **ninguno lo era**, pasando una lista vacía — `calculate_estimate` la marcó correctamente como `unbudgeted` (0h) y el texto final incluso recomendaba una sesión de alcance dedicada. En la segunda ejecución (mismo modelo, mismo prompt, misma transcripción), el modelo decidió "usar todos los importes devueltos" sin filtrar, y "Integración SAP" acabó con una cifra de 138h derivada de presupuestos de logística/retail/finanzas que no tienen nada que ver con una integración SAP real.

Esto **no es un bug de mi código** — ambas ejecuciones siguieron el bucle correctamente y `calculate_estimate` hizo exactamente lo que se le pidió con los datos que recibió. Es una debilidad real del diseño actual: `search_budgets` no devuelve ninguna señal de relevancia más allá del orden de la lista (al usar `rerank=True` se pierde el campo `distance`, que sí existía en modo vectorial puro), así que el modelo tiene que decidir por sí solo, turno a turno, qué importes son genuinamente pertinentes — y no lo hace de forma determinista. Es exactamente el tipo de problema que el enunciado señala ("si el agente elige mal... casi siempre es la descripción, no el modelo") y que se optimizará en el directo: candidatos para mejorar son (a) devolver un score de relevancia explícito en los items de `search_budgets` aunque se use reranking, y (b) instruir más directivamente en la descripción de la tool que un item con baja relevancia semántica al query no debe usarse como referencia.

## Extensión opcional (`validate_estimate`)

No implementada en esta entrega — explorada conceptualmente para el directo: aplicaría los guardrails de la Sesión 4 (rangos razonables por hora/componente, presencia de componentes `unbudgeted`, coherencia del total) como última tool antes de devolver el resultado.
