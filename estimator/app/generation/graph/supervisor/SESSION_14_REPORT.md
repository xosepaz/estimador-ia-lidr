# Session 14 — Supervisor/workers + human-in-the-loop review gate

## Qué se construyó

`app/generation/graph/supervisor/` reorganiza el grafo lineal de la Sesión 13 en una topología en estrella:

```
        START
          │
          ▼
   ┌─▶ supervisor ──Command(goto)──┬──▶ requirements_extractor ──┐
   │                               ├──▶ budget_searcher ─────────┤
   │                               ├──▶ estimate_generator ──────┤
   └──────── aristas estáticas ────┴──▶ coherence_validator ─────┘
                                        │
                                        ▼
                                human_review_gate ──▶ finalize ──▶ END
```

- **`state.py`**: `SupervisorState` **hereda** de `EstimationState` (Sesión 13) — mismos acumuladores (`budget_matches`, `errors`) más dos nuevos: `agent_contributions` (auditoría, Nivel 3) y `routing_history` (cada decisión del supervisor, con su razón).
- **`agents.py`**: los cuatro especialistas. `requirements_extractor` hace también la clasificación en componentes (decisión documentada más abajo) — sigue sin usar ninguna tool. `budget_searcher`, `estimate_generator`, `coherence_validator` pasan por `guarded_dispatch` para su única tool respectiva.
- **`privilege.py`** (Nivel 3): `AGENT_PRIVILEGES` es la allowlist real, no documentación — `guarded_dispatch` comprueba **antes** de ejecutar, nunca al revés. Cada llamada (permitida, denegada o fallida) genera una fila de `AgentContribution` y un evento `structlog`.
- **`supervisor.py`**: el enrutador — un `SupervisorDecision` (Structured Outputs, `next_agent: Literal[...]`) más tres frenos deterministas: presupuesto de pasos (`SUPERVISOR_MAX_STEPS=10`), guarda de legalidad (la propuesta del LLM se descarta si el agente propuesto no tiene ya trabajo pendiente según la "escalera de dependencias"), y el fallback determinista (la misma escalera) cuando el LLM falla o propone algo ilegal. `Command(goto=...)` construido a mano — sin `create_supervisor`.
- **`gate.py`** (Nivel 2): `review_reasons` (función pura, testeable aparte) comprueba las tres condiciones del enunciado; `human_review_gate` llama a `interrupt()` **antes** de cualquier escritura (ver nota sobre `interrupt()` más abajo), y `finalize` deriva el `status` final de la decisión humana o de la validación.
- **`build.py`** + **`app/routers/supervisor_estimation.py`**: la topología (`destinations=` explícito) y los tres verbos HTTP (start / state / resume), añadiendo `"awaiting_human_review"` como nuevo valor de `status` sin romper el contrato existente.

## Herramienta que faltaba: `validate_estimate`

La Sesión 12 dejó `validate_estimate` como extensión opcional sin implementar. Esta sesión la necesitaba de verdad (`coherence_validator`), así que se completó en `app/generation/agentic/tools.py`: comprueba componentes sin presupuesto, coherencia de la suma total, y una señal nueva y honesta de "fuera de rango histórico" — `reference_spread_ratio` ((max−min)/mediana de las referencias de cada componente), calculada en `calculate_estimate` y consumida aquí. No hay un rango externo con el que comparar (no tenemos eso), así que "fuera de rango" se define como "los propios precedentes históricos se contradicen entre sí más de lo razonable" — una señal derivable y honesta, no una comprobación vacía.

## Verificación de la API de `interrupt()`, no solo lectura de documentación

Antes de escribir `gate.py` se verificó en vivo, con un grafo mínimo de 3 líneas y `InMemorySaver`, que `ainvoke()` devuelve `{"...", "__interrupt__": [Interrupt(value=..., id=...)]}` al pausar, y que `graph.ainvoke(Command(resume=valor), config)` sobre el mismo `thread_id` continúa correctamente. También se confirmó contra el propio docstring de `interrupt()` (no contra documentación de terceros) que **el nodo entero se re-ejecuta desde el principio al reanudar** — por eso `human_review_gate` calcula `review_reasons` (barato, puro) y solo después llama a `interrupt()`, sin ninguna escritura de estado antes.

## Traza real — `sample_transcript_edge_case.txt`

Ejecutada de verdad vía HTTP dentro de Docker (no simulada): [`../../exercises/session-14/supervisor_trace_edge_case.txt`](../../exercises/session-14/supervisor_trace_edge_case.txt) (log del contenedor, filtrado de ruido de HuggingFace), más las respuestas JSON de arranque y reanudación en la misma carpeta.

Resumen: 8 componentes, `budget_searcher` hace 8 llamadas a `search_budgets` (una por componente, cada una auditada), `coherence_validator` detecta **4 componentes con dispersión histórica alta** → `human_review_gate` pausa (`status="awaiting_human_review"`) → confirmado que la pausa sobrevive a una consulta `GET /state` independiente (persistida en Postgres, no en memoria del proceso) → reanudado con `{"decision": "approve", "note": "..."}` → `status="validated"`. Un tercer intento de reanudación sobre el mismo `thread_id` devuelve `409` correctamente (nada pendiente).

## Dos bugs reales encontrados y arreglados

1. **El mismo bug del reranker singleton, tercera vez.** `budget_searcher` llamaba a `retrieve(..., rerank=True)` sin pasar `reranker=get_reranker()` — con 8 componentes, el cross-encoder se recargó 8 veces desde disco (confirmado en la primera traza real: 8 líneas `reranker_loaded`, ~5-20s cada una). Ya se había arreglado esta misma clase de bug en la Sesión 10 (el endpoint de búsqueda) y en la Sesión 12 (el agente manual) — cada vez que se abre un nuevo camino de código hacia `retrieve()` hay que acordarse de pasar el singleton explícitamente; no hay nada que lo fuerce a nivel de tipos. Corregido y reverificado: la segunda traza real muestra `reranker_loaded` una sola vez.
2. **Error de codificación en una prueba manual con curl, no en el código.** Un primer intento de `resume` con una nota en español con tildes devolvió `400 "There was an error parsing the body"` — el fallo ocurrió en el parseo del body de FastAPI antes de que mi código se ejecutara siquiera (confirmado por los logs: ningún evento `human_review_resumed` correspondiente a esa llamada). Un segundo intento con una nota en inglés funcionó limpiamente. Documentado aquí para que quede claro que no es un bug del endpoint.

## Nivel 3 — privilegio verificado en vivo

Se probó `guarded_dispatch` con una violación deliberada (`budget_searcher` intentando llamar a `calculate_estimate`, que no está en su allowlist): la función interna del tool nunca llegó a ejecutarse (`called['flag'] is False`), la denegación quedó registrada como `AgentContribution(outcome="denied")` y como evento `structlog` `agent_privilege_denied`.

## Nota sobre el material de la Sesión 14

`upstream/session_14` ya contiene la solución de referencia completa del instructor (arquitectura, nombres, tests) en vez de solo el scaffolding vacío que describe el propio enunciado. Se trajeron únicamente las dos transcripciones de ejemplo (fixtures dadas); la arquitectura, nombres de módulos y decisiones de diseño de este documento son propios, sin consultar esa solución de referencia — mismo criterio aplicado en todas las sesiones 9-13 de este repositorio.
