# Session 10 — Hybrid search + reranking: golden-set evaluation

Corpus: the same 15-document / 62-chunk seed from `data/budgets_sample.json` (Sessions 07-08), ingested via `POST /embeddings/ingest`. Reranker: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (multilingual, CPU). All four configurations run against the real, live stack (`POST /embeddings/search`), `k=5`, `recall_width=50` for the reranked configurations — see `scripts/golden_set_eval.py`, reproducible with:

```bash
uv run python scripts/golden_set_eval.py
# or: docker compose run --rm estimator python scripts/golden_set_eval.py
```

## Golden set (5 queries, hand-annotated against the actual corpus)

| Query | Relevant `budget_id`(s) |
|---|---|
| e-commerce marketplace | `BUD-2023-003` |
| mobile banking auth | `BUD-2024-001` |
| IoT sensor monitoring | `BUD-2024-003`, `BUD-2022-008` |
| SaaS event risk-scoring | `BUD-2024-005`, `BUD-2024-008` |
| fleet GPS tracking | `BUD-2023-004` |

The two 2-budget queries pair projects that share a technical pattern across different domains on purpose (IoT sensors + real-time ingestion + prediction: factory floor vs. farming; event ingestion + real-time risk scoring: product analytics vs. security) — the kind of match a lexical/keyword search would likely miss but a semantic one should catch, and vice versa for surface-level keyword overlaps.

## Results

| Config | Búsqueda | Reranking | Mean precision@5 | Median latency (ms) | Mean latency (ms) |
|---|---|---|---:|---:|---:|
| A | Vectorial | No | 0.92 | 284 | 281 |
| B | Híbrida | No | 0.92 | 365 | 371 |
| C | Vectorial | Sí | 0.92 | 1569 | 1560 |
| D | Híbrida | Sí | 0.92 | 1464 | 1449 |

Per-query detail:

| Query | A | B | C | D |
|---|---:|---:|---:|---:|
| e-commerce marketplace | 1.00 | 1.00 | 1.00 | 1.00 |
| mobile banking auth | 0.80 | 0.80 | 0.80 | 0.80 |
| IoT sensor monitoring | 1.00 | 1.00 | 1.00 | 1.00 |
| SaaS event risk-scoring | 1.00 | 1.00 | 1.00 | 1.00 |
| fleet GPS tracking | 0.80 | 0.80 | 0.80 | 0.80 |

(Reranker latency excludes its one-time model-load cost — the runner warms it up with a throwaway call before timing starts, since that cost is amortised across the life of the process, not paid per query.)

## Por qué el precision@5 no supera 0.92 en ninguna configuración, y por qué las cuatro dan el mismo número

Las dos consultas con precisión 0.80 (`mobile banking auth`, `fleet GPS tracking`) tienen un único presupuesto realmente relevante en el golden set, y ese presupuesto solo aporta **4 chunks** al corpus (confirmado contando filas en `chunks` agrupadas por documento). Con `k=5`, la quinta posición viene inevitablemente de otro presupuesto — en la práctica, en ambos casos el "casi acierto" fue otro presupuesto del mismo sector (`BUD-2024-006`, DeFi wallet, también finance, para la consulta bancaria). Esto es un **techo del propio golden set y del tamaño del corpus**, no un fallo de recuperación: ninguna de las cuatro configuraciones puede superar 0.80 en esas dos consultas sin que yo mismo anotara más de un presupuesto como relevante, y no lo haría honestamente — la DeFi wallet no es un buen precedente para estimar autenticación bancaria con OAuth2/PSD2.

Que las **cuatro configuraciones empaten exactamente** en precisión (0.92 de media, mismo patrón por consulta) es el resultado real, no una casualidad de redondeo: con un corpus de solo 62 chunks y consultas razonablemente distintivas, la búsqueda vectorial simple de la Sesión 08 ya coloca los chunks correctos en el top-5 de partida. Ni la fusión con búsqueda léxica (RRF) ni el reranking con cross-encoder tienen margen para mejorar algo que ya estaba bien — y, siendo honesto, tampoco lo empeoran, que también es una señal útil.

## Coste: la diferencia real está en la latencia, no en la precisión

La tabla de resultados es clara en esto: activar el reranker multiplica la latencia por **~5-6×** (de ~280-370 ms a ~1450-1570 ms) sin ganar ni un punto de precisión en este golden set. La búsqueda híbrida (fusión RRF) añade un coste mucho más modesto (~30% sobre la vectorial pura) también sin ganancia de precisión aquí.

## Conclusión (Paso 5)

Para este golden set y este tamaño de corpus (15 documentos / 62 chunks), usaría la **Configuración A (vectorial, sin reranking)**: es la más barata en latencia y no hay evidencia, con estos datos, de que la búsqueda híbrida o el reranking mejoren la precisión — solo la empatan a un coste de latencia notablemente mayor en el caso del reranker. No descartaría el reranker en general: el problema descrito en el enunciado del ejercicio ("presupuesto de pagos quiere decir e-commerce") es real y lo he visto en el trace de la Sesión 09 (un chunk de fichaje horario de RRHH ganó a cuatro chunks de e-commerce genuinamente relevantes), pero ese fallo concreto era de **una consulta mal formada** (la transcripción cruda embebida entera), no de que la búsqueda vectorial per se sea insuficiente frente a una consulta bien formada como las de este golden set. Con solo 62 chunks, además, es fácil que cualquier técnica de recuperación razonable acierte — el argumento a favor del reranking se sostendría mejor con un corpus bastante más grande y ruidoso, donde la búsqueda vectorial simple empiece a devolver más falsos positivos "cercanos mas no relevantes". Si tuviera que decidir hoy sobre esto, activaría el reranking solo quirúrgicamente: cuando el score/distancia del top-1 vectorial no sea claramente mejor que el resto (la señal de "todo parece igual de bueno" que ya vimos en el trace de la Sesión 09), no como comportamiento por defecto en cada consulta.
