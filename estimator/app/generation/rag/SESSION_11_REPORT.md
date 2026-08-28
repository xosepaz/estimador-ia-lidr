# Session 11 — Line-level verifiable citation + RAGAS baseline

## Parte 1 — Citación verificable a nivel de línea

Ejemplo real (consulta "Building a multi-vendor online marketplace with product catalog, shopping cart, checkout and dynamic pricing across vendors.", `search_mode="vector"`, `k=5`): las 5 líneas generadas citan `chunk_id`s reales del contexto recuperado, y `evidence` copia literalmente la cifra de horas del chunk fuente (`"Estimated hours: 200"`, etc.), no una paráfrasis. Reporte completo (estimación + `CitationReport`) en [`citation_report_example.json`](citation_report_example.json) — `grounded_lines=5`, `dangling_citation_lines=0`.

**Detección de citación colgante, probada a propósito**: se generó la misma estimación y se le inyectó manualmente una `SourceReference` con `chunk_id="99999"` (nunca recuperado) en la primera línea. `verify_citations` la clasificó correctamente como `dangling_citation`:

```
citation_verification_completed dangling_citation_lines=1 grounded_lines=4 ...
citation_verification_dangling_citations dangling_lines=[{'component': 'Shopping cart and checkout flow', 'status': 'dangling_citation', 'detail': "cited chunk_id(s) not present in the retrieved context: ['99999']"}]
```

**Caso "sin datos suficientes" con una consulta real fuera del corpus** (mobile app de reservas de restaurante, sin precedente directo): el modelo marcó `grounded=false, hours=0.0, sources=[]` en la línea sin soporte ("Booking and reservation management") en lugar de inventar una cifra, y sí fundamentó la línea para la que encontró un precedente parcialmente relacionado (un motor de citas/appointments). `verify_citations` clasificó ambas líneas correctamente (`insufficient_context` / `grounded`).

## Parte 2 — Evaluación RAGAS

Golden set extendido (Sesión 10 + `ground_truth` por consulta) en `scripts/golden_set_eval.py::GOLDEN_SET`. Juez: `gpt-4o-mini`. Embeddings: `text-embedding-3-small`. Reproducible con:

```bash
uv run python scripts/ragas_eval.py
```

| Consulta | faithfulness | answer_relevancy | context_precision | context_recall |
|---|---:|---:|---:|---:|
| e-commerce marketplace | 1.000 | 0.650 | 1.000 | 1.00 |
| mobile banking auth | 0.947 | 0.472 | 1.000 | 1.00 |
| IoT sensor monitoring | 0.500 | 0.182 | 1.000 | 0.50 |
| SaaS event risk-scoring | 0.714 | 0.480 | 0.450 | 1.00 |
| fleet GPS tracking | 0.778 | 0.604 | 0.806 | 1.00 |
| **Media** | **0.788** | **0.477** | **0.851** | **0.90** |

### Nota (lo que más llama la atención)

Lo más llamativo es **`answer_relevancy` sistemáticamente bajo (0.48 de media, incluso en la consulta con faithfulness/precision/recall perfectos)** — sospecho que es un artefacto de formato: mi `answer` es una lista de líneas "componente: horas (grounded/insufficient) — razón", que se aleja bastante de una respuesta en prosa directa a la pregunta, y `answer_relevancy` en RAGAS penaliza precisamente ese desajuste de forma vía preguntas sintéticas inversas, no necesariamente el contenido. La segunda cosa que me chirría es que **la consulta "IoT sensor monitoring" es, con diferencia, la más débil (faithfulness 0.50, context_recall 0.50)** — es la única consulta cuyo `ground_truth` se apoya en *dos* presupuestos históricos distintos, y con `k=5` la recuperación probablemente no trae chunks suficientes de ambos precedentes a la vez, así que la estimación generada solo puede fundamentarse en uno de los dos y el juez lo penaliza en cobertura frente a la referencia completa.
