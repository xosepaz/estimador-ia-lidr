# Estimator — Servicio IA de estimación de software

Servicio IA en FastAPI que estima proyectos de software a partir de un formulario tipado. Es la pieza Python del programa **Master en AI Engineering**: un endpoint pensado para ser consumido por un backend de negocio (Rails, Streamlit u otro), no por un usuario final.

A partir de la **Sesión 04** el contrato es deliberadamente estrecho:
- entrada tipada (`description` + tres enums),
- salida en texto libre,
- prompt fuera del código en templates Jinja2 versionados (`app/prompts/<use_case>/<version>/`).

La inteligencia adicional (output estructurado, guardrails, cache semántico) se construye encima de esta base en directo.

## Cómo levantar

### Con Docker (recomendado)

```bash
cd estimator
cp .env.example .env  # añade al menos OPENAI_API_KEY o ANTHROPIC_API_KEY
docker compose up --build
```

El servicio queda en `http://localhost:8000` (Swagger en `/docs`, health en `/health`). Redis arranca como servicio vecino para el cache exact-match del wrapper.

### Sin Docker

```bash
cd estimator
uv sync
uv run uvicorn app.main:app --reload
```

### Probar el endpoint

```bash
curl -X POST http://localhost:8000/api/v1/estimate \
  -H "Content-Type: application/json" \
  -d '{
    "description": "A small B2B SaaS to manage employee equipment loans across teams. Role-based access, audit trail, weekly digest.",
    "project_type": "web_saas",
    "detail_level": "medium",
    "output_format": "phases_table"
  }'
```

Respuesta:

```json
{
  "text": "| phase | duration_weeks | cost_eur | confidence_pct | …",
  "prompt_version": "v1"
}
```

### Cliente Streamlit

El cliente Streamlit es un formulario que construye el JSON y muestra el `text` recibido. Corre fuera de Docker y consume la API por HTTP:

```bash
cd estimator
uv run streamlit run streamlit_app.py
# Abrir http://localhost:8501
```

La URL del servicio se lee de `ESTIMATOR_API_BASE_URL` (default `http://localhost:8000`).

## Cómo testar

```bash
cd estimator
uv run pytest
```

La batería corre en milisegundos sin tocar APIs externas. Cubre cuatro categorías:

- `tests/test_schemas.py` — validaciones del `EstimationRequest` (longitudes, enums, campos obligatorios).
- `tests/test_prompts.py` — render del template `v1`: `description` aparece dentro de `<project_description>`, los bloques condicionales por `output_format` y `detail_level` solo se incluyen cuando aplica, y `StrictUndefined` falla early ante variables faltantes.
- `tests/test_estimate_endpoint.py` — endpoint con el wrapper LLM mockeado vía `app.dependency_overrides`: comprueba el contrato 200/422, que `system_prompt` y `user_message` viajan separados, y que la respuesta lleva `prompt_version="v1"`.
- `tests/test_llm_wrapper.py` y `tests/test_cache.py` — wrapper y cache de la Sesión 03, intactos.

## Estructura del proyecto

```
estimator/
├── app/
│   ├── main.py                        # FastAPI app, CORS, lifespan, /health
│   ├── config.py                      # Settings (Pydantic Settings, .env)
│   ├── dependencies.py                # Singletons cacheados: cache + LLMWrapper
│   ├── routers/
│   │   └── estimations.py             # POST /api/v1/estimate
│   ├── schemas/
│   │   └── estimation.py              # EstimationRequest, EstimationResponse, enums
│   ├── prompts/
│   │   ├── loader.py                  # Environment Jinja2 + render_estimation_prompt
│   │   └── estimation/
│   │       └── v1/
│   │           ├── system.j2          # rol + reglas + bloques condicionales + include
│   │           ├── user.j2            # bloque <project_description>
│   │           └── examples.j2        # few-shot examples
│   └── services/
│       ├── llm_wrapper.py             # LiteLLM Router con fallback y cost tracking
│       └── cache.py                   # Redis exact-match cache
├── tests/
│   ├── test_schemas.py
│   ├── test_prompts.py
│   ├── test_estimate_endpoint.py
│   ├── test_llm_wrapper.py
│   └── test_cache.py
├── streamlit_app.py                   # Formulario que consume /api/v1/estimate
├── Dockerfile                         # Multi-stage con uv
├── docker-compose.yml                 # Servicio IA + Redis
└── pyproject.toml
```

### Versionado de prompts

La estructura `app/prompts/<use_case>/<version>/` no es opcional: `v1/` ya existe desde el primer día porque versionar un prompt es la forma más barata de habilitar A/B testing y rollback en producción. Cuando una iteración del prompt se cocina, se crea `v2/` al lado y `render_estimation_prompt(request, version="v2")` lo recoge sin tocar router ni schemas.

Lo que vive **fuera** del template (en código): el contrato (`EstimationRequest`), el switch de versión y el wrapper. Todo lo demás (rol del modelo, reglas, ejemplos, formatos de salida, niveles de detalle) vive dentro del `.j2`. Si para cambiar el comportamiento del modelo hay que tocar Python, la separación está rota.

## Variables de entorno

| Variable | Default | Notas |
|---|---|---|
| `OPENAI_API_KEY` | — | Requerido al menos uno de los dos |
| `ANTHROPIC_API_KEY` | — | Requerido al menos uno de los dos |
| `PRIMARY_MODEL` | `gpt-4o-mini` | Modelo principal del Router |
| `FALLBACK_MODEL` | `claude-haiku-4-5-20251001` | Se usa si el primario falla |
| `REDIS_URL` | `redis://localhost:6379` | Cache exact-match |
| `CACHE_TTL` | `86400` | Segundos |
| `APP_ENV` | `development` | Controla el renderer de structlog |
| `ESTIMATOR_API_BASE_URL` | `http://localhost:8000` | Lo lee el cliente Streamlit |

`get_settings()` es un singleton cacheado con `lru_cache`: cualquier cambio en `.env` requiere reiniciar uvicorn (no basta con `--reload`).

---

## Sesión 5 — Memoria conversacional y adjuntos

A partir de la Sesión 05 el estimator deja de ser puramente transaccional y soporta **sesiones conversacionales**: el cliente puede refinar el alcance del proyecto a lo largo de varios turnos, subir documentos (PDF/Word) y el sistema recuerda el proyecto en curso entre llamadas. El endpoint `POST /api/v1/estimate` original se mantiene intacto para compatibilidad y para la demo transaccional.

### Endpoints nuevos

```
POST /sessions                              → 201 {"session_id": "<uuid>"}
GET  /sessions/{session_id}                 → 200 {session_id, message_count, max_turns, metadata}
POST /sessions/{session_id}/estimate        → 200 EstimationResponse
   (multipart/form-data: transcript, project_type, detail_level, output_format, attachments[])
```

Ejemplo end-to-end con httpie:

```bash
http POST :8000/sessions
# {"session_id": "abc-123"}

http -f POST :8000/sessions/abc-123/estimate \
  transcript="Queremos estimar un CRM llamado Nimbus en React + Postgres para el equipo de ventas." \
  project_type=web_saas detail_level=medium output_format=phases_table \
  attachments@spec.pdf

http GET :8000/sessions/abc-123
# Inspecciona el ProjectMetadata acumulado y el tamaño del historial.
```

Y un segundo turno reutilizando el mismo `session_id` sin repetir el contexto:

```bash
http -f POST :8000/sessions/abc-123/estimate \
  transcript="Añade un módulo de facturación con Stripe." \
  project_type=web_saas detail_level=medium output_format=phases_table
```

La respuesta del segundo turno integra Nimbus + React + Postgres + facturación porque el `<project_metadata>` se inyecta en el system prompt y el historial reciente viaja en el array `messages`.

### Decisiones de diseño

1. **Camino B para los adjuntos.** Extraemos el texto del PDF/Word **dentro del servicio IA** con `pypdf` y `python-docx`, lo recortamos a `MAX_ATTACHMENT_CHARS` y lo concatenamos al transcript con fences explícitos (`--- attachment: spec.pdf ---`). La alternativa (Camino A: subir el binario a la Files API de OpenAI o Anthropic) habría sido más corta de implementar pero acopla el wrapper a un proveedor multimodal concreto. Camino B mantiene `complete_structured_chat` agnóstico de proveedor (texto en, texto fuera vía LiteLLM Router + Instructor) y prepara el terreno para el chunking real de RAG en el módulo 3. La extracción es robusta a páginas corruptas (fallos por página se loguean y se ignoran) y a archivos vacíos.

2. **`project_metadata` con extractor LLM, no heurística.** Tras cada respuesta del estimador, una **segunda llamada** al LLM (modelo barato configurable vía `METADATA_EXTRACTOR_MODEL`, por defecto `gpt-4o-mini`) lee el último turno y devuelve un `ProjectMetadata` parcial vía Instructor. Lo fusionamos con el previo: campos escalares sobrescriben si vienen no-nulos, la lista de tecnologías se une case-insensitively. Se eligió el extractor LLM frente a una heurística regex porque el coste de una llamada con prompt corto es marginal y la robustez frente a paráfrasis del usuario es mucho mejor — y porque el curso enseña precisamente cómo construir estos pasos con LLMs. Si la llamada falla, se loguea y se conserva la metadata previa: la conversación no se cae por una extracción rota.

3. **Memoria en proceso, no Redis ni Postgres.** El `SessionStore` es un `dict` en memoria del worker FastAPI. La volatilidad (estado perdido al reiniciar el contenedor) es **intencional** para esta fase y está documentada en el docstring del store. La persistencia entre reinicios entra en el directo cuando hablemos de compresión de memoria con anclas.

4. **Cachés desactivadas en el path conversacional.** Cada turno depende del historial + metadata + adjuntos: dos transcripciones idénticas en sesiones distintas **no** son la misma llamada. El método nuevo `EstimationService.estimate_conversational` por tanto no consulta ni el cache exact-match ni el semántico, y `EstimationResponse.cached` siempre es `false` en este path. El endpoint transaccional original `POST /api/v1/estimate` sigue usando las dos cachés sin cambios.

5. **Ventana deslizante con `MAX_CONVERSATION_TURNS=6` por defecto.** El system prompt se regenera fresco cada turno desde el `ProjectMetadata` actual, así que no consume slot. Lo que llega al LLM en el turno N es: `[system_v2] + últimos N pares (user, assistant) + nuevo user`. Cuando el historial supera el tope, los pares más antiguos se descartan en bloque para preservar la alternancia de roles. El siguiente paso (resumen acumulativo + anclas) lo construimos en el directo.

### Variables de entorno nuevas

| Variable | Default | Notas |
|---|---|---|
| `MAX_CONVERSATION_TURNS` | `6` | Pares user+assistant que mantiene la ventana. |
| `MAX_ATTACHMENT_CHARS` | `60000` | Corte por archivo extraído. Trunca, no rechaza. |
| `METADATA_EXTRACTOR_MODEL` | `gpt-4o-mini` | Modelo de la segunda llamada por turno. |

### Tests del Paso 7

```bash
uv run pytest tests/test_sessions_metadata.py tests/test_sessions_attachments.py tests/test_sessions_window.py -v
```

Los tres tests son de integración con `TestClient`, un `FakeLLMWrapper` que captura cada llamada y devuelve resultados scripted, y un `SessionStore` aislado por test (sin singleton). Cubren los tres criterios del enunciado: dos turnos acumulan metadata, el contenido de un PDF llega al `messages` del LLM, y enviar más turnos que `MAX_CONVERSATION_TURNS` nunca infla el array de mensajes más allá del límite.

### Cliente Rails

El cliente Rails (`estimator-web/`) se adaptó al flujo conversacional con un nuevo controller `ChatSessionsController` (rutas `/chat_sessions`, root re-apuntado aquí), un panel lateral con el `ProjectMetadata` actual, multipart vía `faraday-multipart` y un botón "Nueva conversación" que destruye el mirror local y arranca una sesión limpia. El endpoint transaccional `EstimationsController` se mantiene operativo para la demo histórica.

---

---

## Sesión 7 — Embedding pipeline (pre-ejercicio)

El módulo `app/embedding_pipeline/` convierte presupuestos históricos en vectores de texto usando `text-embedding-3-small`. El producto de este ejercicio no persiste en ninguna base de datos vectorial; los vectores se generan en memoria y se devuelven por HTTP. La persistencia vectorial entra en la Sesión 08 (PostgreSQL + pgvector).

### Estrategia de chunking

Un componente del presupuesto = un chunk. El texto de cada chunk combina el contexto del presupuesto padre (resumen del proyecto, sector, tecnología, año) con los detalles del componente. Esto es un *contextual chunk header*: sin él, un componente "Authentication backend" perdería la pista de a qué cliente y sector pertenece.

### Endpoint

```
POST /embeddings/ingest
```

Acepta una lista de presupuestos en formato JSON y devuelve los chunks vectorizados más estadísticas de coste:

```bash
curl -X POST http://localhost:8000/embeddings/ingest \
  -H "Content-Type: application/json" \
  -d @data/budgets_sample_wrapped.json
```

O directamente desde Swagger UI en `/docs` → sección **embeddings**.

Datos de muestra en `data/budgets_sample.json` (15 presupuestos, sectores variados, array JSON plano). `IngestRequest` espera `{"budgets": [...]}`, así que `data/budgets_sample_wrapped.json` es el mismo array envuelto en esa clave — es el fichero que hay que usar contra el endpoint (el `curl` de arriba y el body que pegues en Swagger).

### Script de comparación semántica (retirado en Sesión 8)

`scripts/compare.py` (similitud coseno entre dos textos sueltos) fue reemplazado en la Sesión 8 por `query_examples.py`, que ejercita el endpoint real de búsqueda semántica (`POST /embeddings/search`) sobre el corpus persistido — ver la sección "Sesión 8" más abajo.

Resultados del sanity check original (Sesión 7) con tres parejas de prueba disponibles en `app/embedding_pipeline/SANITY_CHECK.md`.

### Dependencias nuevas (Sesión 7)

| Paquete | Uso |
|---|---|
| `tiktoken>=0.7.0` | Contar tokens antes de llamar a la API de embeddings |

`openai>=1.0` ya era dependencia desde la Sesión 01.

---

## Sesión 8 — Persistencia con Postgres + pgvector y búsqueda semántica

El pipeline de la Sesión 7 generaba embeddings en memoria y los devolvía por HTTP sin persistirlos. La Sesión 8 los guarda en Postgres (extensión `pgvector`) y expone `POST /embeddings/search` para resolver una query semántica real vía SQL.

### Levantar Postgres

```bash
cd estimator
docker compose up estimator-postgres -d
docker compose exec estimator-postgres psql -U estimator -d estimator -c "SELECT version();"
```

> El servicio se llama `estimator-postgres` (no `postgres`): el `docker-compose.yml` raíz combina este fichero con el de `estimator-web/` vía `include:`, que ya declara su propio servicio `postgres` (la base de datos de Rails, puerto 5432, imagen `postgres:16-alpine` sin pgvector). Dos servicios con el mismo nombre rompen el `include:`, así que este va con nombre, `container_name`, volumen y puerto de host (**5433**) distintos. Desde dentro de la red de Docker (p. ej. el propio contenedor `estimator`) se sigue accediendo como `estimator-postgres:5432`; desde el host (alembic, scripts locales) es `localhost:5433`.

### Migraciones (Alembic, plantilla async)

```bash
uv run alembic upgrade head
```

`alembic/env.py` toma la URL de conexión de `Settings.DATABASE_URL` (mismo mecanismo de carga de `.env` que el resto de la app, no una variable de entorno cruda separada) y registra el tipo `vector` de pgvector en `do_run_migrations` — sin eso, la reflexión de Alembic no reconoce las columnas `vector` y genera migraciones inconsistentes. La migración inicial (`alembic/versions/0001_initial_schema.py`) crea la extensión y las tablas `documents`/`chunks`.

### Endpoints

```
POST /embeddings/ingest   — chunkea, embebe y persiste un presupuesto en una transacción
POST /embeddings/search   — embebe la query y devuelve los k chunks más cercanos (cosine)
```

```bash
# Ingesta (un documento por llamada; 409 si source_path ya existe)
curl -X POST http://localhost:8000/embeddings/ingest \
  -H "Content-Type: application/json" \
  -d '{"source_path": "data/budgets/BUD-2024-001.json", "document_type": "historical_budget", "content": { ... }}'

# Búsqueda
curl -X POST http://localhost:8000/embeddings/search \
  -H "Content-Type: application/json" \
  -d '{"query": "REST API with OAuth authentication for fintech sector", "k": 5}'
```

### Script de queries representativas

```bash
docker compose run --rm estimator python query_examples.py
# o, fuera del contenedor (con el servicio corriendo y accesible en ESTIMATOR_API_BASE_URL):
uv run python query_examples.py
```

Cinco queries (componente directo, reformulación semántica, dominio distinto, ambigua, muy específica) contra el corpus de 15 presupuestos / 62 chunks de `data/budgets_sample.json`. Salida real en `output_examples.txt`.

### Decisiones de schema

**(a) Dos tablas, no una.** Un presupuesto produce N chunks. Una sola tabla con la metadata del documento duplicada en cada fila de chunk pierde integridad referencial (actualizar el documento implica actualizar N filas) y convierte borrar un presupuesto en una limpieza manual multi-fila. Con `documents` + `chunks` y `ON DELETE CASCADE`, borrar un documento borra automáticamente sus chunks.

**(b) `metadata` como JSONB, no columnas.** La metadata estable (tipo de documento, tipo de chunk, fechas) vive en columnas tipadas; la metadata variable o que el chunker puede enriquecer (sector, tecnologías, complejidad) va en JSONB. El índice GIN (`ix_chunks_metadata_gin`) permite consultar por claves arbitrarias del JSON sin migrar el schema cada vez que el chunker añade un campo nuevo. (Nota de implementación: `metadata` es el nombre reservado que SQLAlchemy usa para el registro `MetaData` de la clase declarativa, así que los modelos ORM mapean la columna bajo `doc_metadata`/`chunk_metadata` en Python — la columna real en la base de datos sigue llamándose `metadata`.)

**(c) `cosine_distance`, no `l2_distance` ni `max_inner_product`.** Los embeddings de `text-embedding-3-small` están normalizados, así que cosine e inner product dan resultados equivalentes en la práctica. Se elige cosine por ser la convención más extendida en literatura RAG, y para que cuando el directo añada el índice HNSW con `vector_cosine_ops` el operador de la query y la operator class del índice coincidan — si no coinciden, Postgres ignora el índice silenciosamente y cae a sequential scan sin avisar.

**(d) Sin índice vectorial todavía.** Deliberado: sin índice, Postgres hace sequential scan completo sobre `chunks.embedding` (confirmado con `EXPLAIN`, ver más abajo). Para el volumen actual del corpus (15 documentos, 62 chunks) esto responde en unos cientos de ms — perfectamente aceptable, y es justo el baseline contra el que el directo mide el impacto de HNSW/IVFFlat.

```
$ docker compose exec estimator-postgres psql -U estimator -d estimator -c \
    "EXPLAIN SELECT id FROM chunks ORDER BY embedding <=> (SELECT embedding FROM chunks LIMIT 1) LIMIT 5;"
                                  QUERY PLAN
-------------------------------------------------------------------------------
 Limit  (cost=8.93..8.94 rows=5 width=16)
   InitPlan 1 (returns $0)
     ->  Limit  (cost=0.00..0.12 rows=1 width=18)
           ->  Seq Scan on chunks chunks_1  (cost=0.00..7.62 rows=62 width=18)
   ->  Sort  (cost=8.80..8.96 rows=62 width=16)
         Sort Key: ((chunks.embedding <=> $0))
         ->  Seq Scan on chunks  (cost=0.00..7.78 rows=62 width=16)
```

(Real output against the 62-chunk corpus ingested from `data/budgets_sample.json` — "Seq Scan on chunks" is the line that disappears once the live session adds an HNSW index.)

### Dependencias nuevas (Sesión 8)

| Paquete | Uso |
|---|---|
| `sqlalchemy>=2.0` | ORM async (`Document`, `Chunk`) |
| `asyncpg>=0.29` | Driver async de Postgres recomendado por SQLAlchemy 2.0 |
| `pgvector>=0.3` | Tipo `Vector` + operadores de distancia (`cosine_distance`, etc.) para SQLAlchemy |
| `alembic>=1.13` | Migraciones |

### Fuera de alcance (deliberado — llega en directo)

Índices vectoriales (HNSW/IVFFlat), filtros por metadata en la query, búsqueda híbrida (full-text + vector, implementada en la Sesión 10), tuning de parámetros (`shared_buffers`, `ef_search`, ...).

---

## Sesión 10 — Búsqueda híbrida + reranking

`POST /embeddings/search` gana dos toggles independientes, invocables sin tocar código:

```json
{"query": "...", "k": 5, "search_mode": "vector" | "hybrid", "rerank": false | true}
```

- **`search_mode=hybrid`**: fusiona el ranking vectorial (Sesión 08) con una búsqueda léxica sobre una columna `tsvector` generada (`chunks.content_tsv`, migración `0002`, índice GIN, configuración `english` — el corpus de `data/budgets_sample.json` está en inglés, no en español, así que se eligió el config de text search que coincide con el idioma real del contenido, no el de las transcripciones de cliente) mediante Reciprocal Rank Fusion (`app/generation/rag/retrieval/fusion.py`, constante de suavizado `k=60` configurable).
- **`rerank=true`**: patrón *recall-then-rerank* — recupera un candidate pool amplio (`top-50`), lo reordena con el cross-encoder (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, wrapper dado por el enunciado en `app/generation/rag/retrieval/reranker.py`, cacheado como singleton en `app/dependencies.py::get_reranker` para no recargar el modelo en cada petición) y corta a `k`.

Verifica antes de nada que el reranker carga:

```bash
uv run python -m app.generation.rag.retrieval.verify_reranker
# o: docker compose exec estimator python -m app.generation.rag.retrieval.verify_reranker
```

### Golden set y medición de las 4 configuraciones

```bash
uv run python scripts/golden_set_eval.py
```

5 consultas anotadas a mano contra el corpus real de 15 presupuestos, ejecutadas contra A (vectorial), B (híbrida), C (vectorial + rerank) y D (híbrida + rerank). Resultados completos, análisis y conclusión en [`app/generation/rag/retrieval/GOLDEN_SET_REPORT.md`](app/generation/rag/retrieval/GOLDEN_SET_REPORT.md) — resumen: las cuatro configuraciones empatan en precisión (0.92 de media) sobre este corpus de 62 chunks; el reranking multiplica la latencia por ~5-6× sin ganancia medible aquí.

---

## Sesión 11 — Citación verificable a nivel de línea + baseline RAGAS

`app/generation/rag/generator.py` genera una `Estimate` (línea a línea, vía OpenAI Responses API — `client.responses.parse`) sobre el contexto recuperado por el pipeline de la Sesión 10. Cada `EstimateLineItem` lleva `grounded: bool` y `sources: list[SourceReference]` (`chunk_id`, `document_id`, `evidence` verbatim) — no una citación global a nivel de estimación.

`app/generation/rag/citations.py::verify_citations` recorre cada línea y comprueba, contra el conjunto real de `chunk_id`s recuperados, que ninguna cita apunta a una fuente inventada (**dangling citation**) y que ninguna línea `grounded=false` carga horas o fuentes fantasma. Probado con una consulta real (todas las líneas fundamentadas), con una citación colgante inyectada a propósito (detectada), y con una consulta fuera del corpus (`grounded=false`, `hours=0`, sin inventar cifra). Detalle completo en [`app/generation/rag/SESSION_11_REPORT.md`](app/generation/rag/SESSION_11_REPORT.md).

### Evaluación RAGAS

```bash
uv run python scripts/ragas_eval.py
```

El golden set de la Sesión 10 (`scripts/golden_set_eval.py`) se extiende con un `ground_truth` por consulta. Las cuatro métricas de RAGAS (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`) para las 5 consultas + media están en el mismo informe — resumen: 0.79 / 0.48 / 0.85 / 0.90 de media; `answer_relevancy` es sorprendentemente bajo (probable artefacto de formato de la respuesta) y la consulta que exige cubrir dos presupuestos históricos a la vez es la más débil en `faithfulness` y `context_recall`.

---

## Sesión 12 — Agente construido a mano sobre la Responses API

`app/generation/agentic/` implementa un bucle agéntico manual (sin framework) sobre `client.responses.create` (`gpt-5`, `reasoning.effort="medium"`): el propio código recorre `response.output` buscando `function_call`, ejecuta la tool, devuelve un `function_call_output` con el mismo `call_id`, y vuelve a llamar encadenando con `previous_response_id` — nada de dejar que la API encadene las llamadas por su cuenta, porque eso escondería la traza.

Dos tools (`app/generation/agentic/tools.py`), ambas envolviendo infraestructura ya existente:
- **`search_budgets`** — envuelve el retriever híbrido+reranking de las Sesiones 09-10 (`app.generation.rag.retrieval.pipeline.retrieve`), no lo reimplementa.
- **`calculate_estimate`** — función determinista de Python (mediana + 15% de contingencia), sin llamada al LLM; un componente sin precedentes históricos se marca `unbudgeted` en vez de inventarle una cifra.

```bash
uv run python -c "
import asyncio
from app.db.session import get_sessionmaker
from app.generation.agentic.agent import run_agent

async def main():
    transcript = open('exercises/session-12/sample_transcript_complex.txt', encoding='utf-8').read()
    async with get_sessionmaker()() as session:
        result = await run_agent(session, transcript=transcript, model='gpt-5', reasoning_effort='medium')
        print(result.render_trace())
        print(result.final_text)

asyncio.run(main())
"
```

Traza real completa (`sample_transcript_complex.txt`, `gpt-5`) en [`exercises/session-12/agent_trace_complex.txt`](exercises/session-12/agent_trace_complex.txt): identifica los 4 componentes del proyecto, lanza 4 llamadas a `search_budgets` **en paralelo dentro de una misma iteración** (decisión propia del modelo), llama a `calculate_estimate` una vez con los 4 y termina en 2 iteraciones. Análisis, el bug real encontrado (reranker recargado por cada llamada — mismo problema que en la Sesión 10, arreglado igual) y un hallazgo honesto sobre variabilidad entre ejecuciones en [`app/generation/agentic/SESSION_12_REPORT.md`](app/generation/agentic/SESSION_12_REPORT.md).

---

## Sesión 13 — El flujo de estimación como grafo de LangGraph

`app/generation/graph/` reexpresa el flujo como un `StateGraph` explícito de cinco nodos (`extract_requirements → classify_components → search_budgets → generate_estimate → validate_and_consolidate`), secuencial, con estado tipado (`EstimationState`, con `budget_matches`/`errors` como campos acumuladores `operator.add`) y persistencia real en el mismo Postgres del proyecto vía `AsyncPostgresSaver` (crea sus propias tablas `checkpoints`/`checkpoint_writes`/`checkpoint_blobs`, conviven con `documents`/`chunks` de pgvector sin tocarlas). Incluye el Nivel 3 opcional: una arista condicional real (no solo un string de `status`) separa el final en `finalize_validated`/`finalize_needs_review`.

Nuevo endpoint, mismo contrato de siempre:

```bash
curl -X POST http://localhost:8000/graph/estimate \
  -H "Content-Type: application/json" \
  -d '{"transcript": "..."}'
# -> {"estimate": {...}, "status": "validated" | "needs_review", "thread_id": "..."}
```

Instrumentado con Logfire (`instrument_fastapi` + `instrument_asyncpg` + `instrument_httpx`, esto último captura las llamadas a la Responses API) — un span por nodo, funciona sin cuenta de Logfire (`send_to_logfire="if-token-present"`, los spans se ven igual por consola). Traza real completa sobre `sample_transcript_complex.txt` en [`exercises/session-13/graph_trace_complex.txt`](exercises/session-13/graph_trace_complex.txt).

Dos hallazgos honestos documentados en [`app/generation/graph/SESSION_13_REPORT.md`](app/generation/graph/SESSION_13_REPORT.md): (1) el nodo `classify_components` (una sola llamada, sin la iteración que sí tenía el agente de la Sesión 12) sobre-segmentó el mismo proyecto en 6 componentes en vez de los 4 correctos; (2) `psycopg` async es incompatible con el `ProactorEventLoop` por defecto de Windows — arreglado haciendo la conexión del checkpointer perezosa (solo al primer uso real, no en el arranque de la app) para que no rompiera el resto de la suite de tests.

---

## Sesión 14 — Sistema multi-agente: supervisor, mínimo privilegio, intervención humana

`app/generation/graph/supervisor/` reorganiza el grafo lineal de la Sesión 13 en una topología en estrella: un `supervisor` que decide en runtime (`Command(goto=...)`, construido a mano — sin `create_supervisor`) qué especialista actúa a continuación, cuatro agentes con acceso a como mucho una tool cada uno (`requirements_extractor` ninguna, `budget_searcher` → `search_budgets`, `estimate_generator` → `calculate_estimate`, `coherence_validator` → `validate_estimate`), y una puerta de revisión humana (`interrupt()`) que pausa el grafo solo cuando la estimación no parece fiable.

```bash
# Arrancar una estimación
curl -X POST http://localhost:8000/supervisor/estimate \
  -H "Content-Type: application/json" -d '{"transcript": "..."}'
# -> {"thread_id": "...", "status": "awaiting_human_review", "pending_review": {"reasons": [...], ...}}

# La pausa persiste en el checkpoint (Postgres) — consultable sin reanudar
curl http://localhost:8000/supervisor/estimate/<thread_id>/state

# Reanudar con una decisión humana
curl -X POST http://localhost:8000/supervisor/estimate/<thread_id>/resume \
  -H "Content-Type: application/json" -d '{"decision": "approve", "note": "..."}'
# -> {"status": "validated", ...}
```

Tres señales de disparo de la pausa (basta una, todas deterministas — nunca la confianza que el propio LLM se autoinforma): confianza baja, dispersión alta entre las propias referencias históricas de un componente (`reference_spread_ratio`, nueva en `calculate_estimate`/`validate_estimate` — sin un rango externo con el que comparar, "fuera de rango" se define como "los precedentes se contradicen entre sí"), o ratio de componentes sin precedente por debajo del umbral. `guarded_dispatch` (Nivel 3) hace el mínimo privilegio exigible, no solo documental: comprueba la allowlist antes de ejecutar cualquier tool, y audita cada intento (permitido, denegado o fallido) como evento `structlog` + fila en `agent_contributions`.

Traza real completa (arranque → pausa → persistencia confirmada vía `GET /state` → reanudación → `validated`) sobre `sample_transcript_edge_case.txt`, ejecutada de verdad dentro de Docker, en [`exercises/session-14/`](exercises/session-14/). Dos bugs reales encontrados y arreglados — incluido el mismo bug del reranker singleton por tercera vez en el repo — documentados con honestidad en [`app/generation/graph/supervisor/SESSION_14_REPORT.md`](app/generation/graph/supervisor/SESSION_14_REPORT.md).

---

> Este proyecto forma parte del **Master en AI Engineering** y es la base sobre la que se construye en directo el resto de la Sesión 04 (output estructurado, guardrails, cache semántico), la Sesión 05 (compresión avanzada de memoria con anclas, tier dinámico, patrón Actor-Critic-Boss), la Sesión 07 (embedding pipeline, búsqueda semántica), la Sesión 08 (persistencia pgvector), la Sesión 10 (búsqueda híbrida + reranking), la Sesión 11 (citación verificable por línea + evaluación RAGAS), la Sesión 12 (agente manual con tools de búsqueda y cálculo), la Sesión 13 (flujo como grafo de LangGraph con persistencia y observabilidad) y la Sesión 14 (supervisor/workers + intervención humana; patrón de competición, hardening de sandboxing y testing HITL con más edge cases quedan para la Sesión 14 en directo).
