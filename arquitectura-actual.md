# Diagnóstico arquitectónico — Sesión 09 (pre-work)

> Estado del servicio IA al cierre de la Sesión 08, trace real sobre `02_ambiguous.txt`, cinco fallos observados y propuesta de evolución arquitectónica.

---

## 1. Diagrama de la arquitectura actual

```mermaid
flowchart TB
    subgraph Frontend["Frontend"]
        ST["Streamlit chat UI<br/>(streamlit_app.py)"]
        RW["Rails views<br/>(estimator-web)"]
    end

    subgraph Negocio["Backend de negocio — estimator-web (Rails)"]
        RC["EstimationsController /<br/>ChatSessionsController"]
        RPG[("Postgres — dominio Rails<br/>(usuarios, sesiones de chat, etc.)")]
        RC --> RPG
    end

    subgraph IA["Servicio IA — FastAPI (estimator/)"]

        subgraph Estimacion["Pipeline de estimación — Sesiones 02-06"]
            direction TB
            EP1["POST /api/v1/estimate<br/>POST /sessions<br/>POST /sessions/{id}/estimate"]
            SVC["services/estimation.py<br/>EstimationService"]
            SESS["sessions/<br/>ConversationHistory, ProjectMetadata,<br/>anchors + summarizer (compression/)"]
            GUARD["guardrails/<br/>input + output"]
            PROMPT["prompts/<br/>Jinja v1 (transaccional) / v2-v3 (conversacional)"]
            LLMW["services/llm_wrapper.py<br/>LiteLLM Router + Instructor"]
            SEMCACHE[("cache/semantic.py<br/>Redis + redisvl<br/>(cache de RESPUESTAS, no RAG)")]

            EP1 --> SVC
            SVC --> GUARD
            SVC --> SESS
            SVC --> PROMPT
            PROMPT --> LLMW
            SVC -.lookup / store.-> SEMCACHE
        end

        subgraph Embeddings["Embedding pipeline + búsqueda — Sesiones 07-08"]
            direction TB
            EP2["POST /embeddings/ingest<br/>POST /embeddings/search"]
            CHUNK["embedding_pipeline/chunker.py<br/>JSONStructuralChunker"]
            EMB["embedding_pipeline/embedder.py<br/>OpenAIEmbedder"]
            DBMOD["db/models.py<br/>Document, Chunk (SQLAlchemy async)"]
            PGV[("Postgres + pgvector<br/>documents, chunks, vector(1536)")]

            EP2 --> CHUNK
            CHUNK --> EMB
            EMB --> DBMOD
            DBMOD --> PGV
            EP2 -."search: embed(query) + ORDER BY cosine_distance".-> PGV
        end
    end

    OpenAILLM[("OpenAI / Anthropic<br/>(chat completions)")]
    OpenAIEmb[("OpenAI<br/>text-embedding-3-small")]

    ST --> EP1
    RW --> RC
    RC --> EP1
    LLMW --> OpenAILLM
    EMB --> OpenAIEmb

    style Embeddings fill:#fff3cd,stroke:#d39e00,stroke-width:2px
    style Estimacion fill:#d1e7dd,stroke:#0f5132,stroke-width:2px
```

**Lo que implica este diagrama, sin adornos:** hay dos subsistemas construidos y funcionando dentro del mismo servicio IA — el pipeline de estimación (verde) y el pipeline de embeddings/búsqueda (amarillo) — y **no hay ninguna flecha entre ellos**. `EstimationService` nunca llama a `embedding_pipeline` ni a `db/`; `POST /embeddings/search` nunca es invocado desde `POST /api/v1/estimate` ni desde `POST /sessions/{id}/estimate`. Son dos productos separados que comparten proceso y modelo de embeddings pero no comparten flujo de datos. Ahí es exactamente donde se corta el camino transcripción → estimación fundamentada en histórico.

---

## 2. Trace anotado de `02_ambiguous.txt`

Corpus persistido en Postgres al momento del trace: **15 documentos / 62 chunks** (el seed de `data/budgets_sample.json` de la Sesión 07-08), sectores finance/healthcare/e-commerce/industrial/education/logistics/retail/saas/media. Transcripción: Rubén Castaño, tienda gourmet física que quiere dar el salto online (tienda + fidelización por puntos + panel de control + pagos con tarjeta + email de confirmación de pedido), 2854 caracteres.

### Paso 1 — Embeber la transcripción completa

No existe un endpoint HTTP que devuelva un vector crudo (`/embeddings/ingest` persiste, `/embeddings/search` embebe internamente y no expone el vector) — el enunciado permite usar el módulo directamente, así que se invoca `OpenAIEmbedder.embed_one()`:

```bash
uv run python -c "
import math
from app.embedding_pipeline.embedder import OpenAIEmbedder

transcript = open('../examples/transcripts/02_ambiguous.txt', encoding='utf-8').read()
embedder = OpenAIEmbedder()
vec = embedder.embed_one(transcript)
norm = math.sqrt(sum(x*x for x in vec))
print('dimensionality:', len(vec))
print('first component:', vec[0])
print('last component:', vec[-1])
print('norm:', norm)
print('transcript_chars:', len(transcript))
"
```

Salida real:

```
dimensionality: 1536
first component: 0.00623321533203125
last component: 0.019012451171875
norm: 0.9996907476252158
transcript_chars: 2854
```

**Comentario:** el vector tiene la dimensionalidad esperada (1536, `text-embedding-3-small`) y norma ≈ 1 (embeddings de OpenAI vienen normalizados, como ya sabíamos de la Sesión 07). Pero este único vector de 1536 números tiene que representar *toda* la conversación a la vez: la tienda física desde 1992, el deseo de vender online, el programa de fidelización, el panel de control, el pago con tarjeta, el comentario sobre el primo en Francia y la frase final de "decidme un número". Es una media semántica de temas bastante dispares — intuyo que eso va a diluir la señal antes de comparar contra chunks que describen un componente técnico concreto.

### Paso 2 — Búsqueda semántica (top-5)

El endpoint de búsqueda de la Sesión 08 embebe la query internamente, así que se le pasa la transcripción completa como `query` (no hay otra forma de invocarlo con S08 tal como quedó implementado):

```bash
curl -s -X POST http://localhost:8123/embeddings/search \
  -H "Content-Type: application/json" \
  -d '{"query": "<contenido completo de 02_ambiguous.txt>", "k": 5}'
```

Respuesta cruda (campos relevantes, contenido de cada chunk resumido a la primera línea de la descripción):

```json
{
  "search_time_ms": 315,
  "results": [
    {"chunk_id": 44, "document_id": 11, "distance": 0.6154,
     "metadata": {"budget_id": "BUD-2023-007", "client_sector": "saas"},
     "content": "[Project: HR management platform with payroll integration, time tracking, and employee self-service portal] ... Component: Time and attendance tracking ... clock-in/clock-out system compliant with Spanish RD-Ley 8/2019 ..."},
    {"chunk_id": 11, "document_id": 3, "distance": 0.6192,
     "metadata": {"budget_id": "BUD-2023-003", "client_sector": "e-commerce"},
     "content": "[Project: Multi-vendor e-commerce marketplace with real-time inventory and dynamic pricing engine] ... Component: Full-text product search with faceted filters ..."},
    {"chunk_id": 10, "document_id": 3, "distance": 0.6229,
     "metadata": {"budget_id": "BUD-2023-003", "client_sector": "e-commerce"},
     "content": "... Component: Shopping cart and checkout flow ... Stripe, Redsys ..."},
    {"chunk_id": 13, "document_id": 3, "distance": 0.6293,
     "metadata": {"budget_id": "BUD-2023-003", "client_sector": "e-commerce"},
     "content": "... Component: React storefront ... Next.js, SEO, PWA ..."},
    {"chunk_id": 12, "document_id": 3, "distance": 0.6333,
     "metadata": {"budget_id": "BUD-2023-003", "client_sector": "e-commerce"},
     "content": "... Component: Dynamic pricing and promotions engine ..."}
  ]
}
```

Distancias en crudo: `[0.6154, 0.6192, 0.6229, 0.6293, 0.6333]`.

### Paso 3 — Lectura de los chunks devueltos

1. **`chunk_id=44` (BUD-2023-007, sector SaaS, "Time and attendance tracking")** — **no relevante**. Es un sistema de fichaje horario para cumplimiento del RD-Ley 8/2019, de una plataforma de RRHH. No tiene relación con una tienda online de gourmet. Es, sin embargo, el resultado con **menor** distancia (el "mejor" según el sistema).
2. **`chunk_id=11` (BUD-2023-003, e-commerce, "Full-text product search")** — **relevante**. Marketplace de e-commerce con catálogo y búsqueda — exactamente el tipo de componente que Rubén necesitaría para "que la gente entre, vea los productos y compre".
3. **`chunk_id=10` (BUD-2023-003, e-commerce, "Shopping cart and checkout flow")** — **muy relevante**. Menciona pago (Stripe, Redsys) — se conecta directamente con "que la gente pueda pagar con tarjeta, claro. Eso es fundamental".
4. **`chunk_id=13` (BUD-2023-003, e-commerce, "React storefront")** — **relevante**. Es la tienda online en sí (frontend de venta).
5. **`chunk_id=12` (BUD-2023-003, e-commerce, "Dynamic pricing and promotions engine")** — **parcialmente relevante**. No es fidelización por puntos, pero está en el vecindario de "promociones/descuentos", que Rubén rozó al hablar del club de puntos.

**Honestamente:** los 4 chunks de e-commerce (posiciones 2-5) son un conjunto razonable de referencia para esta transcripción. El problema es el **orden**: el chunk *menos* relevante de los cinco (fichaje horario de RRHH) queda primero, y los 4 relevantes — todos del mismo presupuesto histórico — quedan por detrás, apretados en un rango de distancia de solo 0.018 puntos. Ningún chunk de "panel de control/dashboard", "programa de fidelización" o "email transaccional" aparece en el top-5, pese a que Rubén los pide explícitamente — probablemente porque ese vocabulario está diluido entre las digresiones de la transcripción (el cuaderno, la sobrina, el primo de Francia) y no domina el vector resultante.

---

## 3. Diagnóstico: cinco fallos identificados

### Fallo 1 — Las distancias se comprimen y no discriminan

- **Problema observado:** en el trace, los 5 resultados devueltos abarcan un rango de distancia coseno de solo 0.0179 (0.6154 a 0.6333) — no hay un salto claro entre "buen match" y "match mediocre". El sistema no puede usar la distancia por sí sola para decidir cuántos chunks son realmente útiles.
- **Causa probable:** se está comparando un vector que resume ~2.850 caracteres de conversación heterogénea contra vectores de chunks de ~300-400 caracteres centrados en un único componente técnico. El desajuste de granularidad (transcripción completa vs. chunk individual) diluye la señal específica del vector de consulta.
- **Propuesta de solución:** generar la consulta de búsqueda a un grano comparable al de los chunks (una frase o un conjunto corto de necesidades), no la transcripción íntegra.

### Fallo 2 — El resultado con menor distancia no es el más relevante

- **Problema observado:** el chunk mejor puntuado (`chunk_id=44`, fichaje horario de RRHH) es irrelevante para el caso de Rubén, mientras que los 4 chunks de un marketplace de e-commerce — mucho más pertinentes — quedan detrás en el ranking.
- **Causa probable:** al embeber la transcripción completa como un único vector, temas tangenciales de la conversación (cumplimiento normativo implícito en "que el pago sea seguro", el tono administrativo de "llevar el día a día") pueden pesar tanto en el vector final como la necesidad central (montar una tienda online), acercándolo por casualidad a un chunk de un dominio distinto.
- **Propuesta de solución:** la misma que el Fallo 1 — destilar la intención del cliente antes de embeber — reduciría la superficie de temas irrelevantes que compiten por peso en el vector.

### Fallo 3 — No existe conexión entre el pipeline de estimación y el de búsqueda semántica

- **Problema observado:** como muestra el diagrama de la sección 1, `POST /api/v1/estimate` y `POST /sessions/{id}/estimate` nunca llaman a `embedding_pipeline` ni consultan Postgres/pgvector. Generar una estimación hoy no usa el histórico de presupuestos para nada, pese a ser el objetivo del proyecto desde el día 1.
- **Causa probable:** ambos pipelines se construyeron en sesiones distintas (02-06 y 07-08) como features independientes, cada uno con su propio criterio de "hecho" — nunca hubo un paso explícito de integración.
- **Propuesta de solución:** un módulo intermedio que, dentro del flujo de estimación, invoque la búsqueda existente y pase sus resultados al render del prompt (ver sección 4).

### Fallo 4 — El top-5 está dominado por un único documento histórico

- **Problema observado:** 4 de los 5 chunks devueltos pertenecen al mismo presupuesto (`BUD-2023-003`). Si esos chunks alimentaran un prompt de generación, la referencia histórica real sería "un solo proyecto", no una síntesis de varios precedentes.
- **Causa probable:** con un corpus de solo 15 documentos / 62 chunks, es esperable que un dominio (e-commerce) tenga varios componentes muy cercanos entre sí en el espacio vectorial; no hay ningún mecanismo que limite cuántos chunks del mismo documento pueden aparecer juntos en el top-k.
- **Propuesta de solución:** una regla de diversidad en la etapa de recuperación (tope de N chunks por `document_id`) — aunque antes de invertir en esto habría que confirmar si el problema persiste con un corpus más grande, porque hoy podría ser simplemente reflejo del tamaño del dataset de prueba.

### Fallo 5 — No hay ninguna etapa que extraiga la intención del cliente antes de buscar

- **Problema observado:** la transcripción mezcla necesidades reales (tienda online, puntos de fidelización, panel de control, pago con tarjeta, email de confirmación) con digresiones sin valor de producto (la anécdota de la sobrina, el primo en Francia, "no quiero marearos", "yo de presupuestos ni idea") en proporciones similares de texto. Ninguna de esas necesidades concretas aparece explícitamente como concepto dominante en los resultados (ni "panel de control", ni "programa de fidelización", ni "confirmación por email" aparecen en el top-5).
- **Causa probable:** el sistema no tiene ninguna etapa de comprensión/resumen entre "transcripción cruda" y "vector de búsqueda" — es un paso directo. Y es la misma causa raíz de los Fallos 1 y 2, así que merece su propia entrada porque la solución es una pieza arquitectónica concreta, no solo un efecto secundario.
- **Propuesta de solución:** una etapa de destilación de intención reutilizando el patrón ya construido en la Sesión 05 (`sessions/metadata_extractor.py`, que ya hace una segunda llamada al LLM para extraer hechos estructurados de una conversación) — extendida para producir, además del `ProjectMetadata`, un resumen corto en lenguaje natural apto para embeber.

### Otros

- La búsqueda tardó 315 ms con sequential scan sobre solo 62 chunks — no es un problema hoy, pero es la misma limitación ya documentada y aceptada deliberadamente en la Sesión 08 (sin índice vectorial todavía).
- El corpus de 15 presupuestos no tiene ningún componente de "programa de fidelización/loyalty" ni de "panel de control/dashboard administrativo" — dos de las cinco necesidades de Rubén. Ningún cambio de arquitectura arregla una laguna de contenido en el corpus; es una limitación de datos, no de diseño.

---

## 4. Propuesta de evolución arquitectónica

```mermaid
flowchart TB
    subgraph IA["Servicio IA — con el flujo transcripción → estimación cerrado"]
        EP1["POST /api/v1/estimate<br/>POST /sessions/{id}/estimate"]
        SVC["services/estimation.py"]

        QDIST["🆕 Query Distiller<br/>extiende sessions/metadata_extractor.py:<br/>transcripción cruda → resumen de intención<br/>(2-4 frases, mismo grano que un chunk)"]
        RAGASM["🆕 RAG Context Assembler<br/>llama a la búsqueda YA EXISTENTE<br/>con la consulta destilada, no la transcripción cruda;<br/>arma el bloque de contexto recuperado"]

        EMB["embedding_pipeline/embedder.py<br/>(ya existe)"]
        PGV[("Postgres + pgvector<br/>(ya existe)")]

        PROMPT["prompts/ Jinja<br/>🆕 bloque &lt;retrieved_context&gt;<br/>poblado con los chunks recuperados"]
        LLMW["services/llm_wrapper.py<br/>(ya existe)"]

        EP1 --> SVC
        SVC --> QDIST
        QDIST --> RAGASM
        RAGASM --> EMB
        EMB --> PGV
        RAGASM --> PROMPT
        PROMPT --> LLMW
    end

    style QDIST fill:#f8d7da,stroke:#842029,stroke-width:2px
    style RAGASM fill:#f8d7da,stroke:#842029,stroke-width:2px
    style PROMPT fill:#fff3cd,stroke:#d39e00,stroke-width:2px
```

**Nuevo respecto a la sección 1:** el *Query Distiller* y el *RAG Context Assembler* son cajas completamente nuevas; el bloque `<retrieved_context>` es una extensión del template Jinja existente (no un módulo nuevo). Todo lo demás — `embedder.py`, la búsqueda por `cosine_distance`, Postgres/pgvector, `llm_wrapper.py` — ya existe y se reutiliza tal cual.

El *Query Distiller* recibe la transcripción cruda (o el turno actual + `ProjectMetadata` de la sesión) y produce un resumen corto de la intención del cliente — el mismo tipo de dato que hoy produce `metadata_extractor.py`, solo que en lenguaje natural apto para embeber en vez de campos estructurados. Ese resumen, no la transcripción, es lo que fluye al *RAG Context Assembler*, que lo pasa al embedder y a la búsqueda ya construidos, y devuelve los chunks recuperados formateados como el nuevo bloque `<retrieved_context>` que se inyecta en el prompt junto al resto de bloques existentes (`<project_metadata>`, ejemplos, reglas). La pieza más crítica — la que atacaría primero si solo pudiera construir una — es el *Query Distiller*: el trace de la sección 2 muestra que el problema no es "la búsqueda no funciona" (con una query bien formada, sí discrimina, como en el Sanity Check de la Sesión 07), sino que la entrada a la búsqueda hoy es la transcripción cruda. Sin arreglar eso primero, cualquier `RAG Context Assembler` o bloque de prompt que se construya encima seguirá recuperando el chunk de fichaje horario en primer lugar.
