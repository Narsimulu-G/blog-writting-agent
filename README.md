# Blog Writing Agent

An AI-powered technical blog writing agent built with **LangGraph**, **Google Gemini**, **Tavily Search**, and **Streamlit**. Given a topic and an `as_of` date, the agent automatically decides whether live web research is needed, plans a structured multi-section outline, writes all sections in parallel using fan-out workers, plans technical diagrams, generates high-resolution (`1800px`) PNG visuals, and exports a complete Markdown post with embedded images.

---

## Key Features

- **Adaptive Routing (`closed_book`, `hybrid`, `open_book`):** Automatically classifies topics as evergreen concepts, evergreen + recent examples, or volatile news roundups with date-window filtering.
- **Grounded Web Research (Tavily):** Queries Tavily Search, synthesizes deduplicated `EvidenceItem` records with normalized `YYYY-MM-DD` dates, and enforces strict URL citation rules in `open_book` and citation-required sections.
- **Orchestrator–Worker Parallelism:** Uses LangGraph `Send` fan-out to generate every blog section concurrently while adhering to per-section word-count targets, bullet lists, and code requirements.
- **3-Tier Automated Diagram Generation:**
  1. **Gemini Image Generation (`gemini-2.5-flash-image`)** when image quota is available.
  2. **Mermaid-to-PNG Pipeline (`mermaid.ink` at `width=1800`, with `kroki.io` fallback)** using `gemini-3.5-flash-lite` to author and auto-repair Mermaid syntax.
  3. **Local Pillow Diagram Card Fallback** if offline or external renderers fail.
- **Interactive Streamlit UI:** Live node progress streaming, structured plan table, research evidence viewer, Markdown preview with local image rendering, image gallery, logs, and one-click `.md` / `.zip` bundle downloads.

---

## System Architecture

### End-to-End LangGraph Pipeline

```mermaid
flowchart LR
    START((START)) --> Router["router_node\nClassify mode & queries"]
    Router -->|needs_research=true| Research["research_node\nTavily search + EvidencePack\n+ recency filter"]
    Router -->|needs_research=false| Orchestrator["orchestrator_node\nGenerate Plan & Tasks"]
    Research --> Orchestrator
    Orchestrator -->|fanout via Send| W1["worker_node (Task 1)"]
    Orchestrator -->|fanout via Send| W2["worker_node (Task 2)"]
    Orchestrator -->|fanout via Send| WN["worker_node (Task N)"]
    W1 --> Reducer
    W2 --> Reducer
    WN --> Reducer

    subgraph Reducer["reducer_subgraph"]
        direction LR
        Merge["merge_content\nSort & assemble Markdown"] --> Decide["decide_images\nPlace [[IMAGE_k]] & specs"]
        Decide --> GenImg["generate_and_place_images\nGemini -> Mermaid PNG -> Pillow"]
    end

    Reducer --> END((END))
```

### Component Breakdown

#### 1. Backend (`bwa_backend.py`)
The backend compiles a LangGraph `StateGraph(State)` exported as `app`, powered by `ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")`:

- **State & Pydantic Schemas:**
  - `RouterDecision`: `needs_research`, `mode` (`closed_book` | `hybrid` | `open_book`), `reason`, `queries`, `max_results_per_query`.
  - `EvidenceItem` / `EvidencePack`: `title`, `url`, `published_at`, `snippet`, `source`.
  - `Task`: `id`, `title`, `goal`, `bullets` (3–6 items), `target_words` (120–550), `tags`, `requires_research`, `requires_citations`, `requires_code`.
  - `Plan`: `blog_title`, `audience`, `tone`, `blog_kind` (`explainer` | `tutorial` | `news_roundup` | `comparison` | `system_design`), `constraints`, `tasks`.
  - `ImageSpec` / `GlobalImagePlan`: `placeholder` (`[[IMAGE_1]]`..`[[IMAGE_3]]`), `filename`, `alt`, `caption`, `prompt`, `size`, `quality`, and `md_with_placeholders`.
  - `State`: Tracks `topic`, routing/research fields, `as_of`, `recency_days`, `sections` (accumulated via `operator.add`), reducer intermediates, and `final`.

- **Graph Nodes:**
  1. **`router_node` & `route_next`:** Classifies the topic and sets the recency window:
     - `closed_book` (`needs_research=False`, `recency_days=3650`): Evergreen fundamentals.
     - `hybrid` (`needs_research=True`, `recency_days=45`): Evergreen concepts needing current tools/models.
     - `open_book` (`needs_research=True`, `recency_days=7`): Weekly/latest news roundups.
  2. **`research_node`:** Executes up to 10 Tavily queries (`max_results=6` each) via `_tavily_search`, extracts and deduplicates `EvidenceItem`s by URL, and filters out stale sources in `open_book` mode using `as_of - timedelta(days=recency_days)`.
  3. **`orchestrator_node`:** Produces a 5–9 section `Plan`. Forces `blog_kind="news_roundup"` when `mode == "open_book"`.
  4. **`fanout` & `worker_node`:** Dispatches each `Task` concurrently via `Send("worker", ...)`. Each worker writes one Markdown section (`## <Section Title>`) covering all bullets in order, respecting citation grounding and code constraints, and normalizes block-list responses via `_response_to_text`.
  5. **`reducer_subgraph`:**
     - `merge_content`: Sorts worker outputs by `task.id` and builds `# <blog_title>` + body (`merged_md`).
     - `decide_images`: Selects up to 3 high-signal technical diagrams and inserts `[[IMAGE_k]]` placeholders.
     - `generate_and_place_images`: Sanitizes filenames (`images/<slug>.png`), runs `_generate_image_bytes` (Gemini image → Mermaid PNG at `width=1800` → Pillow card fallback), replaces placeholders with Markdown image + italic caption, and writes `<safe_slug(blog_title)>.md`.

#### 2. Frontend (`bwa_frontend.py`)
A Streamlit interface wrapping `bwa_backend.app`:

- **Sidebar:** Topic input, `As-of date` picker, **Generate Blog** button, and a **Past blogs** radio loader (reads `*.md` files in the working directory excluding `README.md`, `LICENSE.md`, etc.).
- **Single-Run Streaming (`try_stream`):** Streams `stream_mode=["updates", "values"]` so live node transitions and progress metrics update during execution while running the graph only once.
- **Five Output Tabs:**
  - **Plan:** Displays metadata and a sortable `pandas` table of planned tasks + raw JSON expander.
  - **Evidence:** Tabular view of retrieved research URLs, sources, and publication dates.
  - **Markdown Preview:** Custom parser (`render_markdown_with_local_images`) that renders local `images/*.png` files inline with captions, plus **Download Markdown** and **Download Bundle (MD + images)** (`.zip`).
  - **Images:** Displays the image plan JSON, all generated PNGs, and an **Images ZIP** download button.
  - **Logs:** Displays truncated stream event logs from the run.

---

## Project Structure

```text
blog-writing-agent/
├── bwa_backend.py       # LangGraph pipeline, schemas, research, workers, and diagram renderer
├── bwa_frontend.py      # Streamlit web UI with streaming progress and export bundles
├── requirements.txt     # Python dependencies
├── .env.example         # Template for required environment variables
├── .gitignore           # Excludes venv/, .env, __pycache__/, and IDE files
└── README.md            # Project documentation and architecture
```

*(Running the app creates generated blog `.md` files in the root folder and diagram PNGs inside `images/`.)*

---

## Setup & Installation

### 1. Create and Activate a Virtual Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
*(On macOS/Linux: `source venv/bin/activate`)*

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and add your API keys:

```env
GOOGLE_API_KEY=your_google_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

- `GOOGLE_API_KEY` is required for Gemini text generation (`gemini-3.5-flash-lite`) and optional native image generation (`gemini-2.5-flash-image`).
- `TAVILY_API_KEY` is required for `hybrid` and `open_book` web research modes (if omitted, the pipeline safely skips search and falls back to empty evidence).

---

## Running the Project

### Run the Streamlit App

```powershell
.\venv\Scripts\streamlit.exe run bwa_frontend.py
```

Open `http://localhost:8501` in your browser, enter a topic (e.g., `"Self Attention in Transformer Architecture"` or `"Latest AI Agent Frameworks in 2026"`), pick an `As-of date`, and click **Generate Blog**.

### Run the Backend Directly (CLI)

```powershell
.\venv\Scripts\python.exe -c "from datetime import date; from bwa_backend import app; out = app.invoke({'topic':'Self Attention in Transformer Architecture','mode':'','needs_research':False,'queries':[],'evidence':[],'plan':None,'as_of':date.today().isoformat(),'recency_days':7,'sections':[],'merged_md':'','md_with_placeholders':'','image_specs':[],'final':''}); print(out['plan'].blog_title)"
```

