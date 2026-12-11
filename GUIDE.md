# Google ADK RAG Agent — Build & Deploy Guide

A step-by-step guide to building a multi-agent RAG system using Google's Agent Development Kit (ADK) with Vertex AI, and deploying it to Cloud Run.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Prerequisites](#prerequisites)
3. [Google Cloud Setup](#google-cloud-setup)
4. [Project Structure](#project-structure)
5. [Create the Project from Scratch](#create-the-project-from-scratch)
6. [Set Up the Vertex AI RAG Corpus](#set-up-the-vertex-ai-rag-corpus)
7. [Environment Variables](#environment-variables)
8. [Run Locally](#run-locally)
9. [Deploy to Cloud Run](#deploy-to-cloud-run)
10. [Verify the Deployment](#verify-the-deployment)
11. [Troubleshooting](#troubleshooting)

---

## Architecture Overview

```
User
  │
  ▼
root_agent  (gemini-2.5-flash)
  ├── uday_raj_rag_search   — queries a Vertex AI RAG corpus
  └── email_service_agent   — sends emails via Resend API
```

- **Google ADK** (`google-adk`) — framework for building multi-agent systems
- **Vertex AI RAG** — managed retrieval-augmented generation (vector store + retrieval)
- **Resend** — email sending API (optional, for the email sub-agent)
- **Cloud Run** — serverless deployment target

---

## Prerequisites

### Tools to Install

```bash
# 1. Python 3.11+ (3.12 recommended)
python3 --version

# 2. Google Cloud CLI
# Install: https://cloud.google.com/sdk/docs/install
curl -sSL https://sdk.cloud.google.com | bash
exec -l $SHELL
gcloud --version

# 3. Google ADK CLI (comes with the pip package)
pip install google-adk
adk --version
```

### Accounts & Access

- A Google Cloud account with billing enabled
- A GCP project with these APIs enabled (see next section)
- (Optional) A Resend account if you want the email sub-agent — https://resend.com

---

## Google Cloud Setup

### 1. Create or Select a GCP Project

```bash
# Create a new project (or use an existing one)
gcloud projects create YOUR_PROJECT_ID --name="RAG Agent"

# Set it as the active project
gcloud config set project YOUR_PROJECT_ID
```

### 2. Enable Required APIs

```bash
gcloud services enable \
  aiplatform.googleapis.com \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  iam.googleapis.com
```

| API | Why |
|-----|-----|
| `aiplatform.googleapis.com` | Vertex AI (RAG corpus, embeddings, Gemini models) |
| `run.googleapis.com` | Cloud Run deployment |
| `cloudbuild.googleapis.com` | Building the container image |
| `artifactregistry.googleapis.com` | Storing the container image |
| `iam.googleapis.com` | Service account permissions |

### 3. Authenticate

```bash
# Login to gcloud
gcloud auth login

# Set application default credentials (for local dev)
gcloud auth application-default login

# Set project and region
gcloud config set project YOUR_PROJECT_ID
gcloud config set run/region us-central1
```

### 4. (Optional) Create a Service Account for Cloud Run

```bash
# Create service account
gcloud iam service-accounts create rag-agent-sa \
  --display-name="RAG Agent Service Account"

# Grant Vertex AI access
gcloud projects add-iam-policy-binding YOUR_PROJECT_ID \
  --member="serviceAccount:rag-agent-sa@YOUR_PROJECT_ID.iam.gserviceaccount.com" \
  --role="roles/aiplatform.user"

# Grant permission to invoke the RAG corpus
gcloud projects add-iam-policy-binding YOUR_PROJECT_ID \
  --member="serviceAccount:rag-agent-sa@YOUR_PROJECT_ID.iam.gserviceaccount.com" \
  --role="roles/aiplatform.serviceAgent"
```

---

## Project Structure

This is the folder layout ADK expects:

```
simple_rag_agent/                  # project root (agents_dir)
├── requirements.txt
├── .env                           # root-level env (optional)
└── multitool_agent/               # agent package (agent_name)
    ├── __init__.py                # must import agent module
    ├── agent.py                   # must export `root_agent`
    ├── config.py                  # shared config (env vars, constants)
    ├── .env                       # agent-level env vars
    └── sub_agents/
        ├── uday_raj_rag_search/
        │   └── agent.py           # RAG search sub-agent + tool
        └── email_service_agent/
            └── agent.py           # email sub-agent + tools
```

**Key ADK conventions:**
- The top-level directory is your `agents_dir`
- Each agent is a Python package (folder with `__init__.py`)
- The package must have an `agent.py` that exports a variable called `root_agent`
- `__init__.py` must import the agent module: `from . import agent`

---

## Create the Project from Scratch

### Step 1: Scaffold the project

```bash
mkdir simple_rag_agent && cd simple_rag_agent

# Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Create requirements.txt
cat > requirements.txt << 'EOF'
google-adk==1.4.1
python-dotenv==1.1.0
requests==2.32.4
EOF

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Create the agent package

```bash
mkdir -p multitool_agent/sub_agents/uday_raj_rag_search
mkdir -p multitool_agent/sub_agents/email_service_agent
```

### Step 3: `multitool_agent/__init__.py`

```python
from . import agent
```

This one-liner is **required** by ADK. It must import the `agent` module so ADK can find `root_agent`.

### Step 4: `multitool_agent/config.py`

```python
import os
from dotenv import load_dotenv

load_dotenv()

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION")

# RAG settings
DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 6
DEFAULT_DISTANCE_THRESHOLD = 0.6
DEFAULT_EMBEDDING_MODEL = "publishers/google/models/text-embedding-005"

# RAG Corpus — built from env vars
CORPUS_ID = os.environ.get("RAG_CORPUS_RESOURCE_NAME")
CORPUS_RESOURCE_NAME = (
    f"projects/{PROJECT_ID}/locations/{LOCATION}/ragCorpora/{CORPUS_ID}"
    if PROJECT_ID and LOCATION
    else None
)
```

### Step 5: `multitool_agent/sub_agents/uday_raj_rag_search/agent.py`

```python
import logging
from google.adk.tools.tool_context import ToolContext
from vertexai import rag
from google.adk.agents import Agent

from ...config import (
    DEFAULT_DISTANCE_THRESHOLD,
    DEFAULT_TOP_K,
    CORPUS_RESOURCE_NAME,
)


def rag_query(query: str, tool_context: ToolContext) -> dict:
    """Query the Vertex AI RAG corpus and return relevant chunks."""
    try:
        if not CORPUS_RESOURCE_NAME:
            return {
                "status": "error",
                "message": "Corpus resource name not configured.",
                "query": query,
            }

        rag_retrieval_config = rag.RagRetrievalConfig(
            top_k=DEFAULT_TOP_K,
            filter=rag.Filter(vector_distance_threshold=DEFAULT_DISTANCE_THRESHOLD),
        )

        response = rag.retrieval_query(
            rag_resources=[rag.RagResource(rag_corpus=CORPUS_RESOURCE_NAME)],
            text=query,
            rag_retrieval_config=rag_retrieval_config,
        )

        results = []
        if hasattr(response, "contexts") and response.contexts:
            for ctx_group in response.contexts.contexts:
                results.append({
                    "source_uri": getattr(ctx_group, "source_uri", ""),
                    "source_name": getattr(ctx_group, "source_display_name", ""),
                    "text": getattr(ctx_group, "text", ""),
                    "score": getattr(ctx_group, "score", 0.0),
                })

        if not results:
            return {
                "status": "warning",
                "message": f"No results found for: '{query}'",
                "query": query,
                "results": [],
                "results_count": 0,
            }

        return {
            "status": "success",
            "query": query,
            "results": results,
            "results_count": len(results),
        }

    except Exception as e:
        logging.error(f"Error querying corpus: {e}")
        return {"status": "error", "message": str(e), "query": query}


rag_search_agent = Agent(
    name="rag_search_agent",
    model="gemini-2.5-flash",
    description="Searches the RAG corpus and returns relevant information.",
    instruction="Your instruction here...",
    tools=[rag_query],
)
```

### Step 6: `multitool_agent/agent.py` (root agent)

```python
from google.adk.agents import Agent
from .sub_agents.uday_raj_rag_search.agent import rag_search_agent

root_agent = Agent(
    name="rag_agent",
    model="gemini-2.5-flash",
    description="Root agent that delegates to sub-agents.",
    instruction="Your root agent instruction here...",
    sub_agents=[rag_search_agent],
)
```

---

## Set Up the Vertex AI RAG Corpus

The RAG corpus is the vector store that holds your documents. You need to create it once, then upload files to it.

### Option A: Using the Python SDK (recommended)

```python
from vertexai import rag
import vertexai

PROJECT_ID = "your-project-id"
LOCATION = "us-central1"

vertexai.init(project=PROJECT_ID, location=LOCATION)

# 1. Create the corpus
embedding_model_config = rag.RagEmbeddingModelConfig(
    vertex_prediction_endpoint=rag.VertexPredictionEndpoint(
        publisher_model="publishers/google/models/text-embedding-005"
    )
)

corpus = rag.create_corpus(
    display_name="my-rag-corpus",
    description="Knowledge base for the agent",
    backend_config=rag.RagVectorDbConfig(
        rag_embedding_model_config=embedding_model_config,
    ),
)

print(f"Corpus created: {corpus.name}")
# Output: projects/PROJECT_ID/locations/LOCATION/ragCorpora/CORPUS_ID
# Save the CORPUS_ID (the last segment) — you'll need it for .env
```

### 2. Upload files to the corpus

```python
# Upload a single file
rag.upload_file(
    corpus_name=corpus.name,
    path="path/to/your/document.pdf",
    display_name="My Document",
    description="Description of the document",
)

# Or import from Google Cloud Storage
rag.import_files(
    corpus_name=corpus.name,
    paths=["gs://your-bucket/documents/"],
    chunk_size=512,
    chunk_overlap=150,
)
```

### 3. Verify the corpus

```python
# List all corpora
corpora = rag.list_corpora()
for c in corpora:
    print(f"  {c.name} — {c.display_name}")

# List files in a corpus
files = rag.list_files(corpus_name=corpus.name)
for f in files:
    print(f"  {f.display_name} — {f.name}")
```

### Option B: Using gcloud CLI

```bash
# List existing corpora
gcloud ai rag-corpora list --region=us-central1

# Create a new corpus (check latest gcloud docs for exact syntax)
gcloud ai rag-corpora create \
  --region=us-central1 \
  --display-name="my-rag-corpus"
```

---

## Environment Variables

### `multitool_agent/.env`

Create this file with your actual values:

```bash
GOOGLE_API_KEY=your-google-api-key
GOOGLE_GENAI_USE_VERTEXAI=TRUE
GOOGLE_CLOUD_PROJECT=your-gcp-project-id
GOOGLE_CLOUD_LOCATION=us-central1
RAG_CORPUS_RESOURCE_NAME=your-corpus-id

# Only if using the email sub-agent
RESEND_API_KEY=re_xxxxxxxx
```

| Variable | Description |
|----------|-------------|
| `GOOGLE_API_KEY` | Your Google API key (or use ADC instead) |
| `GOOGLE_GENAI_USE_VERTEXAI` | Set to `TRUE` to use Vertex AI backend for Gemini |
| `GOOGLE_CLOUD_PROJECT` | Your GCP project ID |
| `GOOGLE_CLOUD_LOCATION` | Region (e.g., `us-central1`) |
| `RAG_CORPUS_RESOURCE_NAME` | The corpus ID (last segment of the full resource name) |
| `RESEND_API_KEY` | Resend API key for sending emails |

### How the corpus resource name is built

In `config.py`, the full name is assembled as:
```
projects/{PROJECT_ID}/locations/{LOCATION}/ragCorpora/{CORPUS_ID}
```
So you only need to put the `CORPUS_ID` part in `RAG_CORPUS_RESOURCE_NAME`.

---

## Run Locally

### Option 1: ADK CLI with Web UI

```bash
# From the project root (parent of multitool_agent/)
cd simple_rag_agent

# Run with the built-in web UI
adk web .

# This starts a local server at http://localhost:8000
# Select "multitool_agent" from the dropdown in the UI
```

### Option 2: ADK CLI (terminal only)

```bash
# Run in terminal chat mode
adk run . multitool_agent
```

### Option 3: ADK API Server

```bash
# Start as an API server (no UI, just REST endpoints)
adk api_server .

# The agent will be available at:
# POST http://localhost:8000/run
```

### Quick Sanity Check

After starting, try asking:
- "Tell me about yourself" (tests RAG retrieval)
- "Send an email to test@example.com" (tests email agent)

---

## Deploy to Cloud Run

### Method 1: Using `adk deploy` (Recommended)

The ADK CLI has a built-in deployment command that handles everything — Dockerfile generation, container build, and Cloud Run deployment.

```bash
# From the project root
cd simple_rag_agent

# Deploy to Cloud Run
adk deploy cloud_run \
  --project=YOUR_PROJECT_ID \
  --region=us-central1 \
  --service_name=rag-agent \
  --app_name=multitool_agent \
  --with_ui
```

**Flags explained:**

| Flag | Description |
|------|-------------|
| `--project` | Your GCP project ID |
| `--region` | Cloud Run region |
| `--service_name` | Name for the Cloud Run service |
| `--app_name` | The agent package name (folder name) |
| `--with_ui` | Include the ADK web UI (remove for API-only) |

The command will:
1. Generate a `Dockerfile` in a temp directory
2. Build the container using Cloud Build
3. Deploy to Cloud Run
4. Output the service URL

### Method 2: Manual Deployment

If you need more control, do it step by step.

#### Step 1: Create a Dockerfile

Create `Dockerfile` in the project root:

```dockerfile
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8080

CMD ["adk", "api_server", "--port", "8080", "."]
```

If you want the web UI instead of just the API:

```dockerfile
CMD ["adk", "web", "--port", "8080", "."]
```

#### Step 2: Create `.dockerignore`

```
.venv/
.env
__pycache__/
.git/
*.pyc
```

#### Step 3: Build and push the container

```bash
# Set variables
export PROJECT_ID=your-project-id
export REGION=us-central1
export SERVICE_NAME=rag-agent
export IMAGE=gcr.io/$PROJECT_ID/$SERVICE_NAME

# Build using Cloud Build
gcloud builds submit --tag $IMAGE .

# Or build locally and push
docker build -t $IMAGE .
docker push $IMAGE
```

#### Step 4: Deploy to Cloud Run

```bash
gcloud run deploy $SERVICE_NAME \
  --image=$IMAGE \
  --region=$REGION \
  --platform=managed \
  --allow-unauthenticated \
  --port=8080 \
  --memory=1Gi \
  --cpu=1 \
  --min-instances=0 \
  --max-instances=3 \
  --set-env-vars="GOOGLE_GENAI_USE_VERTEXAI=TRUE,GOOGLE_CLOUD_PROJECT=$PROJECT_ID,GOOGLE_CLOUD_LOCATION=$REGION,RAG_CORPUS_RESOURCE_NAME=your-corpus-id" \
  --service-account=rag-agent-sa@$PROJECT_ID.iam.gserviceaccount.com
```

**Important:** For secrets like `RESEND_API_KEY`, use Secret Manager instead of plain env vars:

```bash
# Create the secret
echo -n "re_your_resend_key" | gcloud secrets create resend-api-key --data-file=-

# Grant the service account access
gcloud secrets add-iam-policy-binding resend-api-key \
  --member="serviceAccount:rag-agent-sa@$PROJECT_ID.iam.gserviceaccount.com" \
  --role="roles/secretmanager.secretAccessor"

# Deploy with the secret mounted as an env var
gcloud run deploy $SERVICE_NAME \
  --image=$IMAGE \
  --region=$REGION \
  --platform=managed \
  --allow-unauthenticated \
  --port=8080 \
  --memory=1Gi \
  --set-env-vars="GOOGLE_GENAI_USE_VERTEXAI=TRUE,GOOGLE_CLOUD_PROJECT=$PROJECT_ID,GOOGLE_CLOUD_LOCATION=$REGION,RAG_CORPUS_RESOURCE_NAME=your-corpus-id" \
  --set-secrets="RESEND_API_KEY=resend-api-key:latest" \
  --service-account=rag-agent-sa@$PROJECT_ID.iam.gserviceaccount.com
```

### Method 3: Deploy to Vertex AI Agent Engine

An alternative to Cloud Run — fully managed by Google:

```bash
adk deploy agent_engine \
  --project=YOUR_PROJECT_ID \
  --region=us-central1 \
  --staging_bucket=gs://your-staging-bucket \
  --app_name=multitool_agent
```

---

## Verify the Deployment

### Get the service URL

```bash
gcloud run services describe rag-agent --region=us-central1 --format='value(status.url)'
```

### Test with curl

```bash
SERVICE_URL=$(gcloud run services describe rag-agent --region=us-central1 --format='value(status.url)')

# If deployed with --with_ui, open in browser:
echo "Open: $SERVICE_URL"

# If deployed as API server, test the endpoint:
curl -X POST "$SERVICE_URL/run" \
  -H "Content-Type: application/json" \
  -d '{"app_name": "multitool_agent", "user_id": "test", "session_id": "test-session", "new_message": {"role": "user", "parts": [{"text": "Tell me about yourself"}]}}'
```

### Check logs

```bash
gcloud run services logs read rag-agent --region=us-central1 --limit=50
```

### Update the deployment

After making code changes:

```bash
# Rebuild and redeploy
gcloud builds submit --tag gcr.io/$PROJECT_ID/rag-agent .
gcloud run deploy rag-agent --image=gcr.io/$PROJECT_ID/rag-agent --region=us-central1
```

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `Corpus resource name not configured` | Check that `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, and `RAG_CORPUS_RESOURCE_NAME` are all set in `.env` or Cloud Run env vars |
| `Permission denied` on Vertex AI | Ensure the service account has `roles/aiplatform.user` |
| `ModuleNotFoundError: google.adk` | Run `pip install google-adk` or check `requirements.txt` |
| Cloud Run returns 503 | Check logs: `gcloud run services logs read rag-agent --region=us-central1` — likely a startup crash |
| `adk deploy` fails at build | Make sure Cloud Build API is enabled and you have sufficient IAM permissions |
| RAG returns empty results | Verify files are uploaded to the corpus: `rag.list_files(corpus_name=...)` |
| `.env` not loaded on Cloud Run | Cloud Run doesn't read `.env` files — pass env vars via `--set-env-vars` or `--set-secrets` |

---

## Quick Reference — Full Command Sequence

```bash
# -- One-time setup --
gcloud auth login
gcloud config set project YOUR_PROJECT_ID
gcloud services enable aiplatform.googleapis.com run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

# -- Project setup --
mkdir my_agent && cd my_agent
python3 -m venv .venv && source .venv/bin/activate
pip install google-adk python-dotenv requests

# -- Create agent structure --
mkdir -p multitool_agent/sub_agents/rag_search
# ... create __init__.py, agent.py, config.py, sub-agent agent.py ...

# -- Configure --
# Edit multitool_agent/.env with your values

# -- Run locally --
adk web .

# -- Deploy --
adk deploy cloud_run \
  --project=YOUR_PROJECT_ID \
  --region=us-central1 \
  --service_name=my-agent \
  --app_name=multitool_agent \
  --with_ui

# -- Check --
gcloud run services describe my-agent --region=us-central1 --format='value(status.url)'
```
