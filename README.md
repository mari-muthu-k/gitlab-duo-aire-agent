# AIRE — AI Repo Agent

> **Catch AI risks before they merge.**

AIRE is a GitLab-native, multi-agent AI governance system built on the **GitLab Duo Agent Platform** and **Google Cloud Platform**. It secures and governs AI repositories across the entire DevSecOps lifecycle. From the moment a dataset is referenced in an issue, to the final deployment gate in CI/CD — without requiring any external dashboard or SaaS dependency.



## Table of Contents

- [Inspiration](#inspiration)
- [What it Does](#what-it-does)
- [Architecture](#architecture)
- [Agents](#agents)
  - [DataTrust Agent](#1-datatrust-agent)
  - [AI Governor Agent](#2-ai-governor-agent)
  - [Security Scanner Agent](#3-security-scanner-agent)
  - [Prompt Analyser Agent](#4-prompt-analyser-agent)
- [Flows](#flows)
  - [AIRE Risk Analyser Flow](#aire-risk-analyser-flow)
  - [AIRE Report Generator Flow](#aire-report-generator-flow)
- [Risk Scoring Model](#risk-scoring-model)
- [Tech Stack](#tech-stack)
- [Prerequisites](#prerequisites)
- [Deployment Instructions](#deployment-instructions)
  - [1. GCP Setup](#1-gcp-setup)
  - [2. Vertex AI Search Setup](#2-vertex-ai-search-setup)
  - [3. MCP Server Deployment](#3-mcp-server-deployment)
  - [4. GitLab Configuration](#4-gitlab-configuration)
  - [5. Agent & Flow Registration](#5-agent--flow-registration)
- [Example Workflow](#example-workflow)
- [Configuration Reference](#configuration-reference)
- [What's Next](#whats-next)
- [Team](#team)



## Inspiration

AI repositories introduce risks that traditional DevSecOps tools were never designed to catch — unsafe model loading, PII-laden datasets, prompt injection vulnerabilities, missing model documentation, and silent performance regressions. Organizations ship AI features every day without any automated check on whether those features are safe, compliant, or reproducible.

We wanted to fix that without asking developers to leave GitLab. AIRE embeds governance directly into the workflow, issues, merge requests, and pipelines — so that every AI change is reviewed, scored, and acted upon automatically.

---

## What it Does

AIRE deploys four specialized agents that cover every layer of AI risk:

| Agent | Trigger | What it catches |
|---|---|---|
| **DataTrust** | MR opened / updated | Dataset origin, PII, GDPR/HIPAA/CCPA violations, commercial usage |
| **AI Governor** | MR opened / updated | Model documentation, license compliance, dependency risks |
| **Security Scanner** | MR opened / updated | Unsafe model loading, hardcoded keys, prompt injection, MLOps pipeline risks |
| **Prompt Analyser** | MR with prompt changes | Injection risk, toxicity, hallucination probability, token waste |

Two GitLab Flows orchestrate the agents, aggregate scores, make a risk decision, and take automated action — commenting, labeling, blocking, creating issues, and committing compliance reports back to the source branch.

---

## Architecture

## Agents

### 1. DataTrust Agent

**Platform:** External agent via LangChain + Vertex AI (Gemini), hosted on GCP Compute  
**Communication:** MCP request/response with GitLab  
**Trigger:** MR opened or updated

**What it does:**
- Validates datasource credibility and flags unknown origins
- Evaluates data quality and metadata completeness
- Runs GDPR, HIPAA, and CCPA compliance verification via RAG
- Checks commercial usage rights via dedicated RAG retriever
- Merges context across all retrievers for a final credibility score

**RAG Sources:**
- Datasource origin / lineage index (Vertex AI Vector Search)
- Compliance knowledge base — GDPR, HIPAA, CCPA (Vertex AI Vector Search)
- Commercial usage dataset (Vertex AI Vector Search)

<img width="7125" height="100%" alt="AIRE Architecture diagram" src="https://gitlab.com/gitlab-ai-hackathon/participants/34852787/-/raw/main/assets/Data_trust_agent.png">

---

### 2. AI Governor Agent

**Platform:** External agent via LangChain + Vertex AI (Gemini), hosted on GCP Compute  
**Communication:** MCP request/response with GitLab  
**Trigger:** MR opened or updated

**What it does:**
- Parses model metadata from changed files
- Evaluates documentation completeness
- Analyses license details — general, dependency, and intended use
- Verifies compliance with dependency licenses via RAG
- Checks commercial usage restrictions
- Emits observability traces to Cloud Logging

**RAG Sources:**
- Dependency license index (Vertex AI Vector Search)
- Commercial usage dataset (Vertex AI Vector Search)

<img width="7125" height="100%" alt="AIRE Architecture diagram" src="https://gitlab.com/gitlab-ai-hackathon/participants/34852787/-/raw/main/assets/Ai_governor_agent.png">

---

### 3. Security Scanner Agent

**Platform:** GitLab-native Repo Agent  
**Trigger:** MR opened or updated

**What it does:**
- Lists all file changes in the MR diff
- Runs AI/ML-specific security checks across five domains:
  - **Model & Data Security** — unsafe deserialization, unverified model loading
  - **AI Infrastructure & Data Security** — hardcoded credentials, insecure data pipelines
  - **Agent & Tool-Use Security** — prompt injection patterns, tool call abuse
  - **MLOps & Pipeline Security** — insecure CI steps, unverified artifact sources
- Calculates a Risk Score (0–100)
- Generates a structured security report

<img width="7125" height="100%" alt="AIRE Architecture diagram" src="https://gitlab.com/gitlab-ai-hackathon/participants/34852787/-/raw/main/assets/Security_scanner_agent.png">

---

### 4. Prompt Analyser Agent

**Platform:** GitLab-native Repo Agent  
**Trigger:** MR opened or updated (only when prompt files are changed)

**What it does:**
- Detects whether prompts were modified in the diff
- If yes, runs a full Prompt Health Check:
  - **Prompt Quality Assessment**
  - **Prompt Stability Analysis**
  - **Injection Risk Assessment**
  - **Toxicity Risk Assessment**
  - **Hallucination Probability Assessment**
  - **Token Optimisation Assessment**
- Calculates a Prompt Health Score
- Generates a structured prompt analysis report

<img width="7125" height="100%" alt="AIRE Architecture diagram" src="https://gitlab.com/gitlab-ai-hackathon/participants/34852787/-/raw/main/assets/Prompt_analyser_agent.png">

---

## Flows

### AIRE Report Generator Flow

Orchestrates all four agents in parallel, collects their output scores, and aggregates them into a unified risk signal across five dimensions:

| Dimension | Source Agent |
|---|---|
| Security | Security Scanner Agent |
| Compliance | AI Governor Agent |
| Credibility | DataTrust Agent |
| Data | DataTrust Agent |
| Performance | All agents combined |

The aggregated score is passed to the **Risk Decision Agent**.

<img width="7125" height="100%" alt="AIRE Architecture diagram" src="https://gitlab.com/gitlab-ai-hackathon/participants/34852787/-/raw/main/assets/Report_generator_flow.png">

---

### AIRE Risk Analyser Flow

Takes the aggregated risk signal from the four agents and drives automated action:

1. **Risk Decision Agent** — evaluates the combined score against thresholds
2. **Report Reader Agent** — interprets the decision and takes action:
   - ✅ **Approve** → commits the compliance report to the source branch
   - 🚫 **Block** → creates a GitLab issue, tags the MR, applies a risk label

<img width="7125" height="100%" alt="AIRE Architecture diagram" src="https://gitlab.com/gitlab-ai-hackathon/participants/34852787/-/raw/main/assets/Risk_Analyser_flow.png">

---

## Risk Scoring Model

Overall risk $R$ is computed as a weighted sum of agent scores:

$$R = w_1 S + w_2 C + w_3 D + w_4 P$$

Where:
- $S$ = Security severity score (Security Scanner Agent)
- $C$ = Compliance gap score (AI Governor Agent)
- $D$ = Data trust score (DataTrust Agent)
- $P$ = Prompt health score (Prompt Analyser Agent)
- $w_1 + w_2 + w_3 + w_4 = 1$

**Risk Categories:**

| Score | Category | Action |
|---|---|---|
| 0–30 | 🟢 Low Risk | Approve, commit report |
| 31–70 | 🟡 Medium Risk | Comment with findings, label MR |
| 71–100 | 🔴 High Risk | Block MR, create issue, require manual review |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent Platform | GitLab Duo Agent Platform |
| External Agent Orchestration | LangChain |
| LLM | Vertex AI — Gemini |
| Semantic Search / RAG | Vertex AI Vector Search |
| Agent Communication | MCP (Model Context Protocol) |
| Cache | GCP Memorystore (Redis) |
| MCP Server Hosting | GCP Compute Engine |
| Observability | GCP Cloud Logging & Trace |
| CI/CD Integration | GitLab CI/CD Pipelines |

---

## Prerequisites

- GCP project with the following APIs enabled:
  - Vertex AI API
  - Vertex AI Vector Search API
  - Cloud Memorystore API
  - Compute Engine API
  - Cloud Logging API
- GitLab group access with GitLab Duo Agent Platform enabled
- GitLab API token with `api` and `write_repository` scopes
- Python 3.11+

---

## Deployment Instructions

### 1. GCP Setup

```bash
# Set your project
gcloud config set project YOUR_PROJECT_ID

# Enable required APIs
gcloud services enable \
  aiplatform.googleapis.com \
  redis.googleapis.com \
  compute.googleapis.com \
  logging.googleapis.com

# Create a service account for AIRE
gcloud iam service-accounts create aire-agent \
  --display-name="AIRE Agent Service Account"

# Grant required roles
gcloud projects add-iam-policy-binding YOUR_PROJECT_ID \
  --member="serviceAccount:aire-agent@YOUR_PROJECT_ID.iam.gserviceaccount.com" \
  --role="roles/aiplatform.user"

gcloud projects add-iam-policy-binding YOUR_PROJECT_ID \
  --member="serviceAccount:aire-agent@YOUR_PROJECT_ID.iam.gserviceaccount.com" \
  --role="roles/redis.editor"

# Create a key file
gcloud iam service-accounts keys create ./credentials.json \
  --iam-account=aire-agent@YOUR_PROJECT_ID.iam.gserviceaccount.com
```

---

### 2. Vertex AI Search Setup

```bash
# Create the datasource origin index
gcloud ai indexes create \
  --display-name="aire-datasource-lineage" \
  --metadata-schema-uri="gs://google-cloud-aiplatform/schema/matchingengine/metadata/nearest_neighbor_search_1.0.0.yaml" \
  --region=us-central1

# Create the compliance knowledge index (GDPR, HIPAA, CCPA)
gcloud ai indexes create \
  --display-name="aire-compliance-knowledge" \
  --metadata-schema-uri="gs://google-cloud-aiplatform/schema/matchingengine/metadata/nearest_neighbor_search_1.0.0.yaml" \
  --region=us-central1

# Create the dependency license index
gcloud ai indexes create \
  --display-name="aire-dependency-licenses" \
  --metadata-schema-uri="gs://google-cloud-aiplatform/schema/matchingengine/metadata/nearest_neighbor_search_1.0.0.yaml" \
  --region=us-central1
```

---

### 3. MCP Server Deployment

```bash
# SSH into your GCP Compute instance
gcloud compute ssh aire-mcp-server --zone=us-central1-a

# Clone the repository
git clone https://gitlab.com/gitlab-ai-hackathon/participants/34852787

# Set environment variables
cp .env.example .env

vim credentials/credentials.json # paste your GCP credentials here

vim .env # Edit .env
```

```env
# Required
MODEL_NAME=gemini-2.5-flash
GOOGLE_API_KEY=your-gemini-api-key
PROJECT_ID   = "your-gcp-project-id"
REGION       = "your-gcp-region"
ENDPOINT_ID  = "your-vertex-endpoint-id"
INDEX_ID     = "your-vertex-index-id"
BUCKET_NAME  = "your-gcs-bucket-name"
GOOGLE_APPLICATION_CREDENTIALS = "your-gcp-credentials-json-path"
DEPLOYED_INDEX_ID = "your-deployed-index-id"

# Gemini tuning
GEMINI_TEMPERATURE=0
GEMINI_MAX_RETRIES=3
GEMINI_MAX_TOKENS=4096

# Redis (optional — falls back to in-memory if unavailable)
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_PASSWORD=
REDIS_DB=0
REDIS_TTL_SECONDS=86400

# ── Agent───
AGENT_TIMEOUT_SECONDS=120

# ── Logging─
LOG_LEVEL=INFO

AIRE_MCP_SERVER_URL=https://aire-mcp.your-domain.com

```

Start the MCP server:

```bash
make up
```

Verify the server is running:

```bash
curl http://localhost:8000/health
```


## Example Workflow

1. **Developer creates an issue** referencing a new ML model
   - AIRE flags missing dataset source, privacy considerations, and evaluation plan
   - Issue is labeled `ai-risk-medium`

2. **Developer opens a MR** with model loading code
   - Security Scanner detects unsafe deserialization pattern
   - DataTrust Agent flags an unverified dataset origin
   - Risk score: 78 → **High Risk**
   - MR is labeled `ai-risk-high`, an issue is created, deployment is blocked

3. **Developer fixes the findings** and pushes an update
   - Risk score drops to 24 → **Low Risk**
   - All agents pass
   - Compliance report is committed to the source branch
   - MR is approved

4. **Pipeline reaches production stage**
   - Deployment gate checks the committed compliance report
   - Model card artifact is generated
   - Deployment proceeds

---

## What's Next

- **Auto-remediation** — open fix MRs automatically for detected issues
- **Custom policy engine** — define governance rules in YAML, AIRE enforces them
- **Model drift detection** — continuous post-deployment monitoring, not just at merge time
- **Broader compliance packs** — EU AI Act, SOC 2, ISO 42001 out of the box