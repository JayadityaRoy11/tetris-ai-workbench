# TETRIS — Trusted Edge-Local Task Reasoning & Intelligence System

> A local, modular agentic AI workbench for confidential knowledge work using open-weight multimodal models.

## Overview

TETRIS is an on-premise/edge-local agentic AI prototype designed to handle multiple classes of tasks through a single LangGraph-based workflow.

The current prototype uses a semantic router to select an appropriate execution path:

- **General** → Qwen 2.5 7B
- **Coding** → Qwen 2.5 7B + Qwen 2.5 Coder 7B
- **Vision** → Qwen 2.5-VL 7B

The system also provides local RAG, persistent conversation memory, document generation, Python code execution and automatic code-repair.

The prototype is designed so that sensitive data can remain on the local machine rather than being sent to a cloud AI assistant.

---

## Current Prototype Architecture

```text
                           ┌──────────────────────┐
                           │       USER / CLI     │
                           └──────────┬───────────┘
                                      │
                                      ▼
                           ┌──────────────────────┐
                           │   LangGraph Agent    │
                           │      Workflow        │
                           └──────────┬───────────┘
                                      │
                                      ▼
                           ┌──────────────────────┐
                           │   Semantic Router     │
                           │ general / coding /   │
                           │ vision                │
                           └───────┬───────┬──────┘
                                   │       │
                    ┌──────────────┘       └──────────────┐
                    ▼                                     ▼
          ┌──────────────────┐                  ┌──────────────────┐
          │ General / Coding │                  │ Vision Pipeline  │
          │ Qwen 2.5 7B      │                  │ Qwen2.5-VL 7B    │
          └────────┬─────────┘                  └────────┬─────────┘
                   │                                     │
                   ▼                                     ▼
          ┌──────────────────┐                       Response
          │ LangChain Tools  │
          └────────┬─────────┘
                   │
       ┌───────────┼─────────────────────────────┐
       │           │             │               │
       ▼           ▼             ▼               ▼
   RAG Search  Code Generator  Documents    Python Executor
       │           │             │               │
       │           ▼             │               ▼
       │     Qwen2.5-Coder       │        Docker Sandbox
       │           │             │               │
       │           ▼             │               │
       │      Generated Code     │               │
       │           │             │               │
       │           └─────────────┴───────────────┘
       │                         │
       │                  Execution Error?
       │                         │
       │                    ┌────▼────┐
       │                    │  Repair │
       │                    │  Loop   │
       │                    └────┬────┘
       │                         │
       └─────────────────────────┘
                                 │
                                 ▼
                         ┌──────────────────┐
                         │ Final LLM Response│
                         └────────┬─────────┘
                                  │
                                  ▼
                         ┌──────────────────┐
                         │ SQLite Checkpoint│
                         │ Chat Memory      │
                         └──────────────────┘
```

---

## Main Components

### 1. Semantic Router

The router classifies incoming requests into:

```text
general
coding
vision
```

It uses locally generated embeddings and category centroids to determine the most appropriate route.

### 2. LangGraph Orchestration

LangGraph manages the agent workflow and state transitions.

The current graph contains:

```text
START
  ↓
Router
  ↓
LLM
  ↓
Tools ───────────────┐
  ↓                  │
Code Execution       │
  ↓                  │
LLM ←────────────────┘
  ↓
END
```

### 3. Local LLMs

The prototype uses Ollama for local model inference.

Current model roles:

| Role | Model |
|---|---|
| General / tool-capable agent | `qwen2.5:7b` |
| Code generation | `qwen2.5-coder:7b` |
| Vision | `qwen2.5vl:7b` |

Models are downloaded and executed locally through Ollama.

### 4. Tool Layer

The agent can invoke tools for:

- Local RAG search
- Python code generation
- Python execution
- DOCX generation
- XLSX generation
- PPTX generation

### 5. Code Execution and Repair

Generated Python code can be automatically executed.

If execution fails, the prototype can:

```text
Generate code
     ↓
Execute
     ↓
Error
     ↓
Send error + code to coding model
     ↓
Generate repaired code
     ↓
Execute again
     ↓
Success / maximum retry limit
```

The current prototype uses a maximum of **3 execution/repair attempts**.

Python execution is isolated through the Docker-based sandbox.

### 6. Local RAG

The RAG pipeline uses a local vector database for document retrieval.

The vector database is intentionally treated as local runtime data and is not committed to Git.

### 7. Persistent Conversation Memory

LangGraph uses SQLite checkpointing:

```text
data/chat_history.db
```

Conversation threads can therefore persist across program runs.

This database remains local to the machine.

---

## Project Structure

```text
TeamTetris/
│
├── agent/
│   ├── main.py
│   ├── graph.py
│   ├── nodes.py
│   ├── state.py
│   ├── router_node.py
│   └── tools.py
│
├── rag/
│   └── ...
│
├── sandbox/
│   └── runner.py
│
├── data/
│   └── chat_history.db        # local runtime data
│
├── chroma_db/                 # local RAG database
│
├── requirements.txt
├── .gitignore
└── README.md
```

> The exact directory contents may evolve as the prototype develops.

---

## Technology Stack

### AI / Models
- Ollama
- Qwen 2.5 7B
- Qwen 2.5 Coder 7B
- Qwen2.5-VL 7B

### Agent Framework
- LangGraph
- LangChain
- LangChain Core

### Memory
- SQLite
- LangGraph SQLite Checkpointer

### RAG
- Local embeddings
- ChromaDB

### Code Execution
- Python
- Docker

### Development
- Python virtual environment
- Git / GitHub

---

## Local Setup

### 1. Clone the repository

```powershell
git clone <REPOSITORY_URL>
cd TeamTetris
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Activate it on Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Python dependencies

```powershell
pip install -r requirements.txt
```

### 5. Install and start Ollama

Install Ollama separately, then pull the required models:

```powershell
ollama pull qwen2.5:7b
ollama pull qwen2.5-coder:7b
ollama pull qwen2.5vl:7b
```

Verify:

```powershell
ollama list
```

### 6. Install and start Docker Desktop

Docker is required for the current Python execution sandbox.

Verify:

```powershell
docker --version
```

### 7. Start the agent

From the project root:

```powershell
python -m agent.main
```

---

## Example Requests

### General

```text
What is the capital of France?
```

Expected route:

```text
general
```

### Coding

```text
Write a Python program that calculates factorial of 10 and execute it.
```

Expected route:

```text
coding
```

The system can generate, execute and, when necessary, repair the generated code.

### Vision

```text
/image "C:\path\to\image.png" Describe this image.
```

Expected route:

```text
vision
```

The image is handled by the local vision model.

---

## Data and Security Model

The current prototype follows a local-first architecture:

```text
User Data
   ↓
Local Agent
   ↓
Local Ollama Models
   ↓
Local RAG / SQLite
   ↓
Local Docker Sandbox
```

The prototype does not require sending prompts, documents or generated code to a cloud LLM provider for its core inference workflow.

### Do not commit

The following should remain local:

```text
.venv/
.env
data/*.db
data/*.sqlite
chroma_db/
rag/chroma_db/
private documents
uploaded confidential files
local model files
generated confidential outputs
```

The `.gitignore` file is configured to keep local runtime/vector-database data out of the repository.

---

## Current Status

### Round 1 — Core Prototype

- [x] Semantic routing
- [x] General agent
- [x] Coding route
- [x] Vision route
- [x] Local Ollama inference
- [x] LangGraph workflow
- [x] Tool calling
- [x] Local RAG integration
- [x] Python code generation
- [x] Docker-based Python execution
- [x] Automatic code repair
- [x] SQLite conversation persistence
- [x] DOCX generation
- [x] XLSX generation
- [x] PPTX generation

### Next Development Phases

- [ ] Improve RAG retrieval and grounding
- [ ] Multimodal memory switching
- [ ] Advanced agent orchestration
- [ ] Security / sovereign-AI layer
- [ ] User interface
- [ ] Evaluation and benchmarking

---

## Design Goals

The project is being developed around the following principles:

1. **Local-first inference**
2. **Modular agent architecture**
3. **Multimodal capability**
4. **Tool-based task execution**
5. **Persistent local memory**
6. **Controlled code execution**
7. **Privacy and data sovereignty**
8. **Extensibility for future enterprise/industrial workflows**

---

## Disclaimer

This repository represents an evolving prototype. Security hardening, production-grade sandbox isolation, comprehensive evaluation, access control, audit logging and enterprise deployment controls are planned future work and should not be assumed to be complete in the current prototype.
