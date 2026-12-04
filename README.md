# Self RAG Agent Pipeline

A notebook-based **Self-RAG (Self-Reflective Retrieval-Augmented Generation)** project built with LangChain, LangGraph, FAISS, OpenAI embeddings, and ChatOpenAI. The project develops a retrieval workflow step by step, adding document relevance checks, answer grounding verification, answer usefulness evaluation, retrieval-query rewriting, and an optional Tavily web-search path.

The notebooks use company PDF documents as the local knowledge base and demonstrate how an LLM can decide when to retrieve, evaluate retrieved documents, verify generated answers, and improve retrieval when an answer is not useful.

## Table of Contents

- [Overview](#overview)
- [How It Works](#how-it-works)
- [Self-RAG Flow Diagram](#self-rag-flow-diagram)
- [Notebook Roadmap](#notebook-roadmap)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Environment Variables](#environment-variables)
- [Running the Notebooks](#running-the-notebooks)
- [Self-RAG Evaluation Logic](#self-rag-evaluation-logic)
- [Web Search Variant](#web-search-variant)
- [Important Notes](#important-notes)
- [Future Improvements](#future-improvements)

## Overview

A basic RAG pipeline retrieves documents and generates an answer from the retrieved context. This project adds self-evaluation stages around retrieval and generation.

The final step-based workflow can:

1. Decide whether a question needs document retrieval or can be answered directly.
2. Retrieve relevant chunks from a local FAISS vector store.
3. Evaluate each retrieved document for relevance.
4. Generate an answer using the relevant document context.
5. Verify whether the answer is supported by the context (**IsSUP**).
6. Revise an answer that is not fully supported and verify it again.
7. Evaluate whether the answer actually addresses the user's question (**IsUSE**).
8. Rewrite the retrieval query and try retrieval again when the answer is not useful.
9. Stop with a no-answer response when the configured retry limit is reached.

The `self_rag_web.ipynb` notebook is a separate web-search variant. It rewrites a web query and uses Tavily when local retrieval does not find relevant documents.

## How It Works

The final step-based notebook (`self_rag_step7.ipynb`) contains the retrieval decision, relevance evaluation, answer generation, support verification, answer revision, usefulness evaluation, and retrieval-query rewrite loop.

### Main stages

- **Retrieval decision:** The LLM decides whether the question requires company-document retrieval. General questions can follow the direct-answer path.
- **Document retrieval:** PDF content is split into chunks, embedded, and indexed in FAISS. The retriever requests the top 4 chunks.
- **Relevance evaluation:** The LLM checks whether each retrieved document is relevant to the question.
- **Context-based generation:** The answer-generation prompt is instructed to use only the selected context.
- **IsSUP verification:** The LLM classifies the answer as `fully_supported`, `partially_supported`, or `no_support`, and returns evidence quotes.
- **Answer revision:** If the answer is not fully supported, a strict reviser produces a quote-only answer from the supplied context. The revised answer is sent back to IsSUP.
- **IsUSE evaluation:** A separate evaluator checks whether the answer directly addresses the question.
- **Retrieval query rewrite:** If the answer is not useful, the question is rewritten for vector retrieval and the workflow retrieves again. The final step notebook allows up to 3 retrieval rewrites.

## Self-RAG Flow Diagram

The following Mermaid diagram represents the main flow in `self_rag_step7.ipynb`.

```mermaid
flowchart TD
    A([Start]) --> B[User Question]
    B --> C{Does the question need retrieval?}

    C -->|No| D[Generate Direct Answer]
    D --> Z([End])

    C -->|Yes| E[Retrieve Top 4 Chunks from FAISS]
    E --> F[Evaluate Document Relevance]
    F --> G{Any Relevant Documents?}

    G -->|No| H[No Answer Found]
    H --> Z

    G -->|Yes| I[Generate Answer from Relevant Context]
    I --> J[IsSUP: Verify Answer Grounding]
    J --> K{Fully Supported?}

    K -->|No| L[Revise Answer Using Context Quotes]
    L --> J

    K -->|Yes / Retry Limit Reached| M[IsUSE: Check Answer Usefulness]
    M --> N{Does Answer Address the Question?}

    N -->|Yes| Z
    N -->|No, rewrite attempts remain| O[Rewrite Retrieval Query]
    O --> E
    N -->|No, retry limit reached| H
```

**Note:** In the notebook, the IsSUP revision loop is bounded by `MAX_RETRIES = 10`, and retrieval-query rewriting is bounded by `MAX_REWRITE_TRIES = 3`. When the support retry limit is reached, the graph proceeds to IsUSE.

## Notebook Roadmap

| Notebook | Main objective |
|---|---|
| `self_rag_step1.ipynb` | Initial retrieval decision and direct-generation/retrieval branches |
| `self_rag_step2.ipynb` | Add document relevance evaluation |
| `self_rag_step3.ipynb` | Add context-based answer generation and no-relevant-document handling |
| `self_rag_step4.ipynb` | Add IsSUP answer-grounding verification |
| `self_rag_step5.ipynb` | Add answer revision and the IsSUP verification loop |
| `self_rag_step6.ipynb` | Add IsUSE answer usefulness evaluation |
| `self_rag_step7.ipynb` | Add retrieval-query rewriting and retry retrieval when the answer is not useful |
| `self_rag_web.ipynb` | Separate web-search variant using query rewriting and Tavily fallback |

### Step-by-step development

1. **Step 1 – Retrieval decision:** Build the initial graph with a retrieval decision node, direct answer generation, and a local retrieval branch.
2. **Step 2 – Relevance check:** Evaluate retrieved documents with an LLM and keep relevant documents.
3. **Step 3 – RAG generation:** Generate an answer from relevant document context; return a no-answer message if no relevant documents are found.
4. **Step 4 – IsSUP:** Check whether generated claims are supported by the provided context.
5. **Step 5 – Answer revision:** Revise unsupported or partially supported answers and send them back through IsSUP.
6. **Step 6 – IsUSE:** Check whether the answer is useful and actually responds to the question.
7. **Step 7 – Retrieval query rewrite:** Rewrite the retrieval query when the answer is not useful, then run retrieval and evaluation again.
8. **Web variant:** Rewrite a web-search query, call Tavily when local retrieval has no relevant documents, and pass web results through the relevance evaluator.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Jupyter Notebook | Step-by-step experimentation |
| LangChain | Document loading, prompts, model and retriever integration |
| LangGraph | Workflow graph and conditional routing |
| FAISS | Local vector similarity search |
| OpenAI Embeddings | Document and query embeddings |
| `text-embedding-3-large` | Embedding model used in the notebooks |
| ChatOpenAI | LLM calls using `gpt-4o-mini` |
| Pydantic | Structured output schemas for evaluator decisions |
| PyPDF | PDF document loading |
| python-dotenv | Loading API keys from environment variables |
| Tavily | Web search in `self_rag_web.ipynb` |

## Project Structure

```text
self-rag-agent-pipeline/
│
├── self_rag_step1.ipynb
├── self_rag_step2.ipynb
├── self_rag_step3.ipynb
├── self_rag_step4.ipynb
├── self_rag_step5.ipynb
├── self_rag_step6.ipynb
├── self_rag_step7.ipynb
├── self_rag_web.ipynb
│
├── documents/
│   ├── Company_Policies.pdf
│   ├── Company_Profile.pdf
│   └── Product_and_Pricing.pdf
│
├── .env
├── .gitignore
└── README.md
```

The notebooks load the three PDF files from the `./documents/` directory. Keep the filenames and directory structure consistent, or update the paths in the document-loading cell.

## Getting Started

### Prerequisites

- Python 3.10 or later
- Jupyter Notebook or JupyterLab
- An OpenAI API key
- A Tavily API key for `self_rag_web.ipynb`
- Internet access to download the embedding model dependencies and call the configured APIs

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd self-rag-agent-pipeline
```

Replace `<your-repository-url>` with your GitHub repository URL.

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install jupyter ipykernel python-dotenv pypdf faiss-cpu \
  langchain langchain-community langchain-core langchain-text-splitters \
  langchain-openai langgraph pydantic tavily-python
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key
TAVILY_API_KEY=your_tavily_api_key
```

`OPENAI_API_KEY` is used by the embeddings and chat model. `TAVILY_API_KEY` is needed only for the web-search notebook.

Never commit the real `.env` file or expose API keys in notebook output.

### 5. Add the PDF knowledge base

Create a `documents` directory and place the expected files inside it:

```text
documents/
├── Company_Policies.pdf
├── Company_Profile.pdf
└── Product_and_Pricing.pdf
```

The notebook uses these exact relative paths:

```python
PyPDFLoader("./documents/Company_Policies.pdf")
PyPDFLoader("./documents/Company_Profile.pdf")
PyPDFLoader("./documents/Product_and_Pricing.pdf")
```

### 6. Start Jupyter

```bash
jupyter notebook
```

Open the notebooks and run cells in order. Start with `self_rag_step1.ipynb` and continue through `self_rag_step7.ipynb` to follow the incremental development. Run `self_rag_web.ipynb` separately to explore the Tavily web-search variant.

## Environment Variables

| Variable | Used for | Required |
|---|---|---|
| `OPENAI_API_KEY` | `ChatOpenAI` and `OpenAIEmbeddings` | Yes |
| `TAVILY_API_KEY` | Tavily web search | Only for `self_rag_web.ipynb` |

The notebooks call `load_dotenv()` to load variables from the root `.env` file.

## Running the Notebooks

Recommended learning order:

1. `self_rag_step1.ipynb`
2. `self_rag_step2.ipynb`
3. `self_rag_step3.ipynb`
4. `self_rag_step4.ipynb`
5. `self_rag_step5.ipynb`
6. `self_rag_step6.ipynb`
7. `self_rag_step7.ipynb`

Run `self_rag_web.ipynb` independently for the web-search workflow.

The notebooks create the FAISS vector store from the supplied PDFs when the setup cells run. The final step notebook invokes the compiled LangGraph application and prints retrieval counts, support verification status, evidence, usefulness status, retry counts, and the final answer.

## Self-RAG Evaluation Logic

### IsSUP – Answer grounding

IsSUP checks whether the generated answer is supported by the retrieved context.

| Verdict | Meaning in the notebook | Workflow |
|---|---|---|
| `fully_supported` | Every meaningful claim is explicitly supported by the context | Continue to IsUSE |
| `partially_supported` | Core facts may be supported, but the answer includes unsupported interpretation or wording | Revise and verify again |
| `no_support` | Key claims are unsupported or the answer is mostly unrelated to the context | Revise and verify again |

The evaluator can return up to 3 short evidence quotes from the context. The revision prompt instructs the model to produce a quote-only answer using the context.

### IsUSE – Answer usefulness

IsUSE checks whether the answer actually addresses the user's question. It does not repeat the grounding check.

| Verdict | Meaning | Workflow |
|---|---|---|
| `useful` | The answer directly answers the question or gives the requested information | End |
| `not_useful` | The answer is generic, off-topic, or gives related background without answering | Rewrite retrieval query and retrieve again, or stop if the retry limit is reached |

### Retry settings in `self_rag_step7.ipynb`

| Setting | Value | Purpose |
|---|---:|---|
| `MAX_RETRIES` | `10` | Maximum IsSUP revision attempts before proceeding to IsUSE |
| `MAX_REWRITE_TRIES` | `3` | Maximum retrieval-query rewrites after an answer is judged not useful |
| Retriever `k` | `4` | Number of chunks requested from FAISS |

## Web Search Variant

`self_rag_web.ipynb` adds an external search path to the earlier relevance-based workflow:

1. Decide whether retrieval is needed.
2. Retrieve local PDF chunks from FAISS.
3. Evaluate retrieved documents for relevance.
4. If relevant local documents exist, generate an answer from their context.
5. If no relevant local documents exist, rewrite the question into a short web-search query.
6. Call Tavily with up to 5 results.
7. Convert the web results into LangChain `Document` objects.
8. Send the web documents through the relevance evaluator and generate from relevant context.

The web notebook's graph loops from Tavily results back to the relevance evaluator. This notebook is a separate variant and does not contain the complete IsSUP/IsUSE/retrieval-rewrite loop implemented in `self_rag_step7.ipynb`.

## Important Notes

- This is a notebook-based learning and experimentation project, not a packaged production service.
- The local knowledge base is expected under `documents/` with the filenames shown above.
- The notebooks use `text-embedding-3-large` and `gpt-4o-mini`; API access and usage costs depend on the OpenAI account and current model availability.
- Tavily credentials are needed only when running the web-search notebook.
- FAISS vectors are created from the PDF documents when the relevant notebook cells execute.
- The final step notebook sets a LangGraph recursion limit of `80` for the verification and retrieval loops.
- The notebooks should be tested with representative questions and documents before being used in a production workflow.

## Future Improvements

- Add a `requirements.txt` with tested, pinned dependency versions.
- Move reusable notebook logic into Python modules.
- Add automated tests for relevance, IsSUP, IsUSE, and routing decisions.
- Add structured logging and error handling for API failures and empty retrieval results.
- Preserve and expose source citations in generated answers.
- Add configurable document paths and a dedicated data-ingestion script.
- Evaluate retrieval quality, answer faithfulness, and answer usefulness with a repeatable test set.
- Add a production interface such as a FastAPI service or web application.

## Contributing

Suggestions, bug reports, and improvements are welcome. For significant changes, consider opening an issue before submitting a pull request.

---

**Project:** Self RAG Agent Pipeline  
**Focus:** Retrieval decisions, document relevance, answer grounding, answer usefulness, query rewriting, and web-search fallback
