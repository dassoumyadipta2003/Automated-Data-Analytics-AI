# Automated Data Analytics & Statistical AI Copilot

An AI-powered data analytics platform that combines automated statistical analysis with an LLM-driven agent. Users can upload datasets, explore data, perform statistical tests, generate visualizations, and ask analytical questions using natural language.

## Overview

The platform integrates a Python-based analytics engine with an AI agent built using LangChain and LangGraph. The analytics engine performs the actual computations, while the LLM interprets user questions, selects appropriate analytical tools, and explains the results.

The system supports structured analytical workflows, retrieval-augmented generation (RAG), and tool-based execution.

## Key Features

### 1. Dataset Ingestion
- CSV, Excel (XLS/XLSX), and Parquet support.
- Dataset profiling and structural inspection.
- Automatic column type detection.
- Numeric and categorical variable identification.

### 2. Data Cleaning
- Missing-value detection and reporting.
- Placeholder-value identification.
- Numeric and categorical imputation.
- Outlier detection and handling.

### 3. Exploratory Data Analysis
- Dataset overview and descriptive statistics.
- Numerical and categorical analysis.
- Correlation analysis.
- Automated EDA summaries.

### 4. Statistical Analysis
- Pearson and Spearman correlation.
- Independent t-test and Welch's t-test.
- Mann–Whitney U test.
- Chi-square test.
- Automated statistical test selection.
- Additional statistical analysis through the analytics engine.

### 5. Data Visualization
- Interactive Plotly visualizations.
- Numerical and categorical charts.
- Correlation heatmaps.
- Analytical charts generated through natural-language requests.

### 6. AI Analytics Agent
- Natural-language analytical queries.
- LangGraph-based agent workflow.
- Tool/function calling.
- Structured LLM outputs.
- Analytical task planning and routing.
- Context-aware result explanations.
- Clarification handling for incomplete questions.

### 7. Retrieval-Augmented Generation
- Document and analytical-context retrieval.
- Embeddings and vector database integration.
- Context-aware analytical assistance.

### 8. Streamlit Interface
- Dataset upload and preview.
- Interactive analytics dashboard.
- Conversational AI interface.
- Visualization and analytical result presentation.

### 9. Evaluation and Monitoring
- Tool registry validation.
- Agent evaluation framework.
- Application and tool execution logging.
- Execution-time tracking.
- Error handling and evaluation reports.

## Architecture

The project separates analytical computation from language-model reasoning.

**Core workflow:**

1. User uploads a dataset through Streamlit.
2. The ingestion module loads and validates the dataset.
3. Profiling, cleaning and analytical modules process the data.
4. The user submits a natural-language question.
5. The LangGraph agent interprets the request and selects appropriate tools.
6. The analytics engine executes the approved operations.
7. Results are returned to the agent.
8. The LLM generates a context-aware explanation.
9. Streamlit displays the response and visualizations.

The Python analytics engine remains the source of truth for numerical and statistical calculations. The LLM does not independently calculate or fabricate analytical results.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Statistics | SciPy, Statsmodels |
| Visualization | Plotly, Matplotlib, Seaborn |
| AI Frameworks | LangChain, LangGraph |
| LLM Integration | OpenAI API |
| RAG | Embeddings, ChromaDB |
| Application | Streamlit |
| Validation | Pydantic |
| Containerization | Docker |
| Testing | Pytest |
| Version Control | Git, GitHub |

## Project Structure

```text
Automated-Data-Analytics-AI/
│
├── app/
│   └── main.py
│
├── data/
│   ├── sample/
│   ├── uploads/
│   └── vector_db/
│
├── evaluation/
│
├── src/
│   ├── agents/
│   ├── analytics/
│   ├── ingestion/
│   ├── llm/
│   ├── rag/
│   └── visualisation/
│
├── tests/
│
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
├── .env.example
└── README.md
```

## Installation and Setup

### Prerequisites
- Python 3.11 or compatible project-supported version.
- Git.
- OpenAI API key.
- Docker (optional).

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Automated-Data-Analytics-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key
```

Never commit your actual API key.

### 5. Run the application

```bash
python -m streamlit run app/main.py
```

Open the local Streamlit URL displayed in the terminal, typically:

```text
http://localhost:8501
```

## Docker

Build the image:

```bash
docker build -t analytics-ai-copilot .
```

Run the container:

```bash
docker run --name analytics-ai-copilot -p 8501:8501 --env-file .env analytics-ai-copilot
```

Open:

```text
http://localhost:8501
```

## Testing

Run the complete test suite:

```bash
python -m pytest tests/ -q
```

Validate the registered analytical tools:

```bash
python evaluation/evaluate_registry.py
```

Run the agent evaluation:

```bash
python evaluation/run_evaluation.py
```

## Evaluation Results

Recorded evaluation results:

| Metric | Result |
|---|---:|
| Total Questions | 12 |
| Passed | 10 |
| Partial | 2 |
| Failed | 0 |
| Pass Rate | 83.33% |

Additional validation:
- 157 automated tests passed.
- 19 analytical tools registered and validated.
- Dataset validation passed.

The evaluation results represent the recorded test scenarios and do not guarantee accuracy for every possible user query or dataset.

## Security and Design Considerations

- Analytical computations are performed by controlled Python tools.
- Arbitrary LLM-generated code execution is not used.
- Mutating analytical operations require explicit approval.
- API keys and environment variables should remain outside version control.
- Uploaded datasets and local vector database files are excluded from Git publication.

## Current Limitations

- Analytical performance depends on dataset quality and structure.
- LLM-generated explanations and tool selection may require further evaluation.
- Some complex analytical questions may need clarification.
- Recorded evaluation results are based on a limited set of test questions.
- Public access requires a separate cloud deployment and hosting configuration.

## Future Improvements

- Cloud deployment with a public application URL.
- Expanded analytical tool coverage.
- Improved agent evaluation and monitoring.
- More robust analytical result interpretation.
- Production-oriented deployment and scalability improvements.

## Author

**Soumyadipta**

Developed as an end-to-end AI and data science project combining automated analytics, statistical computing, agentic workflows, and retrieval-augmented generation.
