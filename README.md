# Automated Data Analytics & Statistical AI Copilot

An AI-powered data analytics platform that combines automated
statistical analysis with an LLM-driven agent. Users can upload
datasets, explore data, perform statistical tests, generate
visualizations, and ask analytical questions using natural language.

**Repository:**

**Live Application:** [Launch AI Analytics Copilot](https://automated-data-analytics-ai-npnoamqzkegpzu2p2durl3.streamlit.app/)
[Automated-Data-Analytics-AI](https://github.com/dassoumyadipta2003/Automated-Data-Analytics-AI)\
**Current release:** v1.1

## Overview

The platform integrates a Python-based analytics engine with an AI agent
built using LangChain and LangGraph. The analytics engine performs the
actual computations, while the LLM interprets user questions, selects
appropriate analytical tools, and explains the results.

The system supports structured analytical workflows, retrieval-augmented
generation (RAG), and tool-based execution. The analytics engine is the
source of truth for numerical and statistical calculations; the LLM does
not independently calculate or fabricate analytical results.

## Key Features

### 1. Dataset Ingestion and Profiling

-   CSV, Excel (XLS/XLSX), and Parquet support.
-   Dataset loading, profiling, and structural inspection.
-   Automatic column type detection.
-   Numeric, categorical, binary, datetime, and identifier column
    identification.

### 2. Data Cleaning

-   Actual missing-value and placeholder-value detection.
-   Missingness summaries and complete-row reporting.
-   Numeric and categorical imputation.
-   Preview-before-approval workflow for targeted single-column
    imputation.
-   Outlier detection and handling.
-   Non-destructive cleaning review before applying changes.

### 3. Exploratory Data Analysis

-   Dataset overview and descriptive statistics.
-   Numerical and categorical analysis.
-   Pearson and Spearman correlation analysis.
-   Automated EDA summaries.
-   Grouped aggregation and category-level summaries.

### 4. Statistical Analysis

-   Pearson and Spearman correlation.
-   Point-biserial correlation between a binary target and numerical
    predictors.
-   Independent t-test and Welch's t-test.
-   Mann--Whitney U test.
-   Chi-square test.
-   ANOVA and additional statistical analysis through the analytics
    engine.
-   Automated statistical test selection and result interpretation.

### 5. Data Visualization

-   Interactive Plotly visualizations.
-   Numerical and categorical charts.
-   Correlation heatmaps.
-   Grouped aggregation bar charts with sorted categories and value
    labels.
-   Analytical charts generated through natural-language requests.

### 6. AI Analytics Agent

-   Natural-language analytical queries.
-   LangGraph-based agent workflow.
-   Tool/function calling and structured LLM outputs.
-   Analytical task planning and routing.
-   Context-aware result explanations.
-   Clarification handling for incomplete questions.
-   Tool execution status and error handling.

### 7. Retrieval-Augmented Generation

-   Document and analytical-context retrieval.
-   Embeddings and ChromaDB vector database integration.
-   Context-aware analytical assistance.

RAG provides relevant context; statistical calculations are performed by
the controlled analytics tools.

### 8. Streamlit Interface

-   Dataset upload and preview.
-   Interactive analytics interface.
-   Conversational AI experience.
-   Visualization and analytical result presentation.
-   Approval flow for supported data-changing operations.

### 9. Evaluation and Monitoring

-   Analytics tool registry validation.
-   Agent evaluation framework.
-   Application and tool execution logging.
-   Execution-time tracking.
-   Error handling and evaluation reports.

## v1.1 Release Highlights

Version 1.1 improves the analytics engine, agent planning, result
explanations, and chart rendering. Key additions and fixes include:

-   Binary-target correlation using point-biserial correlation,
    including ranking numerical predictors by absolute association
    strength.
-   Grouped binary outcome rates with counts and denominators.
-   Dataset missingness summaries that distinguish actual missing values
    from recognized placeholders.
-   Grouped aggregation with sum, mean, median, minimum, maximum, and
    count operations.
-   Grouped aggregation bar charts with descending category order and
    readable value labels.
-   Targeted single-column imputation with preview, explicit approval or
    rejection, and preservation of the original uploaded dataset.
-   Correct group-specific sample sizes in Welch's t-test reporting.
-   Improved analytical planning, tool routing, execution-status
    handling, and Streamlit chat chart rendering.
-   Updated tool schemas and workflow tests for the current agent
    architecture.

### v1.1 Validation

The v1.1 release was validated with automated tests and live application
checks:

  Validation                         Result
  ---------------------------- ------------
  Automated test suite           208 passed
  Registered analytics tools             19
  Live regression scenarios        6 passed

The six live regression scenarios covered: 1. Binary target correlation
against numerical predictors. 2. Target-correlation tool selection and
execution. 3. Grouped churn rates by subscription type. 4. Actual
missing values, placeholders, and complete-row reporting. 5. Descriptive
statistics across numerical columns. 6. Grouped category aggregation
rendered as a labelled bar chart.

The sample datasets used for validation include customer churn, dirty
cafe sales, heart disease, house prices, and a customer shopping
dataset. Results are specific to the tested datasets and scenarios; they
do not guarantee accuracy for every possible query or dataset.

## Architecture

The project separates analytical computation from language-model
reasoning.

**Core workflow:**

1.  User uploads a dataset through Streamlit.
2.  The ingestion module loads and validates the dataset.
3.  Profiling, cleaning, and analytical modules inspect and process the
    data.
4.  The user submits a natural-language question.
5.  The LangGraph agent interprets the request and selects appropriate
    tools.
6.  The analytics engine executes the approved operations.
7.  Results are returned to the agent.
8.  The LLM generates a context-aware explanation.
9.  Streamlit displays the response and visualizations.

The Python analytics engine remains the source of truth for numerical
and statistical calculations. The LLM does not independently calculate
or fabricate analytical results. RAG retrieves relevant context; it is
not used as a substitute for statistical computation.

## Technology Stack

  Category           Technologies
  ------------------ ----------------------------------
  Programming        Python
  Data Processing    Pandas, NumPy
  Statistics         SciPy, Statsmodels, Scikit-learn
  Visualization      Plotly, Matplotlib, Seaborn
  AI Frameworks      LangChain, LangGraph
  LLM Integration    OpenAI API
  RAG                Embeddings, ChromaDB
  Application        Streamlit
  Validation         Pydantic
  Containerization   Docker
  Testing            Pytest
  Version Control    Git, GitHub

## Project Structure

``` text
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

-   Python 3.11 or a compatible project-supported version.
-   Git.
-   OpenAI API key.
-   Docker (optional).

### 1. Clone the repository

``` bash
git clone https://github.com/dassoumyadipta2003/Automated-Data-Analytics-AI.git
cd Automated-Data-Analytics-AI
```

### 2. Create a virtual environment

``` bash
python -m venv .venv
```

Activate it on Windows:

``` powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

``` bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

``` env
OPENAI_API_KEY=your_openai_api_key
```

Never commit your actual API key. For Streamlit Community Cloud,
configure the key in the app's Secrets settings using the same variable
name.

### 5. Run the application

``` bash
python -m streamlit run app/main.py
```

Open the local Streamlit URL displayed in the terminal, typically:

``` text
http://localhost:8501
```

## Docker

Build the image:

``` bash
docker build -t analytics-ai-copilot .
```

Run the container:

``` bash
docker run --name analytics-ai-copilot -p 8501:8501 --env-file .env analytics-ai-copilot
```

Open:

``` text
http://localhost:8501
```

## Testing

Run the complete test suite:

``` bash
python -m pytest -v
```

Validate the registered analytical tools:

``` bash
python evaluation/evaluate_registry.py
```

Run the agent evaluation:

``` bash
python evaluation/run_evaluation.py
```

## Evaluation Results

The recorded agent evaluation scenarios are:

  Metric              Result
  ----------------- --------
  Total Questions         12
  Passed                  10
  Partial                  2
  Failed                   0
  Pass Rate           83.33%

The v1.1 automated regression suite separately completed with **208
passed tests**. The analytics tool registry contained **19 registered
tools**. In addition, six selected end-to-end scenarios were tested
successfully in the deployed Streamlit application.

These figures describe the recorded test scenarios. They do not
guarantee accuracy for every possible user query, dataset, or deployment
environment.

## Security and Design Considerations

-   Analytical computations are performed by controlled Python tools.
-   Arbitrary LLM-generated code execution is not used.
-   Mutating analytical operations require explicit approval.
-   API keys and environment variables should remain outside version
    control.
-   Uploaded datasets and local vector database files are excluded from
    Git publication.
-   Data-changing operations should preserve the original uploaded data
    and require user approval where applicable.

## Current Limitations

-   Analytical performance depends on dataset quality and structure.
-   LLM-generated explanations and tool selection may require further
    evaluation.
-   Some complex analytical questions may need clarification.
-   Statistical association does not establish causation.
-   Recorded evaluation and live regression results cover a finite set
    of datasets and questions.

## Future Improvements

-   Expanded analytical tool coverage.
-   Broader agent evaluation across more datasets and question types.
-   Improved analytical result interpretation and monitoring.
-   Further deployment hardening and scalability improvements.

## Author

**Soumyadipta**

Developed as an end-to-end AI and data science project combining
automated analytics, statistical computing, agentic workflows, and
retrieval-augmented generation.
