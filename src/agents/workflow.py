
"""Integrated LangGraph workflow for the AI analytics agent.

DataFrames are kept outside the checkpointed LangGraph state.
Only serializable information is stored in the graph state.
"""

import hashlib
import numpy as np
from pathlib import Path

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END

from src.agents.state import AnalyticsAgentState
from src.agents.tools import create_analytics_tools
from src.agents.tool_router import route_analytics_question
from src.agents.result_explainer import generate_analysis_explanation

from src.ingestion.loader import load_dataset
from src.analytics.profiler import profile_dataset

from src.rag.document_processor import (
    create_dataset_documents,
    process_documents,
)

from src.rag.retrieval import (
    retrieve_relevant_documents,
    format_retrieved_context,
)

from src.rag.vector_store import create_vector_store


def make_serializable(value):
    """Convert NumPy values into native Python values for LangGraph."""

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, dict):
        return {
            key: make_serializable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [make_serializable(item) for item in value]

    if isinstance(value, set):
        return [make_serializable(item) for item in value]

    return value


def create_analytics_graph(
    llm,
    vector_store=None,
    checkpointer=None,
    top_k: int = 4,
):
    """Build the complete analytics workflow.

    Flow:
        Dataset loading
        -> Profiling
        -> RAG indexing and retrieval
        -> Analytical planning and tool execution
        -> Grounded explanation
        -> Final response
    """

    if llm is None:
        raise ValueError("An LLM instance is required.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    active_vector_store = (
        vector_store if vector_store is not None else create_vector_store()
    )

    # Runtime-only storage.
    # IMPORTANT: Never put DataFrames in AnalyticsAgentState.
    runtime_datasets = {}

    # Avoid indexing the same dataset repeatedly during this graph's lifetime.
    indexed_datasets = set()

    def get_dataset(state: AnalyticsAgentState):
        """Retrieve a DataFrame from the runtime cache."""

        dataset_id = state.get("dataset_id", "")

        if not dataset_id:
            raise ValueError("Dataset ID is missing from workflow state.")

        dataframe = runtime_datasets.get(dataset_id)

        if dataframe is None:
            raise RuntimeError(
                f"Dataset '{dataset_id}' is not available in the runtime cache. "
                "The dataset must be loaded before this workflow node runs."
            )

        return dataframe

    # ---------------------------------------------------------
    # NODE 1: LOAD DATASET
    # ---------------------------------------------------------

    def load_dataset_node(state: AnalyticsAgentState):
        dataset_path = state.get("dataset_path", "")

        if not dataset_path:
            raise ValueError("A dataset path is required.")

        dataframe = load_dataset(dataset_path)

        if dataframe is None:
            raise ValueError("Dataset loader returned no DataFrame.")

        resolved_path = str(
            Path(dataset_path).expanduser().resolve()
        )

        # Use a stable, path-based ID unless one was explicitly supplied.
        dataset_id = state.get("dataset_id") or hashlib.sha256(
            resolved_path.encode("utf-8")
        ).hexdigest()[:16]

        # Store the DataFrame outside checkpointed graph state.
        runtime_datasets[dataset_id] = dataframe

        return {
            "dataset_id": dataset_id,
            "analysis_status": "loaded",
        }

    # ---------------------------------------------------------
    # NODE 2: PROFILE DATASET
    # ---------------------------------------------------------


    def profile_dataset_node(state: AnalyticsAgentState):
        dataframe = get_dataset(state)

        profile = profile_dataset(dataframe)
        profile = make_serializable(profile)

        return {
            "dataset_profile": profile,
            "analysis_status": "profiled",
        }

    # ---------------------------------------------------------
    # NODE 3: INDEX AND RETRIEVE RAG CONTEXT
    # ---------------------------------------------------------

    def retrieve_context_node(state: AnalyticsAgentState):
        dataframe = get_dataset(state)

        dataset_id = state["dataset_id"]
        dataset_path = state["dataset_path"]
        dataset_name = Path(dataset_path).name

        dataset_metadata = {
            "rows": int(dataframe.shape[0]),
            "columns": int(dataframe.shape[1]),
            "column_names": [
                str(column) for column in dataframe.columns
            ],
            "profile": state["dataset_profile"],
        }

        column_metadata = []

        for column in dataframe.columns:
            column_metadata.append({
                "name": str(column),
                "dtype": str(dataframe[column].dtype),
                "missing_values": int(
                    dataframe[column].isna().sum()
                ),
                "unique_values": int(
                    dataframe[column].nunique()
                ),
            })

        # Index dataset metadata once per dataset ID in this graph instance.
        if dataset_id not in indexed_datasets:
            documents = create_dataset_documents(
                dataset_name=dataset_name,
                dataset_metadata=dataset_metadata,
                column_metadata=column_metadata,
                dataset_id=dataset_id,
            )

            processed_documents = process_documents(documents)

            active_vector_store.add_documents(processed_documents)

            indexed_datasets.add(dataset_id)

        question = state["user_question"]

        retrieved_documents = retrieve_relevant_documents(
            vector_store=active_vector_store,
            query=question,
            k=top_k,
            dataset_id=dataset_id,
        )

        retrieved_context = format_retrieved_context(
            retrieved_documents
        )

        # Build conversation context from previous checkpointed messages.
        history_parts = []

        for message in state.get("messages", []):
            if isinstance(message, HumanMessage):
                role = "User"
            elif isinstance(message, AIMessage):
                role = "Assistant"
            else:
                role = "Message"

            history_parts.append(
                f"{role}: {message.content}"
            )

        conversation_context = "\n".join(history_parts)

        # Convert LangChain Documents to ordinary dictionaries.
        # This avoids placing document objects in checkpointed state.
        serializable_documents = []

        for document in retrieved_documents:
            serializable_documents.append({
                "page_content": str(document.page_content),
                "metadata": dict(document.metadata),
            })

        return {
            "retrieved_documents": serializable_documents,
            "retrieved_context": retrieved_context,
            "conversation_context": conversation_context,
            "analysis_status": "context_retrieved",
        }

    # ---------------------------------------------------------
    # NODE 4: PLAN AND EXECUTE ANALYSIS
    # ---------------------------------------------------------

    def execute_analysis_node(state: AnalyticsAgentState):
        dataframe = get_dataset(state)

        # Tools share the working DataFrame created by this tool factory.
        tools = create_analytics_tools(dataframe)

        # Supply RAG context and conversation history separately as context.
        context_parts = []

        if state.get("retrieved_context"):
            context_parts.append(
                state["retrieved_context"]
            )

        if state.get("conversation_context"):
            context_parts.append(
                "PREVIOUS CONVERSATION:\n"
                + state["conversation_context"]
            )

        planner_context = "\n\n".join(context_parts)

        routing_result = route_analytics_question(
            llm=llm,
            question=state["user_question"],
            dataset_profile=state["dataset_profile"],
            tools=tools,
            retrieved_context=planner_context,
            approved_mutating_tools=set(
                state.get("approved_mutating_tools", [])
            ),
        )

        execution_report = routing_result["execution_report"]

        return {
            "analytics_plan": routing_result["plan"],
            "analysis_results": {
                "results": execution_report.get("results", []),
                "executed_tools": execution_report.get(
                    "executed_tools", []
                ),
            },
            "execution_report": execution_report,
            "analysis_status": execution_report.get(
                "status", "unknown"
            ),
        }

    # ---------------------------------------------------------
    # NODE 5: EXPLAIN RESULTS
    # ---------------------------------------------------------

    def explain_results_node(state: AnalyticsAgentState):
        explanation = generate_analysis_explanation(
            llm=llm,
            execution_report=state["execution_report"],
        )

        explanation_data = explanation.model_dump()

        return {
            "explanation": explanation_data,
            "analysis_status": explanation_data["status"],
        }

    # ---------------------------------------------------------
    # NODE 6: FINALIZE RESPONSE
    # ---------------------------------------------------------

    def finalize_response_node(state: AnalyticsAgentState):
        explanation = state["explanation"]

        response_parts = [
            explanation.get("summary", "")
        ]

        findings = explanation.get("findings", [])

        if findings:
            response_parts.append("\nFindings:")

            for finding in findings:
                if isinstance(finding, dict):
                    response_parts.append(
                        f"- {finding.get('finding', '')}"
                    )

                    evidence = finding.get("evidence")

                    if evidence:
                        response_parts.append(
                            f"  Evidence: {evidence}"
                        )

        limitations = explanation.get("limitations", [])

        if limitations:
            response_parts.append("\nLimitations:")

            for limitation in limitations:
                response_parts.append(
                    f"- {limitation}"
                )

        final_response = "\n".join(
            part for part in response_parts if part
        )

        return {
            "final_response": final_response,
            "messages": [
                HumanMessage(content=state["user_question"]),
                AIMessage(content=final_response),
            ],
        }

    # ---------------------------------------------------------
    # BUILD LANGGRAPH
    # ---------------------------------------------------------

    graph_builder = StateGraph(AnalyticsAgentState)

    graph_builder.add_node(
        "load_dataset",
        load_dataset_node,
    )

    graph_builder.add_node(
        "profile_dataset",
        profile_dataset_node,
    )

    graph_builder.add_node(
        "retrieve_context",
        retrieve_context_node,
    )

    graph_builder.add_node(
        "execute_analysis",
        execute_analysis_node,
    )

    graph_builder.add_node(
        "explain_results",
        explain_results_node,
    )

    graph_builder.add_node(
        "finalize_response",
        finalize_response_node,
    )

    graph_builder.add_edge(START, "load_dataset")
    graph_builder.add_edge("load_dataset", "profile_dataset")
    graph_builder.add_edge("profile_dataset", "retrieve_context")
    graph_builder.add_edge("retrieve_context", "execute_analysis")
    graph_builder.add_edge("execute_analysis", "explain_results")
    graph_builder.add_edge("explain_results", "finalize_response")
    graph_builder.add_edge("finalize_response", END)

    memory = (
        checkpointer
        if checkpointer is not None
        else MemorySaver()
    )

    return graph_builder.compile(
        checkpointer=memory
    )
