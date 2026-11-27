
"""LangGraph workflow with conditional routing and conversation memory."""

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.messages import HumanMessage, AIMessage

from src.agents.state import AnalyticsAgentState
from src.llm.chains import create_question_understanding_chain


def classify_question(question: str) -> str:
    """Classify a question into a supported analytical category."""

    text = question.lower()

    cleaning_keywords = [
        "clean", "cleaning", "impute", "fill missing",
        "remove duplicates", "outliers",
        "invalid values", "handle missing",
        "replace missing", "drop missing",
        "fix missing"
    ]

    statistical_keywords = [
        "correlation", "correlated", "relationship",
        "hypothesis", "significance", "p-value",
        "anova", "t-test", "chi-square",
        "statistical", "compare groups"
    ]

    eda_keywords = [
        "distribution", "histogram", "visualize",
        "visualization", "patterns", "trends",
        "explore", "eda", "chart", "plot"
    ]

    profiling_keywords = [
        "missing values", "null values", "duplicates",
        "data types", "dataset structure",
        "profile", "columns", "rows", "overview"
    ]

    if any(keyword in text for keyword in cleaning_keywords):
        return "cleaning"

    if any(keyword in text for keyword in statistical_keywords):
        return "statistics"

    if any(keyword in text for keyword in eda_keywords):
        return "eda"

    if any(keyword in text for keyword in profiling_keywords):
        return "profiling"

    return "general"


def route_analysis(state: AnalyticsAgentState) -> str:
    """Select the next workflow node based on analysis type."""

    return state["analysis_type"]


def create_analytics_graph(llm):
    """Build a conditional LangGraph workflow with memory."""

    question_chain = create_question_understanding_chain(llm)

    # NODE 1: Understand the question using conversation history.
    def understand_question(state: AnalyticsAgentState):

        question = state["user_question"]

        conversation_history = state.get("messages", [])

        interpretation = question_chain.invoke({
            "question": question,
            "conversation_history": conversation_history
        })

        analysis_type = classify_question(question)

        return {
            "analysis_plan": interpretation,
            "analysis_type": analysis_type,
            "analysis_status": "understood",
            "messages": [
                HumanMessage(content=question)
            ]
        }

    # NODE 2: Prepare the response.
    def prepare_route_response(state: AnalyticsAgentState):

        analysis_type = state["analysis_type"]

        descriptions = {
            "eda": "Exploratory Data Analysis",
            "statistics": "Statistical Analysis",
            "profiling": "Dataset Profiling",
            "cleaning": "Data Cleaning",
            "general": "General Assistance"
        }

        response = (
            f"Question: {state['user_question']}\n\n"
            f"Detected task category: {analysis_type}\n"
            f"Detected task: {descriptions[analysis_type]}\n\n"
            f"Question interpretation: {state['analysis_plan']}\n\n"
            "The analytical task has been identified. "
            "Actual dataset execution will be connected in the "
            "tool-calling stage."
        )

        return {
            "final_response": response,
            "analysis_status": "planned",
            "messages": [
                AIMessage(content=response)
            ]
        }

    # BUILD GRAPH.
    graph_builder = StateGraph(AnalyticsAgentState)

    graph_builder.add_node(
        "understand_question",
        understand_question
    )

    graph_builder.add_node("eda", prepare_route_response)
    graph_builder.add_node("statistics", prepare_route_response)
    graph_builder.add_node("profiling", prepare_route_response)
    graph_builder.add_node("cleaning", prepare_route_response)
    graph_builder.add_node("general", prepare_route_response)

    graph_builder.add_edge(START, "understand_question")

    graph_builder.add_conditional_edges(
        "understand_question",
        route_analysis,
        {
            "eda": "eda",
            "statistics": "statistics",
            "profiling": "profiling",
            "cleaning": "cleaning",
            "general": "general"
        }
    )

    for node_name in [
        "eda",
        "statistics",
        "profiling",
        "cleaning",
        "general"
    ]:
        graph_builder.add_edge(node_name, END)

    # CHECKPOINTING: Preserve state between requests.
    memory = MemorySaver()

    return graph_builder.compile(
        checkpointer=memory
    )
