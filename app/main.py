
"""Streamlit frontend for the AI Analytics Agent."""

import sys
from pathlib import Path

# Ensure the project root is available for imports on Streamlit Cloud
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import hashlib
import json
import logging
import uuid
from pathlib import Path

import plotly.io as pio
import streamlit as st

from src.agents.state import create_initial_state
from src.agents.workflow import create_analytics_graph
from src.ingestion.loader import load_dataset
from src.llm.langchain_client import create_langchain_client
from src.analytics.profiler import profile_dataset
from src.analytics.cleaning_approval import (
    parse_imputation_request,
    preview_imputation,
    apply_approved_imputation,
)


# ---------------------------------------------------------
# LOGGING CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "application.log"

LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_FILE,
            encoding="utf-8",
        ),
        logging.StreamHandler(),
    ],
    force=True,
)

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

logger = logging.getLogger("analytics_agent.application")

logger.info("AI Analytics Copilot application started.")


UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

SUPPORTED_FORMATS = ["csv", "xlsx", "xls", "parquet"]


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="AI Analytics Copilot",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------

def initialize_session_state():

    defaults = {
        "dataset_path": None,
        "dataset_name": None,
        "dataset_signature": None,
        "thread_id": str(uuid.uuid4()),
        "conversation_started": False,
        "chat_history": [],
        "pending_imputation": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_session_state()


# ---------------------------------------------------------
# CACHED RESOURCES
# ---------------------------------------------------------

@st.cache_resource(show_spinner="Initializing AI analytics agent...")
def get_analytics_graph():
    """Initialize the LangChain client and LangGraph workflow."""

    logger.info("Initializing analytics agent graph.")

    client = create_langchain_client()

    graph = create_analytics_graph(
        llm=client.llm,
    )

    logger.info("Analytics agent graph initialized successfully.")

    return graph


@st.cache_data(show_spinner=False)
def get_dataset_preview(dataset_path):
    """Load a dataset for displaying its overview."""

    return load_dataset(dataset_path)


@st.cache_data(show_spinner="Profiling dataset...")
def get_dataset_profile(dataset_path):
    """Generate dataset profile using the existing analytics engine."""

    dataframe = load_dataset(dataset_path)

    return profile_dataset(dataframe)


# ---------------------------------------------------------
# DATASET UPLOAD
# ---------------------------------------------------------

def save_uploaded_dataset(uploaded_file):
    """Save an uploaded dataset inside the ignored upload folder."""

    file_bytes = uploaded_file.getvalue()

    signature = hashlib.sha256(file_bytes).hexdigest()

    if signature == st.session_state.dataset_signature:
        logger.info(
            "Existing dataset reused: %s",
            uploaded_file.name,
        )
        return st.session_state.dataset_path

    extension = Path(uploaded_file.name).suffix.lower()

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    file_path = UPLOAD_DIR / f"{signature[:20]}{extension}"

    file_path.write_bytes(file_bytes)

    # A new dataset gets a fresh conversation.
    st.session_state.dataset_path = str(file_path)
    st.session_state.dataset_name = uploaded_file.name
    st.session_state.dataset_signature = signature
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.conversation_started = False
    st.session_state.chat_history = []
    st.session_state.pending_imputation = None

    logger.info(
        "Dataset uploaded successfully: %s",
        uploaded_file.name,
    )

    return str(file_path)


# ---------------------------------------------------------
# VISUALIZATION RENDERING
# ---------------------------------------------------------

CHART_TOOL_NAMES = {
    "numerical_distribution_chart",
    "categorical_distribution_chart",
    "correlation_heatmap",
    "time_series_plot",
    "grouped_aggregation_bar_chart",
}


def render_execution_visualizations(execution_report, key_prefix="analysis"):
    """Render Plotly figures returned by successful visualization tools.

    Visualization tools return ``figure.to_json()``. The tool executor
    stores that value in execution_report["results"][...]["result"].
    Only explicitly registered visualization tools are rendered.
    """

    if not isinstance(execution_report, dict):
        return

    results = execution_report.get("results", [])

    if not isinstance(results, list):
        return

    rendered_count = 0

    for index, item in enumerate(results):
        if not isinstance(item, dict):
            continue

        if item.get("status") != "success":
            continue

        tool_name = item.get("tool_name")
        if tool_name not in CHART_TOOL_NAMES:
            continue

        chart_payload = item.get("result")
        if not chart_payload:
            st.warning(
                f"The {tool_name} tool succeeded but returned no chart data."
            )
            continue

        try:
            if isinstance(chart_payload, str):
                # Plotly's JSON representation is stored as a string by the
                # analytics tool and preserved by the execution report.
                figure = pio.from_json(chart_payload)
            elif isinstance(chart_payload, dict):
                figure = pio.from_json(
                    json.dumps(chart_payload, ensure_ascii=False)
                )
            else:
                raise TypeError(
                    "Chart result must be a Plotly JSON string or object."
                )

            st.plotly_chart(
                figure,
                use_container_width=True,
                key=f"{key_prefix}_{index}_{tool_name}",
            )
            rendered_count += 1

        except Exception:
            logger.exception(
                "Could not render visualization returned by %s.",
                tool_name,
            )
            st.warning(
                f"The {tool_name} tool completed, but its chart could not "
                "be displayed. See the application log for details."
            )

    if rendered_count:
        logger.info(
            "Rendered %d Plotly visualization(s).",
            rendered_count,
        )


# ---------------------------------------------------------
# CHAT DISPLAY
# ---------------------------------------------------------

def display_chat_history():
    """Display previous conversation messages."""

    for message_index, message in enumerate(st.session_state.chat_history):

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("execution_report"):
                render_execution_visualizations(
                    message["execution_report"],
                    key_prefix=f"history_{message_index}",
                )

            if message.get("execution_report"):

                with st.expander("View analysis execution details"):
                    st.json(message["execution_report"])


# ---------------------------------------------------------
# EXPLICIT CLEANING APPROVAL
# ---------------------------------------------------------

def render_pending_imputation():
    """Show a read-only preview and require a separate approval click."""
    pending = st.session_state.get("pending_imputation")
    if not pending:
        return

    st.warning("A data-cleaning operation is waiting for your approval.")
    st.markdown(
        f"**Operation:** Fill actual missing values in "
        f"`{pending['column']}` using the **{pending['method']}**."
    )
    st.write(f"**Replacement value:** `{pending['fill_value']}`")
    st.write(f"**Cells to be filled:** {pending['cells_to_fill']:,}")
    st.caption(
        "Only actual nulls in this one column will be changed. "
        "Placeholder strings and every other column will remain untouched."
    )

    approve_col, reject_col = st.columns(2)
    with approve_col:
        approve = st.button(
            "Approve and apply",
            type="primary",
            use_container_width=True,
            key="approve_pending_imputation",
        )
    with reject_col:
        reject = st.button(
            "Reject",
            use_container_width=True,
            key="reject_pending_imputation",
        )

    if reject:
        st.session_state.pending_imputation = None
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": "The proposed cleaning operation was rejected. No data was changed.",
        })
        st.rerun()

    if approve:
        try:
            if pending["dataset_signature"] != st.session_state.dataset_signature:
                raise ValueError(
                    "The active dataset changed after preview. Please request a new preview."
                )

            source_df = load_dataset(st.session_state.dataset_path)
            cleaned_df, report = apply_approved_imputation(
                source_df,
                pending["preview"],
            )

            output_dir = UPLOAD_DIR
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / (
                f"cleaned_{uuid.uuid4().hex[:12]}.parquet"
            )
            cleaned_df.to_parquet(output_path, index=False)

            # Keep dataset_signature tied to the original uploaded file so
            # Streamlit's persistent uploader does not overwrite the cleaned
            # active dataset on the next rerun.
            st.session_state.dataset_path = str(output_path)
            st.session_state.dataset_name = output_path.name
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.conversation_started = False
            st.session_state.pending_imputation = None
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": (
                    f"Approved cleaning completed. Filled "
                    f"{report['cells_filled']:,} missing value(s) in "
                    f"`{report['column']}` with `{report['fill_value']}`. "
                    f"Remaining missing values in that column: "
                    f"{report['remaining_missing_in_column']}. "
                    "The original uploaded file was preserved; the cleaned "
                    "dataset is now active."
                ),
            })

            get_dataset_preview.clear()
            get_dataset_profile.clear()
            st.success("Cleaning applied. The cleaned dataset is now active.")
            st.rerun()

        except Exception as error:
            st.error(f"Could not apply the approved operation: {error}")


# ---------------------------------------------------------
# MAIN HEADER
# ---------------------------------------------------------

st.title("📊 AI Analytics Copilot")

st.caption(
    "Upload your dataset, ask analytical questions, "
    "and receive AI-powered insights backed by Python analytics."
)

st.divider()


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

with st.sidebar:

    st.header("Dataset")

    uploaded_file = st.file_uploader(
        "Upload your dataset",
        type=SUPPORTED_FORMATS,
        help="Supported formats: CSV, XLSX, XLS and Parquet.",
    )

    if uploaded_file is not None:

        try:

            save_uploaded_dataset(uploaded_file)

            st.success("Dataset uploaded successfully.")

            st.write(
                f"**File:** {st.session_state.dataset_name}"
            )

        except Exception as error:

            logger.exception("Dataset upload failed.")

            st.error(f"Dataset upload failed: {error}")

    st.divider()

    st.subheader("Supported capabilities")

    st.markdown(
        """
        - Dataset profiling
        - Exploratory data analysis
        - Statistical testing
        - Correlation analysis
        - Data cleaning
        - Missing-value handling
        - Outlier analysis
        - Data visualization
        - Natural-language analytics
        """
    )

    st.divider()

    if st.button("Clear conversation", use_container_width=True):

        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.conversation_started = False
        st.session_state.chat_history = []
        st.session_state.pending_imputation = None

        logger.info("Conversation history cleared.")

        st.rerun()


# ---------------------------------------------------------
# DATASET OVERVIEW
# ---------------------------------------------------------

dataset_path = st.session_state.dataset_path

if dataset_path:

    st.subheader("Dataset Overview")

    try:

        dataframe = get_dataset_preview(dataset_path)

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Rows", f"{dataframe.shape[0]:,}")

        with col2:
            st.metric("Columns", f"{dataframe.shape[1]:,}")

        with col3:
            st.metric(
                "Missing Values",
                f"{int(dataframe.isna().sum().sum()):,}",
            )

        with col4:
            st.metric(
                "Duplicate Rows",
                f"{int(dataframe.duplicated().sum()):,}",
            )

        # Dataset preview
        with st.expander("Preview dataset", expanded=True):

            st.dataframe(
                dataframe.head(20),
                use_container_width=True,
            )

        # Column information
        with st.expander("Column information"):

            column_information = dataframe.dtypes.astype(str)

            st.dataframe(
                column_information.rename("Data Type"),
                use_container_width=True,
            )

    except Exception as error:

        logger.exception("Dataset preview failed.")

        st.error(f"Could not load dataset preview: {error}")

        st.stop()

    # -----------------------------------------------------
    # DATASET PROFILING AND STATISTICS
    # -----------------------------------------------------

    st.divider()

    st.subheader("Dataset Profiling & Statistics")

    try:

        profile = get_dataset_profile(dataset_path)

        # Complete profile
        with st.expander("Complete Dataset Profile", expanded=True):

            st.json(profile)

        # Missing value analysis
        with st.expander("Missing Value Analysis"):

            missing_report = dataframe.isna().sum()

            missing_report = missing_report[
                missing_report > 0
            ]

            if missing_report.empty:

                st.success("No missing values detected.")

            else:

                missing_df = missing_report.reset_index()

                missing_df.columns = [
                    "Column",
                    "Missing Values",
                ]

                missing_df["Missing Percentage (%)"] = (
                    missing_df["Missing Values"]
                    / len(dataframe) * 100
                ).round(2)

                st.dataframe(
                    missing_df,
                    use_container_width=True,
                    hide_index=True,
                )

        # Descriptive statistics
        with st.expander("Descriptive Statistics"):

            descriptive_statistics = dataframe.describe(
                include="all"
            ).T

            st.dataframe(
                descriptive_statistics,
                use_container_width=True,
            )

        # Column type distribution
        with st.expander("Column Type Distribution"):

            type_counts = (
                dataframe.dtypes.astype(str)
                .value_counts()
                .rename_axis("Data Type")
                .reset_index(name="Column Count")
            )

            st.dataframe(
                type_counts,
                use_container_width=True,
                hide_index=True,
            )

    except Exception as error:

        logger.exception("Dataset profiling failed.")

        st.error(
            f"Dataset profiling failed: {error}"
        )

else:

    st.info(
        "Upload a CSV, Excel or Parquet dataset from the sidebar "
        "to start your analysis."
    )


st.divider()


# ---------------------------------------------------------
# ANALYTICS CHAT
# ---------------------------------------------------------

st.subheader("Ask Your Dataset")

if dataset_path:

    display_chat_history()
    render_pending_imputation()

    if st.session_state.pending_imputation:
        user_question = None
        st.caption("Approve or reject the pending cleaning operation before asking another question.")
    else:
        user_question = st.chat_input(
            "Ask a question about your dataset..."
        )

    if user_question:

        logger.info("New analytics question received.")

        st.session_state.chat_history.append({
            "role": "user",
            "content": user_question,
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        # Handle explicit single-column imputation through a deterministic
        # preview-and-approval path. No mutating tool is called at preview time.
        try:
            request = parse_imputation_request(
                user_question,
                list(get_dataset_preview(dataset_path).columns),
            )
            if request:
                current_df = get_dataset_preview(dataset_path)
                preview = preview_imputation(
                    current_df,
                    request["column"],
                    request["method"],
                )
                st.session_state.pending_imputation = {
                    "column": request["column"],
                    "method": request["method"],
                    "fill_value": preview["fill_value"],
                    "cells_to_fill": preview["cells_to_fill"],
                    "preview": preview,
                    "dataset_signature": st.session_state.dataset_signature,
                }
                assistant_text = (
                    f"**Preview only — no changes have been made.**\n\n"
                    f"Column: `{preview['column']}`\n\n"
                    f"Method: {preview['method']}\n\n"
                    f"Replacement value: `{preview['fill_value']}`\n\n"
                    f"Actual missing cells to fill: {preview['cells_to_fill']:,}. "
                    "Approve or reject the operation below."
                )
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": assistant_text,
                })
                st.rerun()
        except Exception as preview_error:
            preview_failure = (
                f"Could not prepare the requested cleaning preview: {preview_error}"
            )
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": preview_failure,
            })
            st.rerun()

        with st.chat_message("assistant"):

            try:

                with st.spinner("Analyzing your dataset..."):

                    graph = get_analytics_graph()

                    config = {
                        "configurable": {
                            "thread_id": st.session_state.thread_id,
                        }
                    }

                    # First question: initialize graph state.
                    if not st.session_state.conversation_started:

                        initial_state = create_initial_state(
                            user_question=user_question,
                            dataset_path=dataset_path,
                            conversation_id=st.session_state.thread_id,
                        )

                        result = graph.invoke(
                            initial_state,
                            config=config,
                        )

                        st.session_state.conversation_started = True

                    # Follow-up: reuse checkpointed conversation.
                    else:

                        result = graph.invoke(
                            {
                                "user_question": user_question,
                            },
                            config=config,
                        )

                    response = result.get(
                        "final_response",
                        "The agent did not return a response.",
                    )

                    execution_report = result.get(
                        "execution_report",
                        {},
                    )

                logger.info("Analytics question processed successfully.")

                st.markdown(response)

                if execution_report:
                    render_execution_visualizations(
                        execution_report,
                        key_prefix=f"current_{len(st.session_state.chat_history)}",
                    )

                if execution_report:
                    with st.expander("View analysis execution details"):
                        st.json(execution_report)

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": response,
                    "execution_report": execution_report,
                })

            except Exception as error:

                logger.exception("Analytics question processing failed.")

                error_message = f"Analysis failed: {error}"

                st.error(error_message)

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": error_message,
                })

else:

    st.caption(
        "Your analytics chat will become available after uploading a dataset."
    )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    "AI Analytics Copilot | Powered by Python, LangChain, "
    "LangGraph, RAG and statistical analytics."
)
