
"""Streamlit frontend for the AI Analytics Agent."""

import sys
from pathlib import Path

# Ensure the project root is available for imports on Streamlit Cloud
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import hashlib
import logging
import uuid
from pathlib import Path

import streamlit as st

from src.agents.state import create_initial_state
from src.agents.workflow import create_analytics_graph
from src.ingestion.loader import load_dataset
from src.llm.langchain_client import create_langchain_client
from src.analytics.profiler import profile_dataset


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

    logger.info(
        "Dataset uploaded successfully: %s",
        uploaded_file.name,
    )

    return str(file_path)


# ---------------------------------------------------------
# CHAT DISPLAY
# ---------------------------------------------------------

def display_chat_history():
    """Display previous conversation messages."""

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("execution_report"):

                with st.expander("View analysis execution details"):
                    st.json(message["execution_report"])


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
