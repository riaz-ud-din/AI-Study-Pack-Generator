
import os
import streamlit as st

from workflow import LearningWorkflow


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Learning Roadmap Generator",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.main-header {
    font-size: 36px;
    font-weight: 800;
    text-align: center;
    margin-bottom: 5px;
}

.sub-header {
    text-align: center;
    color: gray;
    font-size: 16px;
    margin-bottom: 30px;
}

.stage-card {
    padding: 15px;
    border-radius: 10px;
    background-color: rgba(128, 128, 128, 0.08);
    margin-bottom: 10px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# SESSION STATE
# =====================================================

if "workflow_result" not in st.session_state:
    st.session_state.workflow_result = None

if "stage_status" not in st.session_state:
    st.session_state.stage_status = {}


# =====================================================
# API CONFIGURATION
# =====================================================

def get_api_key():

    # Streamlit Cloud Secrets
    try:
        api_key = st.secrets.get("GROQ_API_KEY", None)

        if api_key:
            return api_key

    except Exception:
        pass

    # Environment variable fallback
    return os.getenv("GROQ_API_KEY")


def get_model():

    try:
        return st.secrets.get(
            "GROQ_MODEL",
            os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        )
    except Exception:
        return os.getenv(
            "GROQ_MODEL",
            "openai/gpt-oss-120b"
        )


# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div class="main-header">🎓 AI-Powered Personalized Learning Generator</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-header">'
    'Your intelligent multi-agent learning assistant. '
    'Generate personalized study packs using a five-stage AI workflow.'
    '</div>',
    unsafe_allow_html=True
)


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("⚙️ About the Application")

    st.write(
        "This application uses five specialized AI agents "
        "to create personalized learning materials."
    )

    st.divider()

    st.subheader("AI Workflow")

    workflow_stages = [
        "1. Planning Agent",
        "2. Content Generation Agent",
        "3. Assessment Agent",
        "4. Review Agent",
        "5. Refinement Agent"
    ]

    for stage in workflow_stages:
        st.write(f"🔹 {stage}")

    st.divider()

    st.caption("Powered by Groq API and Streamlit")


# =====================================================
# USER INPUT SECTION
# =====================================================

st.header("📝 Create Your Personalized Study Pack")

st.write(
    "Provide your learning requirements. "
    "Our AI agents will generate a complete learning package."
)

with st.form("learning_form"):

    skill = st.text_input(
        "What skill or technology do you want to learn?",
        placeholder="e.g. Python, Machine Learning, AIoT, Data Science"
    )

    col1, col2 = st.columns(2)

    with col1:

        level = st.selectbox(
            "Your current knowledge level",
            [
                "Beginner",
                "Intermediate",
                "Good Knowledge"
            ]
        )

        duration = st.number_input(
            "Completion duration (weeks)",
            min_value=1,
            max_value=104,
            value=12,
            step=1
        )

    with col2:

        daily_hours = st.number_input(
            "Available study hours per day",
            min_value=0.5,
            max_value=16.0,
            value=2.0,
            step=0.5
        )

        study_days = st.selectbox(
            "Study days per week",
            [1, 2, 3, 4, 5, 6, 7],
            index=5
        )

    goals = st.text_area(
        "What do you want to achieve?",
        placeholder=(
            "Example: I want to become a practical "
            "Machine Learning Engineer and build real-world projects."
        ),
        height=110
    )

    preferences = st.text_area(
        "Additional learning preferences (optional)",
        placeholder=(
            "Example: Project-based learning, free resources, "
            "Python implementation, practical assignments."
        ),
        height=90
    )

    submit = st.form_submit_button(
        "🚀 Generate My Personalized Study Pack",
        use_container_width=True
    )


# =====================================================
# WORKFLOW EXECUTION
# =====================================================

if submit:

    if not skill.strip():
        st.error("Please enter a skill or technology.")
        st.stop()

    api_key = get_api_key()

    if not api_key:
        st.error(
            "Groq API key not found. "
            "Please configure GROQ_API_KEY in Streamlit Secrets."
        )
        st.stop()

    total_hours = duration * study_days * daily_hours

    profile = {
        "skill": skill.strip(),
        "current_level": level,
        "completion_duration_weeks": duration,
        "daily_study_hours": daily_hours,
        "study_days_per_week": study_days,
        "total_available_hours": total_hours,
        "learning_goals": goals.strip() or "Build practical knowledge.",
        "learning_preferences": preferences.strip() or "Balanced theoretical and practical learning."
    }

    st.session_state.workflow_result = None
    st.session_state.stage_status = {}

    st.divider()

    st.header("🤖 AI Workflow Execution")

    st.write(
        f"Generating your study pack for **{skill}**..."
    )

    progress_bar = st.progress(0)

    status_text = st.empty()

    stage_placeholder = st.empty()

    stages = [
        "Planning",
        "Content Generation",
        "Assessment",
        "Review",
        "Refinement"
    ]

    def update_progress(index, stage_name, status):

        st.session_state.stage_status[stage_name] = status

        completed_count = sum(
            1 for value in st.session_state.stage_status.values()
            if value == "completed"
        )

        progress_bar.progress(completed_count / len(stages))

        if status == "running":
            status_text.info(
                f"⏳ Stage {index + 1}/5: {stage_name} is running..."
            )

        elif status == "completed":
            status_text.success(
                f"✅ Stage {index + 1}/5: {stage_name} completed!"
            )

        elif status == "failed":
            status_text.error(
                f"❌ Stage {index + 1}/5: {stage_name} failed."
            )

        with stage_placeholder.container():

            for name in stages:

                current_status = st.session_state.stage_status.get(
                    name,
                    "pending"
                )

                if current_status == "completed":
                    st.write(f"✅ {name}")

                elif current_status == "running":
                    st.write(f"🔄 {name}")

                elif current_status == "failed":
                    st.write(f"❌ {name}")

                else:
                    st.write(f"⏳ {name}")

    try:

        workflow = LearningWorkflow(
            api_key=api_key,
            model=get_model(),
            max_retries=2
        )

        with st.spinner("AI agents are working..."):

            result = workflow.run_workflow(
                profile=profile,
                total_hours=total_hours,
                progress_callback=update_progress
            )

        st.session_state.workflow_result = result

        if result["success"]:

            progress_bar.progress(1.0)

            status_text.success(
                "🎉 All five AI workflow stages completed successfully!"
            )

        else:

            st.error(
                f"Workflow failed: {result['error']}"
            )

            st.info(
                "Completed stage outputs are retained below for debugging."
            )

    except Exception as error:

        st.error(f"Application error: {error}")


# =====================================================
# DISPLAY RESULTS
# =====================================================

result = st.session_state.workflow_result

if result:

    st.divider()

    if result["success"]:

        st.header("🎓 Your Personalized Study Pack")

        st.success(
            "Your personalized study pack has been generated!"
        )

        final_pack = result["final_study_pack"]

        # Download button
        st.download_button(
            label="📥 Download Complete Study Pack",
            data=final_pack,
            file_name="personalized_study_pack.md",
            mime="text/markdown",
            use_container_width=True
        )

        st.divider()

        # Final study pack
        st.markdown(final_pack)

        st.divider()

        # Individual workflow outputs
        st.header("🔍 AI Workflow Details")

        st.write(
            "Explore the output generated by each individual AI agent."
        )

        for stage_name, output in result["stage_outputs"].items():

            with st.expander(
                f"🤖 {stage_name}",
                expanded=False
            ):

                st.markdown(output)

        # Context information
        with st.expander("🧠 Workflow Context Information"):

            st.write(
                "The shared context contains the learner profile "
                "and all intermediate AI outputs."
            )

            st.json({
                "profile": result["context"]["profile"],
                "available_hours": result["context"]["total_hours"],
                "completed_stages": list(
                    result["stage_outputs"].keys()
                )
            })

    else:

        st.error("The workflow did not complete.")

        st.write(result["error"])

        if result.get("stage_outputs"):

            st.subheader("Completed Stage Outputs")

            for stage_name, output in result["stage_outputs"].items():

                with st.expander(stage_name):

                    st.markdown(output)


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    "<center>Built with ❤️ using Python, Streamlit and Groq AI</center>",
    unsafe_allow_html=True
)
