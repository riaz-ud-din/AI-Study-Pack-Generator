"""
AI Study Pack Generator — Multi-stage AI workflow
Development: Google Colab
UI and deployment: Streamlit Community Cloud

Run locally / in Colab:
    streamlit run app.py

Required secret:
    GROQ_API_KEY
Optional secret:
    GROQ_MODEL = "openai/gpt-oss-120b"
"""

import json
import os
import re
import time
from datetime import datetime

import streamlit as st
from groq import Groq


DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_RETRIES = 2


# ---------------------------------------------------------------------
# Configuration and API helpers
# ---------------------------------------------------------------------

def get_api_key():
    """Get the API key from environment variables or Streamlit secrets."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        return key

    try:
        key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        if key:
            return key
    except Exception:
        pass

    # Optional Google Colab development support.
    try:
        from google.colab import userdata
        return str(userdata.get("GROQ_API_KEY") or "").strip()
    except Exception:
        return ""


def get_client():
    key = get_api_key()
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to Streamlit Secrets or "
            "set it as an environment variable. Never commit the key to GitHub."
        )
    return Groq(api_key=key, timeout=120.0, max_retries=1)


def call_model(messages, max_tokens=5000, temperature=0.3):
    """Call Groq with bounded retries and useful errors."""
    client = get_client()
    last_error = None

    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=DEFAULT_MODEL,
                messages=messages,
                temperature=temperature,
                max_completion_tokens=max_tokens,
            )
            text = response.choices[0].message.content
            if not text or not text.strip():
                raise ValueError("The model returned an empty response.")
            return text.strip()
        except Exception as exc:
            last_error = exc
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)

    raise RuntimeError(
        f"Groq request failed after {MAX_RETRIES} attempts: {last_error}"
    )


def extract_json(raw_text):
    """Parse JSON, tolerating Markdown fences and surrounding commentary."""
    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Recover the first complete JSON object from a response with extra text.
    start = text.find("{")
    if start >= 0:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            else:
                if char == '"':
                    in_string = True
                elif char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        parsed = json.loads(text[start:index + 1])
                        if isinstance(parsed, dict):
                            return parsed
                        break

    raise ValueError("The AI response was not valid JSON.")


def call_json_stage(stage_name, instructions, context, required_keys, max_tokens=5000):
    """Generate and validate a JSON stage result; retry once on invalid output."""
    base_messages = [
        {
            "role": "system",
            "content": (
                "You are a careful educational AI workflow agent. Follow the stage "
                "instructions exactly. Return one valid JSON object only: no Markdown "
                "fences, no commentary, and no trailing commas. Use the requested keys."
            ),
        },
        {
            "role": "user",
            "content": (
                f"STAGE: {stage_name}\n\n"
                f"INSTRUCTIONS:\n{instructions}\n\n"
                f"SHARED WORKFLOW CONTEXT:\n{json.dumps(context, ensure_ascii=False, indent=2)}"
            ),
        },
    ]

    last_error = None
    for attempt in range(MAX_RETRIES):
        messages = list(base_messages)
        if attempt:
            messages.append({
                "role": "user",
                "content": (
                    "Your previous response could not be parsed or did not contain all "
                    f"required keys: {required_keys}. Correct it and return valid JSON only."
                ),
            })
        raw = call_model(messages, max_tokens=max_tokens)
        try:
            data = extract_json(raw)
            missing = [key for key in required_keys if key not in data]
            if missing:
                raise ValueError(f"Missing required JSON keys: {missing}")
            return data
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"{stage_name} output validation failed: {last_error}")


# ---------------------------------------------------------------------
# The five AI workflow stages
# ---------------------------------------------------------------------

def stage_planning(profile):
    instructions = """
Create a personalized learning plan for the student.
Return this JSON structure:
{
  "topic_interpretation": "the scope you will cover",
  "learning_objectives": ["..."],
  "prerequisites": ["..."],
  "modules": [
    {
      "module": "Module title",
      "objectives": ["..."],
      "topics": ["..."],
      "estimated_time": "..."
    }
  ],
  "daily_schedule": [
    {"day": "Day 1", "focus": "...", "activities": ["..."]}
  ],
  "success_criteria": ["..."]
}
Requirements:
- Respect the student's level, purpose, duration, and available daily hours.
- Order modules by prerequisite and increasing complexity.
- Include practical learning activities and revision.
- Keep the schedule realistic for the requested duration.
- If the topic is broad, explicitly prioritize core concepts.
"""
    return call_json_stage(
        "Planning Agent", instructions, {"student_profile": profile},
        ["topic_interpretation", "learning_objectives", "modules", "daily_schedule"],
        max_tokens=3500,
    )


def stage_content(profile, plan):
    instructions = """
Create the educational content using the supplied learning plan.
Return this JSON structure:
{
  "notes_markdown": "Detailed Markdown notes, with headings and examples",
  "key_concepts": ["important concept: short explanation"],
  "glossary": [{"term": "...", "definition": "..."}],
  "worked_examples": [{"title": "...", "explanation": "..."}]
}
Requirements:
- Cover the learning objectives and modules in the plan.
- Adapt language and depth to the student level.
- Include examples, analogies, formulas or code snippets where relevant.
- Explain technical vocabulary and avoid unsupported claims.
- Do not invent citations, sources, or references.
"""
    return call_json_stage(
        "Content Generation Agent", instructions,
        {"student_profile": profile, "learning_plan": plan},
        ["notes_markdown", "key_concepts", "glossary"],
        max_tokens=6000,
    )


def stage_assessment(profile, plan, content):
    instructions = """
Create assessment materials strictly aligned with the plan and notes.
Return this JSON structure:
{
  "flashcards": [{"question": "...", "answer": "..."}],
  "mcqs": [
    {
      "question": "...",
      "options": {"A": "...", "B": "...", "C": "...", "D": "..."},
      "correct_answer": "A",
      "explanation": "..."
    }
  ],
  "short_answer_questions": [
    {"question": "...", "model_answer": "..."}
  ],
  "practical_tasks": ["..."]
}
Requirements:
- Create 10 to 15 flashcards, 10 MCQs, and 5 short-answer questions.
- Each MCQ must have exactly four options and one correct answer (A, B, C, or D).
- Explanations must justify the answer.
- Match the selected difficulty and study purpose.
- Test understanding and application, not only memorization.
- Do not test concepts absent from the supplied learning plan or notes.
"""
    return call_json_stage(
        "Assessment Agent", instructions,
        {"student_profile": profile, "learning_plan": plan, "study_content": content},
        ["flashcards", "mcqs", "short_answer_questions"],
        max_tokens=5500,
    )


def stage_review(profile, plan, content, assessment):
    instructions = """
Act as an independent educational quality reviewer. Review the plan, notes,
glossary, flashcards, MCQs, and short-answer questions.
Return this JSON structure:
{
  "overall_score": 0,
  "decision": "pass or revise",
  "strengths": ["..."],
  "issues": [
    {"severity": "high/medium/low", "area": "...", "problem": "...", "recommended_fix": "..."}
  ],
  "coverage_gaps": ["..."],
  "assessment_checks": {
    "mcq_count": 0,
    "invalid_mcqs": ["describe any MCQ with missing options, invalid answer, or ambiguity"],
    "alignment_concerns": ["..."]
  },
  "refinement_instructions": ["specific instructions for the refinement agent"]
}
Requirements:
- Score from 0 to 100.
- Check alignment with the student profile and learning objectives.
- Check coverage, clarity, duplication, level, realism, and assessment validity.
- Do not claim external fact-checking or web research was performed.
- Be specific. If no issue is found, use an empty list.
- Set decision to revise if there are important issues.
"""
    return call_json_stage(
        "Review Agent", instructions,
        {
            "student_profile": profile,
            "learning_plan": plan,
            "study_content": content,
            "assessment_materials": assessment,
        },
        ["overall_score", "decision", "strengths", "issues", "refinement_instructions"],
        max_tokens=3500,
    )


def stage_refinement(profile, plan, content, assessment, review):
    """Final agent applies review findings and returns a complete Markdown pack."""
    context = {
        "student_profile": profile,
        "learning_plan": plan,
        "study_content": content,
        "assessment_materials": assessment,
        "review_report": review,
    }
    instructions = """
Produce the final, corrected, complete study pack in Markdown.
You are the refinement agent. Use the review report as a checklist and correct
the identified weaknesses. Preserve accurate useful content; do not blindly
change content that the reviewer found sound.

Include these sections:
1. Study pack overview and learning outcomes
2. Personalized learning roadmap, modules, and daily schedule
3. Detailed study notes
4. Key concepts and glossary
5. Worked examples
6. Flashcards (question and answer)
7. Practice quiz (10 MCQs, options A-D, correct answer and explanation)
8. Short-answer questions with model answers
9. Practical tasks
10. Final revision strategy and study tips

Rules:
- Ensure the final pack is consistent with the student's level, purpose, duration,
  and daily study availability.
- Apply every relevant high-severity and medium-severity review fix.
- Fix malformed or ambiguous questions and ensure each MCQ has exactly one answer.
- Do not invent sources, citations, or claims of external verification.
- Use clear Markdown tables/lists where useful.
- Return the final study pack only, with no prefatory commentary.
"""
    messages = [
        {
            "role": "system",
            "content": (
                "You are the final refinement agent in a multi-stage educational AI workflow. "
                "Produce a polished, accurate, coherent study pack in Markdown."
            ),
        },
        {
            "role": "user",
            "content": (
                f"{instructions}\n\nFULL WORKFLOW CONTEXT:\n"
                f"{json.dumps(context, ensure_ascii=False, indent=2)}"
            ),
        },
    ]
    return call_model(messages, max_tokens=7500, temperature=0.25)


# ---------------------------------------------------------------------
# Workflow orchestration, rendering, and export
# ---------------------------------------------------------------------

def run_workflow(profile, progress_callback=None, existing_state=None):
    """
    Run stages in order. Completed outputs are retained in the returned state
    if a later stage fails.
    """
    state = existing_state or {}
    state.setdefault("profile", profile)
    state.setdefault("stages", {})
    state.setdefault("errors", [])

    stages = [
        ("planning", "1/5 · Planning", lambda: stage_planning(profile)),
        ("content", "2/5 · Content generation",
         lambda: stage_content(profile, state["stages"]["planning"])),
        ("assessment", "3/5 · Assessment",
         lambda: stage_assessment(
             profile, state["stages"]["planning"], state["stages"]["content"]
         )),
        ("review", "4/5 · Quality review",
         lambda: stage_review(
             profile,
             state["stages"]["planning"],
             state["stages"]["content"],
             state["stages"]["assessment"],
         )),
        ("refinement", "5/5 · Refinement",
         lambda: stage_refinement(
             profile,
             state["stages"]["planning"],
             state["stages"]["content"],
             state["stages"]["assessment"],
             state["stages"]["review"],
         )),
    ]

    for key, label, action in stages:
        if key in state["stages"]:
            continue
        if progress_callback:
            progress_callback(label)
        try:
            result = action()
            state["stages"][key] = result
            state["errors"] = [e for e in state["errors"] if e.get("stage") != key]
        except Exception as exc:
            state["errors"].append({
                "stage": key,
                "message": str(exc),
                "time": datetime.now().isoformat(timespec="seconds"),
            })
            state["failed_stage"] = key
            raise RuntimeError(f"{label} failed: {exc}") from exc

    state["completed"] = True
    state["failed_stage"] = None
    state["created_at"] = datetime.now().isoformat(timespec="seconds")
    return state


def to_markdown(state):
    """Return final refined pack when available."""
    return state.get("stages", {}).get("refinement", "")


def json_export(state):
    return json.dumps(state, ensure_ascii=False, indent=2)


def render_stage_summary(state):
    labels = [
        ("planning", "Planning Agent"),
        ("content", "Content Generation Agent"),
        ("assessment", "Assessment Agent"),
        ("review", "Review Agent"),
        ("refinement", "Refinement Agent"),
    ]
    for key, label in labels:
        data = state.get("stages", {}).get(key)
        with st.expander(f"{'✅' if data else '⏳'} {label}", expanded=(key == "review")):
            if not data:
                st.caption("This stage has not completed yet.")
            elif key == "planning":
                st.write("**Topic interpretation:**", data.get("topic_interpretation", ""))
                st.write("**Learning objectives**")
                st.write(data.get("learning_objectives", []))
                st.write("**Modules**")
                st.json(data.get("modules", []))
            elif key == "content":
                st.markdown(data.get("notes_markdown", ""))
                st.write("**Key concepts**")
                st.write(data.get("key_concepts", []))
            elif key == "assessment":
                st.metric("Flashcards", len(data.get("flashcards", [])))
                st.metric("MCQs", len(data.get("mcqs", [])))
                st.metric("Short-answer questions", len(data.get("short_answer_questions", [])))
                st.json(data)
            elif key == "review":
                score = data.get("overall_score", 0)
                st.metric("Review score", f"{score}/100")
                st.write("**Decision:**", data.get("decision", ""))
                st.write("**Strengths**")
                st.write(data.get("strengths", []))
                st.write("**Issues and recommended fixes**")
                st.json(data.get("issues", []))
                st.write("**Refinement instructions**")
                st.write(data.get("refinement_instructions", []))
            else:
                st.markdown(data if isinstance(data, str) else str(data))


# ---------------------------------------------------------------------
# Streamlit application
# ---------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="AI Study Pack Generator | Multi-Agent Workflow",
        page_icon="📚",
        layout="wide",
    )

    st.title("📚 AI Study Pack Generator")
    st.caption(
        "A five-stage AI workflow: planning → content → assessment → review → refinement"
    )

    with st.sidebar:
        st.header("Student profile")
        topic = st.text_input("Subject / topic", placeholder="e.g. Machine Learning")
        level = st.selectbox("Current knowledge level", ["Beginner", "Intermediate", "Advanced"])
        purpose = st.selectbox(
            "Study purpose",
            ["Exam preparation", "Learning a new skill", "University course",
             "Job interview", "Certification"],
        )
        duration = st.selectbox(
            "Preparation duration",
            ["3 days", "1 week", "2 weeks", "1 month", "2 months", "3 months"],
            index=2,
        )
        hours = st.selectbox(
            "Available study time",
            ["30 minutes/day", "1 hour/day", "2 hours/day", "3 hours/day", "4+ hours/day"],
            index=2,
        )
        difficulty = st.select_slider(
            "Preferred difficulty",
            options=["Easy", "Balanced", "Challenging"],
            value="Balanced",
        )
        extra = st.text_area(
            "Additional instructions",
            placeholder="e.g. Include Python examples and practical exercises",
        )

        generate = st.button(
            "🚀 Run AI workflow",
            type="primary",
            use_container_width=True,
        )
        resume = st.button(
            "↻ Resume incomplete workflow",
            use_container_width=True,
        )
        reset = st.button("Clear current study pack", use_container_width=True)

    if reset:
        for key in ("workflow_state", "profile", "last_error"):
            st.session_state.pop(key, None)
        st.rerun()

    if generate:
        if not topic.strip():
            st.warning("Please enter a subject or topic.")
        elif not get_api_key():
            st.error(
                "GROQ_API_KEY is missing. Configure it in Streamlit Secrets "
                "before running the workflow."
            )
        else:
            profile = {
                "topic": topic.strip(),
                "current_level": level,
                "purpose": purpose,
                "preparation_duration": duration,
                "available_study_time": hours,
                "preferred_difficulty": difficulty,
                "additional_instructions": extra.strip() or "None",
            }
            st.session_state["profile"] = profile
            st.session_state["workflow_state"] = {"profile": profile, "stages": {}, "errors": []}
            st.session_state.pop("last_error", None)

    should_resume = resume and bool(st.session_state.get("workflow_state"))
    if should_resume:
        st.session_state.pop("last_error", None)

    should_run = generate and bool(st.session_state.get("workflow_state"))
    if should_run or should_resume:
        state = st.session_state["workflow_state"]
        progress = st.progress(0, text="Preparing workflow...")
        status = st.empty()
        stage_order = ["planning", "content", "assessment", "review", "refinement"]

        def update_progress(label):
            done = sum(1 for item in stage_order if item in state.get("stages", {}))
            progress.progress(min(done / 5, 0.99), text=label)
            status.info(f"Running: {label}")

        try:
            result = run_workflow(
                state["profile"],
                progress_callback=update_progress,
                existing_state=state,
            )
            st.session_state["workflow_state"] = result
            progress.progress(1.0, text="All five stages completed.")
            status.success("Your study pack has been generated and refined.")
        except Exception as exc:
            st.session_state["workflow_state"] = state
            st.session_state["last_error"] = str(exc)
            progress.empty()
            status.error(str(exc))
            st.warning(
                "Completed stage outputs have been saved in this session. "
                "Fix the issue if needed, then select **Resume incomplete workflow**."
            )

    state = st.session_state.get("workflow_state")
    if state:
        stages = state.get("stages", {})
        completed_count = len(stages)
        st.subheader("Workflow progress")
        cols = st.columns(5)
        stage_names = [
            ("planning", "1. Planning"),
            ("content", "2. Content"),
            ("assessment", "3. Assessment"),
            ("review", "4. Review"),
            ("refinement", "5. Refinement"),
        ]
        for col, (key, label) in zip(cols, stage_names):
            with col:
                st.metric(label, "Complete" if key in stages else "Pending")

        st.progress(completed_count / 5)
        if state.get("errors"):
            with st.expander("Workflow errors", expanded=True):
                st.json(state["errors"])

        if "refinement" in stages:
            st.success("Final personalized study pack is ready.")
            final_pack = to_markdown(state)
            st.download_button(
                "⬇️ Download final study pack (.md)",
                data=final_pack,
                file_name="ai_study_pack.md",
                mime="text/markdown",
                type="primary",
            )
            st.download_button(
                "⬇️ Download complete workflow data (.json)",
                data=json_export(state),
                file_name="ai_study_pack_workflow.json",
                mime="application/json",
            )
            tab_final, tab_stages = st.tabs(["📘 Final study pack", "🔍 Agent outputs"])
            with tab_final:
                st.markdown(final_pack)
            with tab_stages:
                render_stage_summary(state)
        else:
            st.info(
                f"{completed_count} of 5 stages completed. "
                "Use **Resume incomplete workflow** to continue."
            )
            render_stage_summary(state)
    else:
        st.info("Complete your profile in the sidebar and select **Run AI workflow**.")
        st.markdown(
            """
            **The workflow creates:**
            - A personalized learning plan and daily schedule
            - Detailed notes, key concepts, glossary, and examples
            - Flashcards, MCQs, short-answer questions, and practical tasks
            - An independent quality review with actionable fixes
            - A refined, downloadable final study pack
            """
        )

    st.divider()
    st.caption(
        f"Groq model: {DEFAULT_MODEL} · Five sequential AI stages · "
        "Outputs are AI-generated and should be checked against trusted course materials."
    )


if __name__ == "__main__":
    main()
