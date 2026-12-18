
import os
import time
from typing import Callable, Dict, Any, Optional

from groq import Groq


class LearningWorkflow:
    """
    Five-stage AI workflow:
    1. Planning
    2. Content Generation
    3. Assessment
    4. Review
    5. Refinement
    """

    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-oss-120b",
        max_retries: int = 2
    ):
        if not api_key:
            raise ValueError("Groq API key is missing.")

        self.client = Groq(api_key=api_key)
        self.model = model
        self.max_retries = max_retries

        self.context = {}
        self.stage_outputs = {}

    # -------------------------------------------------
    # SHARED AI CALL FUNCTION
    # -------------------------------------------------

    def call_ai(self, system_prompt, user_prompt):

        for attempt in range(self.max_retries + 1):

            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": user_prompt
                        }
                    ],
                    temperature=0.5,
                    max_completion_tokens=6000
                )

                result = response.choices[0].message.content

                if not result or not result.strip():
                    raise ValueError("AI returned an empty response.")

                return result.strip()

            except Exception as error:

                if attempt == self.max_retries:
                    raise RuntimeError(
                        f"AI generation failed after "
                        f"{self.max_retries + 1} attempts: {error}"
                    ) from error

                # Exponential backoff
                time.sleep(2 ** attempt)

    # -------------------------------------------------
    # STAGE 1: PLANNING AGENT
    # -------------------------------------------------

    def planning_agent(self):

        system_prompt = """
        You are an expert educational planner and learning strategist.

        Your responsibility is to design a realistic, structured,
        personalized learning roadmap.

        Analyze the learner's profile carefully.

        Your output must include:

        1. Learning objectives
        2. Prerequisites
        3. Required tools and technologies
        4. Learning modules
        5. Module-wise topics
        6. Estimated time for every module
        7. Practical learning activities
        8. Milestones
        9. Weekly study schedule
        10. Final learning outcomes

        Important:
        - Respect the learner's current level.
        - Respect the available study hours.
        - Respect the completion deadline.
        - Prioritize practical learning.
        - Make the roadmap achievable.
        - Do not include unnecessary advanced topics.
        - Ensure the modules follow a logical sequence.

        Return a detailed, well-structured Markdown plan.
        """

        user_prompt = f"""
        LEARNER PROFILE:

        {self.context['profile']}

        TOTAL AVAILABLE STUDY HOURS:
        {self.context['total_hours']}

        Create a complete personalized learning plan.
        """

        result = self.call_ai(system_prompt, user_prompt)

        self.context["planning"] = result
        self.stage_outputs["Planning"] = result

        return result

    # -------------------------------------------------
    # STAGE 2: CONTENT GENERATION AGENT
    # -------------------------------------------------

    def content_agent(self):

        system_prompt = """
        You are an expert educational content creator.

        Your task is to generate a comprehensive study pack
        based on the learning plan provided by the Planning Agent.

        Generate:

        1. Detailed explanations of important topics
        2. Step-by-step learning instructions
        3. Practical coding or implementation examples
        4. Real-world applications
        5. Hands-on exercises
        6. Mini projects
        7. Recommended tools and technologies
        8. Learning resources

        Important:
        - Follow the exact module sequence in the plan.
        - Match the learner's knowledge level.
        - Explain difficult concepts in simple language.
        - Include practical examples.
        - Avoid unnecessary repetition.
        - Do not claim that unverified resources or URLs exist.
        - Prefer official documentation and established resources.
        - If unsure about a URL, provide its resource name and
          search keywords instead of inventing a link.

        Return organized Markdown content.
        """

        user_prompt = f"""
        LEARNER PROFILE:
        {self.context['profile']}

        PLANNING AGENT OUTPUT:
        {self.context['planning']}

        Generate the learning materials for this roadmap.
        """

        result = self.call_ai(system_prompt, user_prompt)

        self.context["content"] = result
        self.stage_outputs["Content Generation"] = result

        return result

    # -------------------------------------------------
    # STAGE 3: ASSESSMENT AGENT
    # -------------------------------------------------

    def assessment_agent(self):

        system_prompt = """
        You are an expert educational assessment designer.

        Design assessments based on the provided learning plan
        and generated learning materials.

        Include:

        1. Module-wise multiple-choice questions.
        2. Short-answer questions.
        3. Practical exercises.
        4. Coding or implementation assignments where relevant.
        5. Mini-project evaluation tasks.
        6. Answer key with explanations.
        7. Evaluation criteria and marking scheme.
        8. Final comprehensive assessment.

        Important:
        - Questions must match the learner's level.
        - Assess concepts actually covered in the materials.
        - Include practical problem-solving questions.
        - Avoid ambiguous questions.
        - Provide correct answers and explanations.
        - Do not assess topics outside the roadmap.

        Return a structured Markdown assessment pack.
        """

        user_prompt = f"""
        LEARNER PROFILE:
        {self.context['profile']}

        LEARNING PLAN:
        {self.context['planning']}

        GENERATED CONTENT:
        {self.context['content']}

        Create a complete assessment package.
        """

        result = self.call_ai(system_prompt, user_prompt)

        self.context["assessment"] = result
        self.stage_outputs["Assessment"] = result

        return result

    # -------------------------------------------------
    # STAGE 4: REVIEW AGENT
    # -------------------------------------------------

    def review_agent(self):

        system_prompt = """
        You are a strict educational quality assurance reviewer.

        Review the outputs of the previous three AI agents.

        Evaluate:

        1. Alignment with learner goals.
        2. Accuracy and clarity of explanations.
        3. Completeness of the learning roadmap.
        4. Logical module sequence.
        5. Suitability for the learner's current level.
        6. Feasibility within the available time.
        7. Practical learning opportunities.
        8. Assessment quality.
        9. Consistency between lessons and assessments.
        10. Missing topics, gaps and unnecessary content.

        Identify specific problems and suggest corrections.

        Do not automatically approve content just because
        another AI agent generated it.

        Return:

        # Quality Review

        ## Overall Quality
        Score out of 10.

        ## Strengths

        ## Identified Issues

        ## Missing Elements

        ## Required Corrections

        ## Final Review Decision
        APPROVED or NEEDS IMPROVEMENT.
        """

        user_prompt = f"""
        LEARNER PROFILE:
        {self.context['profile']}

        PLANNING OUTPUT:
        {self.context['planning']}

        CONTENT OUTPUT:
        {self.context['content']}

        ASSESSMENT OUTPUT:
        {self.context['assessment']}

        Review the entire study pack.
        """

        result = self.call_ai(system_prompt, user_prompt)

        self.context["review"] = result
        self.stage_outputs["Review"] = result

        return result

    # -------------------------------------------------
    # STAGE 5: REFINEMENT AGENT
    # -------------------------------------------------

    def refinement_agent(self):

        system_prompt = """
        You are a senior instructional designer and educational
        content refinement specialist.

        Your responsibility is to produce the FINAL personalized
        study pack.

        You will receive:
        - Learner profile
        - Learning plan
        - Generated educational content
        - Assessments
        - Quality review and corrections

        Your tasks:

        1. Incorporate all important review feedback.
        2. Correct identified inconsistencies.
        3. Fill missing learning gaps.
        4. Improve explanations.
        5. Ensure the schedule is realistic.
        6. Align assessments with learning materials.
        7. Remove unnecessary repetition.
        8. Ensure the final pack follows the learner's goals.

        FINAL OUTPUT STRUCTURE:

        # Personalized Study Pack

        ## 1. Learner Profile
        ## 2. Learning Objectives
        ## 3. Prerequisites
        ## 4. Complete Learning Roadmap
        ## 5. Detailed Learning Materials
        ## 6. Practical Exercises
        ## 7. Projects
        ## 8. Learning Resources
        ## 9. Assessments and Answer Keys
        ## 10. Weekly Study Schedule
        ## 11. Final Evaluation Criteria
        ## 12. Expected Learning Outcomes

        IMPORTANT:
        - Produce a complete, polished study pack.
        - Do not simply summarize previous outputs.
        - Apply the review feedback.
        - Preserve useful details from the generated content.
        - Do not invent resource URLs.
        - Use clear Markdown formatting.
        """

        user_prompt = f"""
        LEARNER PROFILE:
        {self.context['profile']}

        TOTAL AVAILABLE STUDY HOURS:
        {self.context['total_hours']}

        PLANNING:
        {self.context['planning']}

        CONTENT:
        {self.context['content']}

        ASSESSMENT:
        {self.context['assessment']}

        REVIEW FEEDBACK:
        {self.context['review']}

        Refine everything into one complete final study pack.
        """

        result = self.call_ai(system_prompt, user_prompt)

        self.context["final"] = result
        self.stage_outputs["Final Study Pack"] = result

        return result

    # -------------------------------------------------
    # MAIN WORKFLOW ORCHESTRATOR
    # -------------------------------------------------

    def run_workflow(
        self,
        profile: Dict[str, Any],
        total_hours: float,
        progress_callback: Optional[Callable] = None
    ):

        self.context = {
            "profile": profile,
            "total_hours": total_hours
        }

        self.stage_outputs = {}

        stages = [
            ("Planning", self.planning_agent),
            ("Content Generation", self.content_agent),
            ("Assessment", self.assessment_agent),
            ("Review", self.review_agent),
            ("Refinement", self.refinement_agent)
        ]

        try:

            for index, (stage_name, stage_function) in enumerate(stages):

                if progress_callback:
                    progress_callback(
                        index,
                        stage_name,
                        "running"
                    )

                try:
                    stage_function()

                    if progress_callback:
                        progress_callback(
                            index,
                            stage_name,
                            "completed"
                        )

                except Exception as error:

                    if progress_callback:
                        progress_callback(
                            index,
                            stage_name,
                            "failed"
                        )

                    raise RuntimeError(
                        f"Workflow stopped at {stage_name}: {error}"
                    ) from error

            return {
                "success": True,
                "final_study_pack": self.context["final"],
                "stage_outputs": self.stage_outputs,
                "context": self.context
            }

        except Exception as error:

            return {
                "success": False,
                "error": str(error),
                "stage_outputs": self.stage_outputs,
                "context": self.context
            }
