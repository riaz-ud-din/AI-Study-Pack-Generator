
import time
from typing import Callable, Dict, Any, Optional

from groq import Groq


class LearningWorkflow:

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

    # =================================================
    # CONTEXT COMPRESSION
    # =================================================

    @staticmethod
    def compact(text, max_chars=5000):

        if not text:
            return ""

        text = str(text)

        if len(text) <= max_chars:
            return text

        half = max_chars // 2

        return (
            text[:half]
            + "\n\n[... CONTENT COMPRESSED TO SAVE TOKENS ...]\n\n"
            + text[-half:]
        )

    # =================================================
    # SHARED AI CALL WITH ADAPTIVE RETRIES
    # =================================================

    def call_ai(
        self,
        system_prompt,
        user_prompt,
        max_tokens=1800
    ):

        # Limit the initial user context
        user_prompt = self.compact(
            user_prompt,
            max_chars=14000
        )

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

                    temperature=0.4,

                    # Smaller output budget
                    max_completion_tokens=max_tokens
                )

                result = response.choices[0].message.content

                if not result or not result.strip():
                    raise ValueError("AI returned an empty response.")

                return result.strip()

            except Exception as error:

                error_message = str(error).lower()

                is_large_request = (
                    "413" in error_message
                    or "request too large" in error_message
                    or "requested" in error_message
                    and "tpm" in error_message
                )

                is_rate_limit = (
                    "429" in error_message
                    or "rate_limit" in error_message
                    or "rate limit" in error_message
                )

                if attempt >= self.max_retries:

                    raise RuntimeError(
                        f"AI generation failed after "
                        f"{attempt + 1} attempts: {error}"
                    ) from error

                if is_large_request:

                    # Reduce context and output budget
                    user_prompt = self.compact(
                        user_prompt,
                        max_chars=max(3000, int(
                            len(user_prompt) * 0.55
                        ))
                    )

                    max_tokens = max(
                        700,
                        int(max_tokens * 0.65)
                    )

                    time.sleep(2)

                elif is_rate_limit:

                    # Give the API time to recover
                    time.sleep(10 * (attempt + 1))

                else:

                    time.sleep(2 ** attempt)

    # =================================================
    # STAGE 1: PLANNING AGENT
    # =================================================

    def planning_agent(self):

        system_prompt = """
        You are an expert educational planner.

        Create a personalized and realistic learning roadmap.

        Include:

        1. Learning objectives
        2. Prerequisites
        3. Required tools and technologies
        4. Learning modules
        5. Module-wise topics
        6. Estimated duration
        7. Practical exercises
        8. Mini projects
        9. Weekly study schedule
        10. Learning milestones
        11. Expected outcomes

        Rules:

        - Respect the learner's current level.
        - Respect available study hours.
        - Follow the completion deadline.
        - Prioritize practical learning.
        - Follow a logical learning sequence.
        - Make the roadmap achievable.

        Return structured Markdown.
        """

        user_prompt = f"""
        LEARNER PROFILE:

        {self.context['profile']}

        TOTAL AVAILABLE STUDY HOURS:

        {self.context['total_hours']}

        Create a complete personalized learning roadmap.
        """

        result = self.call_ai(
            system_prompt,
            user_prompt,
            max_tokens=2200
        )

        self.context["planning"] = result
        self.stage_outputs["Planning"] = result

        return result

    # =================================================
    # STAGE 2: CONTENT GENERATION AGENT
    # =================================================

    def content_agent(self):

        system_prompt = """
        You are an expert educational content creator.

        Generate practical study materials based on the
        Planning Agent's roadmap.

        Include:

        1. Detailed topic explanations
        2. Step-by-step instructions
        3. Practical examples
        4. Coding or implementation examples where relevant
        5. Real-world applications
        6. Hands-on exercises
        7. Mini projects
        8. Learning resources

        Rules:

        - Follow the roadmap's module sequence.
        - Match the learner's knowledge level.
        - Explain concepts clearly.
        - Prioritize practical implementation.
        - Avoid repetition.
        - Do not invent resource URLs.

        Return structured Markdown.
        """

        user_prompt = f"""
        LEARNER PROFILE:

        {self.context['profile']}

        APPROVED LEARNING ROADMAP:

        {self.compact(self.context['planning'], 6500)}

        Generate detailed educational content for the roadmap.

        Prioritize the most important topics and practical work.
        """

        result = self.call_ai(
            system_prompt,
            user_prompt,
            max_tokens=2600
        )

        self.context["content"] = result
        self.stage_outputs["Content Generation"] = result

        return result

    # =================================================
    # STAGE 3: ASSESSMENT AGENT
    # =================================================

    def assessment_agent(self):

        system_prompt = """
        You are an expert educational assessment designer.

        Design an assessment package using the learning
        objectives and generated educational materials.

        Include:

        1. Multiple-choice questions.
        2. Short-answer questions.
        3. Practical exercises.
        4. Coding assignments where relevant.
        5. Mini-project evaluation tasks.
        6. Answer keys with explanations.
        7. Marking criteria.
        8. Final assessment.

        Rules:

        - Match the learner's current level.
        - Assess only topics covered in the roadmap.
        - Focus on practical problem-solving.
        - Avoid ambiguous questions.
        - Provide correct answers.
        - Keep the assessment aligned with the content.

        Return structured Markdown.
        """

        # The assessment agent does not need every lesson
        # and every explanation in full.

        user_prompt = f"""
        LEARNER PROFILE:

        {self.context['profile']}

        LEARNING OBJECTIVES AND ROADMAP:

        {self.compact(self.context['planning'], 4000)}

        GENERATED LEARNING MATERIALS:

        {self.compact(self.context['content'], 5500)}

        Create a complete but concise assessment package.
        """

        result = self.call_ai(
            system_prompt,
            user_prompt,
            max_tokens=1800
        )

        self.context["assessment"] = result
        self.stage_outputs["Assessment"] = result

        return result

    # =================================================
    # STAGE 4: REVIEW AGENT
    # =================================================

    def review_agent(self):

        system_prompt = """
        You are a strict educational quality assurance reviewer.

        Review the complete learning package.

        Evaluate:

        1. Alignment with learner goals.
        2. Accuracy and clarity.
        3. Roadmap completeness.
        4. Logical topic sequence.
        5. Learning-level suitability.
        6. Time feasibility.
        7. Practical learning opportunities.
        8. Assessment quality.
        9. Content-assessment consistency.
        10. Missing topics and unnecessary content.

        Return:

        # Quality Review

        ## Overall Quality Score (out of 10)

        ## Strengths

        ## Identified Issues

        ## Missing Elements

        ## Required Corrections

        ## Final Review Decision

        APPROVED or NEEDS IMPROVEMENT.

        Be critical and provide specific feedback.
        """

        user_prompt = f"""
        LEARNER PROFILE:

        {self.context['profile']}

        LEARNING ROADMAP:

        {self.compact(self.context['planning'], 3500)}

        GENERATED CONTENT:

        {self.compact(self.context['content'], 4500)}

        ASSESSMENT:

        {self.compact(self.context['assessment'], 3000)}

        Review the complete study pack.
        """

        result = self.call_ai(
            system_prompt,
            user_prompt,
            max_tokens=1400
        )

        self.context["review"] = result
        self.stage_outputs["Review"] = result

        return result

    # =================================================
    # STAGE 5: REFINEMENT AGENT
    # =================================================

    def refinement_agent(self):

        system_prompt = """
        You are a senior instructional designer.

        Produce the FINAL personalized study pack.

        Incorporate the review feedback and improve the
        previous agents' outputs.

        Your final study pack must include:

        1. Learner Profile
        2. Learning Objectives
        3. Prerequisites
        4. Complete Learning Roadmap
        5. Detailed Learning Materials
        6. Practical Exercises
        7. Projects
        8. Learning Resources
        9. Assessments and Answer Keys
        10. Weekly Study Schedule
        11. Final Evaluation Criteria
        12. Expected Learning Outcomes

        Rules:

        - Apply important review corrections.
        - Preserve useful educational content.
        - Fill identified learning gaps.
        - Keep the schedule realistic.
        - Align assessments with lessons.
        - Avoid unnecessary repetition.
        - Do not invent resource URLs.
        - Produce a complete, polished study pack.

        Return structured Markdown.
        """

        user_prompt = f"""
        LEARNER PROFILE:

        {self.context['profile']}

        PLANNING:

        {self.compact(self.context['planning'], 3500)}

        CONTENT:

        {self.compact(self.context['content'], 5000)}

        ASSESSMENT:

        {self.compact(self.context['assessment'], 3000)}

        REVIEW FEEDBACK:

        {self.compact(self.context['review'], 2000)}

        Produce the final refined personalized study pack.

        Preserve the important details from every stage.
        """

        result = self.call_ai(
            system_prompt,
            user_prompt,
            max_tokens=2800
        )

        self.context["final"] = result
        self.stage_outputs["Final Study Pack"] = result

        return result

    # =================================================
    # MAIN WORKFLOW ORCHESTRATOR
    # =================================================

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
