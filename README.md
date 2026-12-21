# AI-Powered Personalized Study Pack Generator

An AI-powered learning assistant that creates personalized, practical study packs through a **five-stage AI workflow**. Built with Python, Streamlit, and the Groq API, the application coordinates specialized AI agents to plan a learning journey, generate learning materials, create assessments, review quality, and refine the final study pack.

**Live application:** [AI Study Pack Generator](https://ai-study-pack-generatorr.streamlit.app/)

**Developer:** [Riaz Ud Din on LinkedIn](https://www.linkedin.com/in/riaz-ud-din-0918a3271/)

---

## Table of Contents

- [Overview](#overview)
- [Live Demo](#live-demo)
- [Key Features](#key-features)
- [How the AI Workflow Works](#how-the-ai-workflow-works)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Technology Stack](#technology-stack)
- [Getting Started](#getting-started)
- [Configuration](#configuration)
- [Run Locally](#run-locally)
- [Deploy on Streamlit Community Cloud](#deploy-on-streamlit-community-cloud)
- [How to Use](#how-to-use)
- [Error Handling and Token Management](#error-handling-and-token-management)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)
- [Author](#author)
- [License](#license)

---

## Overview

Finding a structured and practical learning path can be challenging. Learners often need to search across multiple resources, decide what to study first, create a realistic schedule, and find ways to evaluate their progress.

The **AI-Powered Personalized Study Pack Generator** addresses this challenge by generating a structured study pack based on a learner's:

- Skill or technology of interest.
- Current knowledge level.
- Desired completion duration.
- Available study hours per day.
- Number of study days per week.
- Learning goals and preferences.

Instead of relying on a single large AI prompt, the application uses a multi-stage workflow. Each stage has a specialized responsibility and passes relevant context to the next stage.

The result is a personalized study pack containing a learning roadmap, educational content, practical exercises, projects, learning resources, assessments, and a study schedule.

## Live Demo

Try the deployed application:

**[Launch AI Study Pack Generator](https://ai-study-pack-generatorr.streamlit.app/)**

---

## Key Features

- **Personalized learning plans:** Generates a roadmap based on the learner's current level, goals, timeline, and availability.
- **Five-stage AI workflow:** Separates planning, content generation, assessment, review, and refinement into distinct stages.
- **Practical, project-oriented learning:** Encourages hands-on exercises, implementation tasks, and projects.
- **AI-generated assessments:** Creates questions, exercises, assignments, answer keys, and evaluation criteria.
- **Quality review:** Uses a dedicated review stage to identify gaps, inconsistencies, and areas for improvement.
- **Refined final study pack:** Applies review feedback to produce a consolidated learning resource.
- **Flexible study schedule:** Supports 1–7 study days per week.
- **Workflow progress tracking:** Displays the status of each AI stage while the workflow runs.
- **Downloadable output:** Allows users to download the final study pack as a Markdown file.
- **Intermediate outputs:** Lets users inspect the output of each AI stage.
- **API error handling:** Includes retry logic, context-size reduction, and rate-limit backoff.

## How the AI Workflow Works

The application uses five specialized AI stages coordinated by a workflow orchestrator.

### Stage 1 — Planning Agent

Creates a personalized learning roadmap using the learner's profile.

Responsibilities:

- Define learning objectives.
- Identify prerequisites.
- Recommend relevant tools and technologies.
- Organize topics into learning modules.
- Estimate module durations.
- Plan practical exercises and projects.
- Create milestones and a weekly schedule.
- Define expected learning outcomes.

**Output:** A structured learning roadmap.

### Stage 2 — Content Generation Agent

Uses the roadmap and learner profile to generate educational materials.

Responsibilities:

- Explain important concepts.
- Provide step-by-step learning instructions.
- Generate practical examples.
- Include coding or implementation examples where relevant.
- Suggest hands-on exercises.
- Propose mini-projects.
- Recommend learning resources.

**Output:** Module-oriented learning content and practical activities.

### Stage 3 — Assessment Agent

Creates assessments aligned with the roadmap and generated content.

Responsibilities:

- Generate multiple-choice questions.
- Create short-answer questions.
- Design practical exercises.
- Prepare coding or implementation assignments where relevant.
- Create project evaluation tasks.
- Provide answer keys and explanations.
- Define marking criteria.

**Output:** A structured assessment package.

### Stage 4 — Review Agent

Acts as a quality assurance stage for the previous outputs.

It evaluates:

- Alignment with the learner's goals.
- Clarity and consistency of the content.
- Completeness of the roadmap.
- Logical topic sequence.
- Suitability for the learner's level.
- Feasibility within the available time.
- Practical learning opportunities.
- Alignment between content and assessments.
- Missing or unnecessary material.

**Output:** A quality review with strengths, issues, missing elements, and recommended corrections.

### Stage 5 — Refinement Agent

Uses the learner profile and outputs from the previous stages, including review feedback, to prepare the final study pack.

Responsibilities:

- Incorporate important review feedback.
- Correct identified inconsistencies.
- Fill learning gaps.
- Improve explanations.
- Refine the study schedule.
- Align assessments with learning materials.
- Remove unnecessary repetition.
- Consolidate the complete learning package.

**Output:** The final personalized study pack in Markdown format.

---

## Architecture

```text
                 LEARNER INPUT
                       |
                       v
              STREAMLIT FRONTEND
                       |
                       v
             WORKFLOW ORCHESTRATOR
                       |
                       v
                GROQ AI API
                       |
                       v
              +----------------+
              | 1. PLANNING    |
              |     AGENT      |
              +----------------+
                       |
                 Learning Plan
                       |
                       v
              +----------------+
              | 2. CONTENT     |
              |   GENERATION   |
              |     AGENT      |
              +----------------+
                       |
                Learning Content
                       |
                       v
              +----------------+
              | 3. ASSESSMENT  |
              |     AGENT      |
              +----------------+
                       |
                 Assessments
                       |
                       v
              +----------------+
              | 4. REVIEW      |
              |     AGENT      |
              +----------------+
                       |
                 Review Feedback
                       |
                       v
              +----------------+
              | 5. REFINEMENT  |
              |     AGENT      |
              +----------------+
                       |
                       v
              FINAL STUDY PACK
                       |
              +--------+--------+
              |                 |
              v                 v
         DISPLAY IN APP    DOWNLOAD MARKDOWN
```

### Context Passing

A shared context dictionary maintains information throughout the workflow.

It contains:

- `profile`: Learner information and preferences.
- `total_hours`: Total available study hours.
- `planning`: Planning Agent output.
- `content`: Content Generation Agent output.
- `assessment`: Assessment Agent output.
- `review`: Review Agent feedback.
- `final`: Final refined study pack.

The workflow passes relevant, size-controlled excerpts to each agent instead of repeatedly sending every previous output in full.

---

## Project Structure

```text
AI-Learning-Roadmap-Generator/
│
├── app.py
│   └── Main Streamlit application
│
├── workflow.py
│   └── Five-stage AI workflow engine
│
├── requirements.txt
│   └── Python dependencies
│
└── .streamlit/
    └── secrets.toml
        └── Local API configuration (not committed)
```

### File Responsibilities

| File | Responsibility |
|---|---|
| `app.py` | Streamlit interface, learner inputs, workflow execution, progress display, and downloads |
| `workflow.py` | AI agents, orchestration, context passing, retries, and error handling |
| `requirements.txt` | Python package dependencies |
| `.streamlit/secrets.toml` | Local secrets configuration |

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application and workflow logic |
| Streamlit | Interactive web application |
| Groq API | AI inference and text generation |
| `openai/gpt-oss-120b` | Default configured language model |
| GitHub | Source code management |
| Streamlit Community Cloud | Application deployment |

---

## Getting Started

### Prerequisites

Before running the project, make sure you have:

- Python 3.9 or later.
- A Groq account and API key.
- Git installed (optional, for cloning and uploading the repository).
- Internet access for Groq API requests.

Create or obtain your Groq API key from:

[Groq Console](https://console.groq.com/)

Check the available models and your account's model access in the Groq Console. The configured model must be available to your account.

## Configuration

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your repository's actual URL.

### 2. Navigate to the project directory

```bash
cd AI-Learning-Roadmap-Generator
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your Groq API key

Create a `.streamlit` directory in the project root if it does not already exist.

Inside it, create a file named `secrets.toml`:

```toml
GROQ_API_KEY = "your_groq_api_key"
GROQ_MODEL = "openai/gpt-oss-120b"
```

Replace `your_groq_api_key` with your actual API key.

**Security:** Never commit API keys or the `secrets.toml` file to GitHub.

Add the following entries to your `.gitignore` file:

```gitignore
.streamlit/secrets.toml
.env
__pycache__/
*.py[cod]
.venv/
venv/
```

## Run Locally

After configuring your API key, start the application:

```bash
streamlit run app.py
```

The application will normally be available at:

```text
http://localhost:8501
```

---

## Deploy on Streamlit Community Cloud

The project can be deployed through Streamlit Community Cloud.

### Step 1 — Upload the project to GitHub

Push these files to your GitHub repository:

- `app.py`
- `workflow.py`
- `requirements.txt`

Do not upload your API key or local `secrets.toml`.

### Step 2 — Open Streamlit Community Cloud

Visit:

[https://share.streamlit.io/](https://share.streamlit.io/)

Sign in with your GitHub account.

### Step 3 — Create an application

Select:

- Your GitHub repository.
- The deployment branch.
- Main file path: `app.py`.

### Step 4 — Configure secrets

Open your application settings and locate the Secrets section.

Add:

```toml
GROQ_API_KEY = "your_groq_api_key"
GROQ_MODEL = "openai/gpt-oss-120b"
```

### Step 5 — Deploy

Click Deploy and wait for Streamlit to install the dependencies and launch the application.

Official deployment documentation:

[Streamlit Community Cloud Documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud)

---

## How to Use

1. Open the [live application](https://ai-study-pack-generatorr.streamlit.app/).
2. Enter the skill or technology you want to learn.
3. Select your current knowledge level:
   - Beginner
   - Intermediate
   - Good Knowledge
4. Specify your desired completion duration in weeks.
5. Select your available study hours per day.
6. Choose your study days per week (1–7).
7. Describe your learning goals.
8. Optionally specify additional learning preferences.
9. Click **Generate My Personalized Study Pack**.
10. Monitor the five AI workflow stages.
11. Explore the final study pack and individual agent outputs.
12. Download the completed study pack as a Markdown file.

### Study Hours Calculation

The application calculates total available study hours using:

```python
total_hours = duration * study_days * daily_hours
```

For example:

- Completion duration: 12 weeks
- Study days: 6 days per week
- Daily study time: 2 hours

```text
12 × 6 × 2 = 144 total study hours
```

---

## Error Handling and Token Management

The application includes basic error-handling mechanisms to make multi-stage generation more reliable.

### Retry Mechanism

Failed AI requests are retried up to the configured number of retries.

### Context Compression

Long agent outputs are shortened before being passed to subsequent stages. This helps reduce unnecessary token usage.

### Adaptive Request Reduction

When an oversized request is detected, the application reduces the prompt size and output token budget before retrying.

### Rate-Limit Backoff

When a rate-limit error occurs, the application waits before making another request.

### Stage-Level Error Handling

If a stage fails, the workflow reports which stage encountered the error and retains outputs from previously completed stages.

**Note:** Context compression is a practical safeguard, not a guarantee that every request will fit within every Groq quota. TPM limits, account usage, model availability, and provider-side restrictions can still affect execution.

---

## Limitations

- Generated content depends on the quality and capabilities of the selected language model.
- AI-generated explanations and assessments may contain inaccuracies and should be reviewed.
- The review agent provides AI-based quality feedback; it does not independently verify every factual claim.
- Learning resource recommendations are generated by the model and are not automatically verified against live websites.
- Context compression can omit some details from long intermediate outputs.
- API availability, token limits, and rate limits depend on the Groq account and selected model.
- The current version does not persist user accounts, learning history, or progress in a database.
- The current assessment stage generates assessment material; it does not yet provide an interactive quiz-taking and grading interface.

---

## Future Improvements

Potential enhancements for future versions include:

- [ ] Structured JSON outputs and schema validation for every agent.
- [ ] Conditional review and refinement loops.
- [ ] Live web search and verification of recommended learning resources.
- [ ] Interactive quizzes with automatic evaluation.
- [ ] Personalized feedback based on assessment performance.
- [ ] User accounts and authentication.
- [ ] Database integration for saving study packs and learning history.
- [ ] Learning progress tracking and completion dashboards.
- [ ] Export study packs to PDF and DOCX.
- [ ] More granular token usage and cost monitoring.
- [ ] Support for multiple AI providers and models.
- [ ] Advanced workflow orchestration and agent observability.

---

## Contributing

Contributions, suggestions, and feedback are welcome.

To contribute:

1. Fork the repository.
2. Create a feature branch.
3. Implement your changes.
4. Test the application.
5. Submit a pull request describing your improvements.

For bugs or feature suggestions, open an issue in the GitHub repository.

---

## Author

**Riaz Ud Din**

Electrical Engineering Graduate | AI/ML Enthusiast | Interested in AIoT, Machine Learning, and Intelligent Applications.

- **LinkedIn:** [Connect with me](https://www.linkedin.com/in/riaz-ud-din-0918a3271/)
- **Live Application:** [AI Study Pack Generator](https://ai-study-pack-generatorr.streamlit.app/)

If you find this project useful, consider giving the repository a ⭐ on GitHub.

---

## License

No license has been specified for this project yet. Add a `LICENSE` file to the repository if you want to grant others explicit permission to use, modify, and distribute the code.
