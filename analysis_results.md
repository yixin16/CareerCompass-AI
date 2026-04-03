# CareerCompass AI: Deep Project Analysis

> [!NOTE]
> This report provides an in-depth breakdown of the **CareerCompass AI Intelligent Resume & Market Gap Analyzer**, detailing the system architecture, file structure, and step-by-step data processing methodologies.

---

## 🏗️ System Architecture & Structure

The project follows a modular, agentic workflow architecture that clearly separates the user interface, data orchestration layer, machine learning matching, and integrations with LLM and TTS/STT pipelines.

```mermaid
graph TD
    UI[🖥️ Streamlit Frontend app.py] --> Core[⚙️ Core Business Logic core/]
    Core --> Ingestion[📥 Ingestion & Parsing]
    Core --> Matching[🧠 AI & Matching Engine]
    Core --> Action[📤 Actionable Generation]
    
    Ingestion -- resume_parser.py --> PDF[PDF/DOCX Extraction]
    Ingestion -- job_scraper.py --> DuckDuckGo[Web Job Parsing]
    
    Matching -- resume_analyzer.py --> Groq[Groq Llama 3.3]
    Matching -- semantic_matcher.py --> SentenceTransformers
    Matching -- gap_analyzer.py --> Clustering
    
    Action -- roadmap_gen.py --> Graph[LangGraph AI Agents]
    Action -- interviewer.py --> Whisper[Whisper V3 / EdgeTTS]

    classDef f fill:#f9f9f9,stroke:#333,stroke-width:2px;
    class UI,Core f;
```

### Key Modules

- `app.py`: The single-entry frontend powered by Streamlit. Manages UI session state, configuration, and coordinates all underlying modules.
- `core/resume_parser.py` & `core/resume_analyzer.py`: Responsible for converting unstructured document texts into structured JSON profiles (using OCR, regex, and LLMs).
- `core/semantic_matcher.py` & `core/job_matcher.py`: Responsible for comparing the parsed resume skills with scraped job description texts using vectorized cosine matchers (`sentence-transformers/all-MiniLM-L6-v2`).
- `core/gap_analyzer.py`: Handles mathematical scoring and categorization of where the user is lacking compared to market demand.
- `core/agent_graph.py`, `core/learning_roadmap.py`, `core/cover_letter_generator.py`: Utilize LangGraph orchestration to provide high-quality generation content dynamically.
- `core/interviewer.py`: An end-to-end multi-modal script using audio inputs and outputs mimicking realistic behavior interactions.

---

## 🔄 Detailed Operational Workflow

Let's dive into the detailed data lifecycle—tracing how the user interacts with the system, how data is processed natively, and the outputs of each respective stage.

### Phase 1: Resume Intake & Profiling

- **Data Input:** The application accepts a resume file (`.pdf`, `.docx`, or `.txt`) uploaded by the user via the Streamlit UI file uploader.
- **Process Method:**
  1. `resume_parser.py` evaluates the file extension. It employs `pdfminer` (for PDFs) to cleanly pull the raw text, implementing regex to trim multiple line breaks, null characters, and extra spaces.
  2. `resume_analyzer.py` then takes the scrubbed text string and queries **Groq (Llama 3.3)** to cleanly extract a structured profile layout (Experience, Skills array, Career Level, Contact Info).
  3. Extracted technical terms are validated against a known vocabulary database.
- **Output:** A deeply unified `JSON` Object stored in the Session State comprising the candidate's holistic professional profile.

### Phase 2: Live Market Intelligence Gathering

- **Data Input:** A target "Job Title" and "Location" typed into the UI sidebar by the user (e.g., "Machine Learning Engineer").
- **Process Method:** 
  1. `job_scraper.py` implements a bespoke search methodology via `DuckDuckGo` API, applying domain-specific search dorks to pull top active job openings off major platforms including LinkedIn, JobStreet, Indeed, and Glassdoor.
  2. Rotating user-agents are used to maintain scrape resiliency.
- **Output:** A Python list containing ~10 to 50 raw dictionary objects—each referencing a valid job post, description text, and associated metadata.

### Phase 3: Semantic Job Matching

- **Data Input:** The `JSON` User Profile AND the newly scrapped list of Live Job dictionaries.
- **Process Method:** 
  1. `job_matcher.py` relies on the `semantic_matcher.py` AI Engine.
  2. It generates **384-dimensional vector embeddings** for the user's skills using local `sentence-transformers`.
  3. It also embeds the key requirements parsed from each live job listing context.
  4. Finally, **FAISS Vector Store (Cosine Similarity check)** is mapped across them. Any similarities reaching a specific semantic threshold (e.g., matching "AWS" to "Amazon Web Services") register as a hit.
- **Output:** A sorted list of Match Results mapping each job to a dynamically calculated 'Overall Match Score,' along with distinct lists delineating which required skills the user possesses and which they lack.

### Phase 4: Gap Analysis & Penalty Computation

- **Data Input:** Aggregate mismatch/missing arrays drawn directly from Phase 3's match results.
- **Process Method:** 
  1. `gap_analyzer.py` first groups the missing skills semantically (clustering variants together).
  2. It identifies the domain for the skill category (e.g., Cloud, Frontend).
  3. A critical mathematical computation is applied using the custom algorithm: `Severity Score = Frequency × Domain_Weight`. Programming and AI skills have significantly heavier weighting than simple soft skills.
- **Output:** Triaged lists categorizing the target gaps strictly into `critical_gaps`, `medium_priority_gaps`, and `low_priority_gaps`. 

### Phase 5: Knowledge Transfer Roadmap Generation

- **Data Input:** The identified top priority gaps combined with the user's previously understood `JSON` Profile.
- **Process Method:** 
  1. Controlled by `learning_roadmap.py`, the system activates an agentic **LangGraph Node**. 
  2. It leverages **Transfer Learning prompt engineering**, meaning the LLM explicitly inspects the user's current known framework structures to accelerate upskilling (e.g., "You know React JS and Java. To bridge your missing gap in VueJS, here is a localized 2-week plan capitalizing on those reactive components...")
- **Output:** A bespoke Markdown study curriculum with timeline estimations, GitHub project inspiration, and suggested online modules.

### Phase 6: Tailoring & External Delivery (Cover Letters & PDFs) 

- **Data Input:** The User's Profile, plus a single user-chosen target Job they wish to apply for.
- **Process Method:** 
  1. `cover_letter_generator.py` leverages another LangGraph chain. The first node actually researchers the chosen company name to inject corporate tone/initiatives, and the second node drafts the personalized cover letter.
  2. Next, `resume_tailor.py` mathematically re-ranks the user's previous bullet points to align sequentially with the job description keywords, purposefully utilizing STAR methodology modifications to increase ATS compliance.
- **Output:** Streamlit generates formatted downloadable `.txt` files for Cover Letters and natively spins up an `xhtml2pdf` compiler to allow downloading a highly optimized clean **Tailored PDF Resume**.

### Phase 7: Real-Time AI Mock Interview Simulcast

- **Data Input:** Microphone interaction, configured interview parameters (Difficulty: Entry-Staff, Focus: Tech/Behavioral/Balanced), and the selected job description.
- **Process Method:** 
  1. The user's vocal response runs through **Whisper Large V3 Turbo** local STT transcription.
  2. Llama 3.3 acts autonomously in real-time, ingesting the transcript against previous conversation context blocks internally to rank the quality of the applicant's response. It then dynamically decides what exact tailored question should logically be asked next.
  3. The response JSON string translates via **EdgeTTS / gTTS** neural fallback nodes so the agent can naturally speak backwards to the user.
- **Output:** A <1s latency multithreaded conversational bot playing the role of a meticulous Hiring Manager giving post-answer situational feedback on improving their STAR interview formats algorithmically.

---

> [!TIP]
> Architecture Extensibility: Expanding the system parameters (like upgrading Llama 3.3 70B parameters or augmenting the `sentence-transformers`) can be accomplished simply by patching internal config strings inside `config.py`. No rigid constraints hold back altering TTS engines or overriding the Streamlit front-end payload logic natively.
