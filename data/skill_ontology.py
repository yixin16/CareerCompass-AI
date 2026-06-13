"""
Skill Ontology — Prerequisite Dependency Graph
Maps ~60 technical skills to their prerequisites, estimated learning time,
difficulty level, and domain category.

Used by core/skill_graph.py for topological sort and dependency chain resolution.
"""

SKILL_ONTOLOGY = {
    # ── Programming ───────────────────────────────────────────
    "Python": {
        "prerequisites": [],
        "estimated_hours": 40,
        "difficulty": "Beginner",
        "category": "Programming",
    },
    "Java": {
        "prerequisites": [],
        "estimated_hours": 60,
        "difficulty": "Intermediate",
        "category": "Programming",
    },
    "JavaScript": {
        "prerequisites": [],
        "estimated_hours": 40,
        "difficulty": "Beginner",
        "category": "Programming",
    },
    "TypeScript": {
        "prerequisites": ["JavaScript"],
        "estimated_hours": 25,
        "difficulty": "Intermediate",
        "category": "Programming",
    },
    "Go": {
        "prerequisites": [],
        "estimated_hours": 45,
        "difficulty": "Intermediate",
        "category": "Programming",
    },
    "Rust": {
        "prerequisites": ["C++"],
        "estimated_hours": 80,
        "difficulty": "Advanced",
        "category": "Programming",
    },
    "C++": {
        "prerequisites": [],
        "estimated_hours": 80,
        "difficulty": "Advanced",
        "category": "Programming",
    },
    "SQL": {
        "prerequisites": [],
        "estimated_hours": 20,
        "difficulty": "Beginner",
        "category": "Programming",
    },
    "R": {
        "prerequisites": [],
        "estimated_hours": 30,
        "difficulty": "Beginner",
        "category": "Programming",
    },
    "Scala": {
        "prerequisites": ["Java"],
        "estimated_hours": 50,
        "difficulty": "Advanced",
        "category": "Programming",
    },

    # ── Data & AI ─────────────────────────────────────────────
    "Machine Learning": {
        "prerequisites": ["Python", "Linear Algebra", "Statistics"],
        "estimated_hours": 100,
        "difficulty": "Advanced",
        "category": "Data & AI",
    },
    "Deep Learning": {
        "prerequisites": ["Machine Learning", "Python"],
        "estimated_hours": 80,
        "difficulty": "Advanced",
        "category": "Data & AI",
    },
    "NLP": {
        "prerequisites": ["Deep Learning", "Python"],
        "estimated_hours": 60,
        "difficulty": "Advanced",
        "category": "Data & AI",
    },
    "Computer Vision": {
        "prerequisites": ["Deep Learning", "Python"],
        "estimated_hours": 60,
        "difficulty": "Advanced",
        "category": "Data & AI",
    },
    "TensorFlow": {
        "prerequisites": ["Python", "Machine Learning"],
        "estimated_hours": 50,
        "difficulty": "Intermediate",
        "category": "Data & AI",
    },
    "PyTorch": {
        "prerequisites": ["Python", "Machine Learning"],
        "estimated_hours": 50,
        "difficulty": "Intermediate",
        "category": "Data & AI",
    },
    "Scikit-Learn": {
        "prerequisites": ["Python", "Machine Learning"],
        "estimated_hours": 25,
        "difficulty": "Beginner",
        "category": "Data & AI",
    },
    "Pandas": {
        "prerequisites": ["Python"],
        "estimated_hours": 20,
        "difficulty": "Beginner",
        "category": "Data & AI",
    },
    "Apache Spark": {
        "prerequisites": ["Python", "SQL"],
        "estimated_hours": 60,
        "difficulty": "Advanced",
        "category": "Data & AI",
    },
    "MLflow": {
        "prerequisites": ["Python", "Machine Learning"],
        "estimated_hours": 20,
        "difficulty": "Intermediate",
        "category": "Data & AI",
    },
    "LangChain": {
        "prerequisites": ["Python", "NLP"],
        "estimated_hours": 30,
        "difficulty": "Intermediate",
        "category": "Data & AI",
    },
    "Hugging Face": {
        "prerequisites": ["Python", "Deep Learning"],
        "estimated_hours": 30,
        "difficulty": "Intermediate",
        "category": "Data & AI",
    },
    "Linear Algebra": {
        "prerequisites": [],
        "estimated_hours": 40,
        "difficulty": "Intermediate",
        "category": "Data & AI",
    },
    "Statistics": {
        "prerequisites": [],
        "estimated_hours": 30,
        "difficulty": "Intermediate",
        "category": "Data & AI",
    },

    # ── Cloud & DevOps ────────────────────────────────────────
    "Linux": {
        "prerequisites": [],
        "estimated_hours": 30,
        "difficulty": "Beginner",
        "category": "Cloud & DevOps",
    },
    "Docker": {
        "prerequisites": ["Linux"],
        "estimated_hours": 30,
        "difficulty": "Intermediate",
        "category": "Cloud & DevOps",
    },
    "Kubernetes": {
        "prerequisites": ["Docker", "Linux"],
        "estimated_hours": 60,
        "difficulty": "Advanced",
        "category": "Cloud & DevOps",
    },
    "CI/CD": {
        "prerequisites": ["Git", "Docker"],
        "estimated_hours": 25,
        "difficulty": "Intermediate",
        "category": "Cloud & DevOps",
    },
    "Terraform": {
        "prerequisites": ["AWS", "Linux"],
        "estimated_hours": 40,
        "difficulty": "Advanced",
        "category": "Cloud & DevOps",
    },
    "AWS": {
        "prerequisites": ["Linux"],
        "estimated_hours": 60,
        "difficulty": "Intermediate",
        "category": "Cloud & DevOps",
    },
    "Azure": {
        "prerequisites": ["Linux"],
        "estimated_hours": 60,
        "difficulty": "Intermediate",
        "category": "Cloud & DevOps",
    },
    "GCP": {
        "prerequisites": ["Linux"],
        "estimated_hours": 60,
        "difficulty": "Intermediate",
        "category": "Cloud & DevOps",
    },
    "Git": {
        "prerequisites": [],
        "estimated_hours": 10,
        "difficulty": "Beginner",
        "category": "Cloud & DevOps",
    },
    "GitHub Actions": {
        "prerequisites": ["Git", "Docker"],
        "estimated_hours": 15,
        "difficulty": "Intermediate",
        "category": "Cloud & DevOps",
    },
    "Airflow": {
        "prerequisites": ["Python", "Docker"],
        "estimated_hours": 40,
        "difficulty": "Advanced",
        "category": "Cloud & DevOps",
    },
    "Prometheus": {
        "prerequisites": ["Docker", "Kubernetes"],
        "estimated_hours": 20,
        "difficulty": "Intermediate",
        "category": "Cloud & DevOps",
    },
    "Grafana": {
        "prerequisites": ["Prometheus"],
        "estimated_hours": 15,
        "difficulty": "Beginner",
        "category": "Cloud & DevOps",
    },
    "Helm": {
        "prerequisites": ["Kubernetes"],
        "estimated_hours": 15,
        "difficulty": "Intermediate",
        "category": "Cloud & DevOps",
    },

    # ── Web & UI ──────────────────────────────────────────────
    "React": {
        "prerequisites": ["JavaScript", "HTML/CSS"],
        "estimated_hours": 50,
        "difficulty": "Intermediate",
        "category": "Web & UI",
    },
    "Vue.js": {
        "prerequisites": ["JavaScript", "HTML/CSS"],
        "estimated_hours": 40,
        "difficulty": "Intermediate",
        "category": "Web & UI",
    },
    "Angular": {
        "prerequisites": ["TypeScript", "HTML/CSS"],
        "estimated_hours": 60,
        "difficulty": "Advanced",
        "category": "Web & UI",
    },
    "Node.js": {
        "prerequisites": ["JavaScript"],
        "estimated_hours": 40,
        "difficulty": "Intermediate",
        "category": "Web & UI",
    },
    "Django": {
        "prerequisites": ["Python"],
        "estimated_hours": 40,
        "difficulty": "Intermediate",
        "category": "Web & UI",
    },
    "FastAPI": {
        "prerequisites": ["Python"],
        "estimated_hours": 20,
        "difficulty": "Intermediate",
        "category": "Web & UI",
    },
    "Flask": {
        "prerequisites": ["Python"],
        "estimated_hours": 15,
        "difficulty": "Beginner",
        "category": "Web & UI",
    },
    "Next.js": {
        "prerequisites": ["React", "Node.js"],
        "estimated_hours": 40,
        "difficulty": "Advanced",
        "category": "Web & UI",
    },
    "HTML/CSS": {
        "prerequisites": [],
        "estimated_hours": 20,
        "difficulty": "Beginner",
        "category": "Web & UI",
    },
    "GraphQL": {
        "prerequisites": ["JavaScript", "REST API"],
        "estimated_hours": 25,
        "difficulty": "Intermediate",
        "category": "Web & UI",
    },
    "REST API": {
        "prerequisites": ["Python"],
        "estimated_hours": 15,
        "difficulty": "Beginner",
        "category": "Web & UI",
    },

    # ── Data Infrastructure ───────────────────────────────────
    "PostgreSQL": {
        "prerequisites": ["SQL"],
        "estimated_hours": 30,
        "difficulty": "Intermediate",
        "category": "Data & AI",
    },
    "MongoDB": {
        "prerequisites": [],
        "estimated_hours": 20,
        "difficulty": "Beginner",
        "category": "Data & AI",
    },
    "Redis": {
        "prerequisites": [],
        "estimated_hours": 15,
        "difficulty": "Beginner",
        "category": "Data & AI",
    },
    "Kafka": {
        "prerequisites": ["Docker", "Python"],
        "estimated_hours": 45,
        "difficulty": "Advanced",
        "category": "Data & AI",
    },
    "Elasticsearch": {
        "prerequisites": ["REST API"],
        "estimated_hours": 30,
        "difficulty": "Intermediate",
        "category": "Data & AI",
    },

    # ── Specialized ───────────────────────────────────────────
    "Microservices": {
        "prerequisites": ["Docker", "REST API"],
        "estimated_hours": 40,
        "difficulty": "Advanced",
        "category": "Programming",
    },
    "System Design": {
        "prerequisites": ["Microservices", "Databases"],
        "estimated_hours": 60,
        "difficulty": "Advanced",
        "category": "Programming",
    },
}
