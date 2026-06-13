"""
Semantic Matcher & AI Classifier (Final Fixed Version)
Combines High-Performance Batch Processing with granular helper methods.
"""

import re
from typing import List, Tuple, Union, Dict
from utils.logger import logger

try:
    from data.skill_categories import SKILL_CATEGORIES
except ImportError:
    SKILL_CATEGORIES = {}

try:
    from data.skill_ontology import SKILL_ONTOLOGY
except ImportError:
    SKILL_ONTOLOGY = {}

SentenceTransformer = None
util = None
torch = None


def _ensure_embedding_dependencies():
    """Import ML dependencies only when the embedding model is instantiated."""
    global SentenceTransformer, util, torch
    if SentenceTransformer is None or util is None or torch is None:
        import torch as torch_module
        from sentence_transformers import SentenceTransformer as sentence_transformer_cls
        from sentence_transformers import util as sentence_transformer_util

        torch = torch_module
        SentenceTransformer = sentence_transformer_cls
        util = sentence_transformer_util

class SemanticMatcher:
    _instance = None
    
    # Anchors define the "Center" of a concept in vector space
    ANCHORS = {
        'technical_skill': [
            "software engineering skill", "programming language", "framework", 
            "cloud platform", "database technology", "machine learning tool", 
            "developer tool", "technical competency", "library", "api"
        ],
        'categories': {
            'Programming': "software development coding java python c++ code algorithms",
            'Data & AI': "machine learning artificial intelligence statistics data analysis sql pandas pytorch",
            'Web & UI': "frontend backend react angular html css javascript user interface ux",
            'Cloud & DevOps': "aws azure docker kubernetes ci/cd infrastructure server linux terraform",
            'Soft Skills': "leadership communication management agile collaboration team problem-solving"
        }
    }

    TAXONOMY_TO_ANCHOR_CATEGORY = {
        'programming': 'Programming',
        'ml_ai': 'Data & AI',
        'data': 'Data & AI',
        'cloud_devops': 'Cloud & DevOps',
        'web_mobile': 'Web & UI',
        'tools_platforms': 'Cloud & DevOps',
        'soft_skills': 'Soft Skills',
        'specialized': 'Programming',
    }

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(SemanticMatcher, cls).__new__(cls)
            cls._instance.known_skill_map, cls._instance.known_skill_categories = cls._build_known_skill_index()
            _ensure_embedding_dependencies()
            logger.info("🧠 Loading Neural Network (all-MiniLM-L6-v2)...")
            cls._instance.model = SentenceTransformer('all-MiniLM-L6-v2')
            
            # --- Pre-compute Embeddings for Speed ---
            logger.info("⚡ Pre-computing Vector Anchors...")
            
            # 1. Technical Skill Anchors
            cls._instance.skill_anchor_embs = cls._instance.model.encode(
                cls.ANCHORS['technical_skill'], convert_to_tensor=True
            )
            
            # 2. Category Anchors
            cls._instance.cat_keys = list(cls.ANCHORS['categories'].keys())
            cls._instance.cat_embs = cls._instance.model.encode(
                list(cls.ANCHORS['categories'].values()), convert_to_tensor=True
            )
            logger.info("✅ AI Model & Vectors Ready.")
        return cls._instance

    @classmethod
    def _build_known_skill_index(cls) -> Tuple[Dict[str, str], Dict[str, str]]:
        """Build lowercase alias -> canonical skill and canonical -> category maps."""
        skill_map = {}
        category_map = {}

        for category_key, data in SKILL_CATEGORIES.items():
            anchor_category = cls.TAXONOMY_TO_ANCHOR_CATEGORY.get(category_key, 'Other')
            for skill in data.get('skills', []):
                canonical = cls._title_skill(skill)
                skill_map[skill.lower()] = canonical
                category_map[canonical.lower()] = anchor_category

            for alias, canonical in data.get('aliases', {}).items():
                canonical_title = cls._title_skill(canonical)
                skill_map[alias.lower()] = canonical_title
                category_map.setdefault(canonical_title.lower(), anchor_category)

        for skill, metadata in SKILL_ONTOLOGY.items():
            skill_map[skill.lower()] = skill
            category_map[skill.lower()] = metadata.get('category', 'Other')

        # Common spelling variants not always present in the taxonomy.
        extra_aliases = {
            'react.js': 'React',
            'vue.js': 'Vue.js',
            'nextjs': 'Next.js',
            'nodejs': 'Node.js',
            'huggingface': 'Hugging Face',
            'google cloud platform': 'GCP',
            'amazon web services': 'AWS',
            'postgres': 'PostgreSQL',
            'postgresql': 'PostgreSQL',
            'sklearn': 'Scikit-Learn',
            'scikit learn': 'Scikit-Learn',
        }
        for alias, canonical in extra_aliases.items():
            skill_map[alias] = canonical
            category_map.setdefault(canonical.lower(), category_map.get(alias, 'Other'))

        return skill_map, category_map

    @staticmethod
    def _title_skill(skill: str) -> str:
        known_casing = {
            'api': 'API',
            'aws': 'AWS',
            'azure': 'Azure',
            'bert': 'BERT',
            'c#': 'C#',
            'c++': 'C++',
            'ci/cd': 'CI/CD',
            'css': 'CSS',
            'gcp': 'GCP',
            'gpt': 'GPT',
            'html': 'HTML',
            'html/css': 'HTML/CSS',
            'llm': 'LLM',
            'mlflow': 'MLflow',
            'nlp': 'NLP',
            'node.js': 'Node.js',
            'nosql': 'NoSQL',
            'opencv': 'OpenCV',
            'pandas': 'Pandas',
            'pytorch': 'PyTorch',
            'sql': 'SQL',
            'vue': 'Vue',
            'vue.js': 'Vue.js',
        }
        return known_casing.get(skill.lower(), skill.title())

    def normalize_skill(self, skill: str) -> Union[str, None]:
        """Return canonical taxonomy spelling for a skill-like string if known."""
        if not skill:
            return None
        cleaned = skill.strip().strip(",.;:()[]{}")
        return self.known_skill_map.get(cleaned.lower())

    def extract_known_skills(self, text: str) -> List[str]:
        """Extract known taxonomy skills and aliases directly from free text."""
        if not text:
            return []

        found = []
        seen = set()
        # Longest first prevents "Java" from claiming "JavaScript" context first.
        for alias, canonical in sorted(self.known_skill_map.items(), key=lambda x: len(x[0]), reverse=True):
            pattern = rf'(?<![A-Za-z0-9+#.]){re.escape(alias)}(?![A-Za-z0-9+#.])'
            if re.search(pattern, text, flags=re.IGNORECASE) and canonical.lower() not in seen:
                found.append(canonical)
                seen.add(canonical.lower())
        return found

    def get_embedding(self, text: str):
        return self.model.encode(text, convert_to_tensor=True)

    def get_similarity(self, text1: str, text2: str) -> float:
        """Get semantic similarity (0.0 to 1.0) between two texts."""
        emb1 = self.get_embedding(text1)
        emb2 = self.get_embedding(text2)
        return float(util.pytorch_cos_sim(emb1, emb2)[0])

    # ✅ RESTORED: Single Item Classification (Fixes the AttributeError)
    def classify_category(self, skill: str) -> str:
        """
        Zero-Shot Classification for a single skill.
        Assigns a category based on semantic proximity to pre-computed anchors.
        """
        canonical = self.normalize_skill(skill) or skill
        known_category = self.known_skill_categories.get(canonical.lower())
        if known_category:
            return known_category

        # Encode the single skill
        skill_emb = self.model.encode(canonical, convert_to_tensor=True)
        
        # Compare against pre-computed category embeddings
        scores = util.pytorch_cos_sim(skill_emb, self.cat_embs)[0]
        
        # Find index of highest score
        best_idx = torch.argmax(scores).item()
        
        return self.cat_keys[best_idx]

    # ✅ RESTORED: Single Item Matcher
    def find_best_match(self, query: str, options: List[str], threshold: float = 0.65) -> Tuple[Union[str, None], float]:
        """
        Finds the best matching string in a list of options.
        """
        if not options: return None, 0.0
        
        query_emb = self.model.encode(query, convert_to_tensor=True)
        option_embs = self.model.encode(options, convert_to_tensor=True)
        
        scores = util.pytorch_cos_sim(query_emb, option_embs)[0]
        best_idx = torch.argmax(scores).item()
        best_score = float(scores[best_idx])
        
        if best_score >= threshold:
            return options[best_idx], best_score
            
        return None, 0.0

    # 🚀 BATCH METHOD: Filter Skills
    def batch_filter_skills(self, candidates: List[str], threshold: float = 0.35) -> List[str]:
        """
        Filters a list of candidates to keep only technical skills.
        Uses Matrix Multiplication for speed.
        """
        if not candidates:
            return []

        valid_skills = []
        seen = set()
        unknown_candidates = []

        for candidate in candidates:
            canonical = self.normalize_skill(candidate)
            if canonical:
                key = canonical.lower()
                if key not in seen:
                    valid_skills.append(canonical)
                    seen.add(key)
            else:
                unknown_candidates.append(candidate)

        if not unknown_candidates:
            return valid_skills

        candidate_embs = self.model.encode(unknown_candidates, convert_to_tensor=True)
        
        # Compare all candidates against all technical anchors
        cosine_scores = util.pytorch_cos_sim(candidate_embs, self.skill_anchor_embs)
        
        # Max score per candidate
        max_scores, _ = torch.max(cosine_scores, dim=1)
        
        for i, score in enumerate(max_scores):
            if score.item() > threshold:
                candidate = unknown_candidates[i]
                key = candidate.lower()
                if key not in seen:
                    valid_skills.append(candidate)
                    seen.add(key)
                
        return valid_skills

    # 🚀 BATCH METHOD: Categorize Skills
    def batch_classify_categories(self, skills: List[str]) -> Dict[str, List[str]]:
        """
        Classifies a list of skills into categories using matrix multiplication.
        """
        if not skills:
            return {}

        categorized = {k: [] for k in self.cat_keys}
        unknown_skills = []

        for skill in skills:
            canonical = self.normalize_skill(skill) or skill
            known_category = self.known_skill_categories.get(canonical.lower())
            if known_category in categorized:
                categorized[known_category].append(canonical)
            else:
                unknown_skills.append(canonical)

        if unknown_skills:
            skill_embs = self.model.encode(unknown_skills, convert_to_tensor=True)
            scores = util.pytorch_cos_sim(skill_embs, self.cat_embs)
            best_category_indices = torch.argmax(scores, dim=1)

            for i, cat_idx in enumerate(best_category_indices):
                cat_name = self.cat_keys[cat_idx.item()]
                categorized[cat_name].append(unknown_skills[i])
            
        return categorized
