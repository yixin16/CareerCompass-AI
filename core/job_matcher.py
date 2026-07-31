"""
Intelligent Job Matcher
Uses Vector Similarity to match skills regardless of exact naming.
Updated for Batch Processing (High Performance).
"""

import re
from typing import Dict, List, Any
from core.semantic_matcher import SemanticMatcher
from utils.logger import logger
from config import MATCHING_WEIGHTS

class IntelligentJobMatcher:
    def __init__(self):
        self.ai = SemanticMatcher()
        self.weights = MATCHING_WEIGHTS

    def extract_job_requirements(self, job_desc: str, job_title: str) -> Dict:
        """
        Extracts requirements dynamically using AI validation.
        UPDATED: Uses Batch Processing for speed.
        """
        # 1. Extract potential technical nouns (Heuristic Regex)
        # We look for Capitalized words or special tech terms like C++, .NET
        known_candidates = self.ai.extract_known_skills(f"{job_title} {job_desc}")
        candidates = set(re.findall(
            r'\b[A-Z][a-zA-Z0-9+#]*\b|\b\.NET\b|\bNode\.js\b', 
            job_desc
        ))
        
        # Define stopwords to filter noise
        stopwords = {
            "The", "A", "To", "For", "Of", "In", "And", "With", "We", "You", "Our", "Are", "Is",
            "Job", "Role", "Team", "Work", "Experience", "Skills", "Requirements", "Degree",
            "Bachelor", "Master", "PhD", "Computer", "Science", "Engineering", "Apply",
            "Responsibility", "Duties", "Qualifications", "Preferred", "Plus", "Strong",
            "Knowledge", "Understanding", "Proficiency", "Years", "Location", "Remote",
            "Global", "Local", "Business", "Client", "Service", "Solution"
        }
        
        filtered_candidates = [
            c for c in candidates 
            if len(c) > 1 and c not in stopwords and not c.isdigit()
        ]
        all_candidates = known_candidates + filtered_candidates
        
        # 2. AI VALIDATION (The Fix: Using Batch Processing)
        # Instead of calling .is_technical_skill() in a loop, we filter all at once.
        if all_candidates:
            required_skills = self.ai.batch_filter_skills(
                all_candidates,
                threshold=0.45
            )
        else:
            required_skills = []

        # Preserve order while removing duplicates.
        deduped_required = []
        seen = set()
        for skill in required_skills:
            key = skill.lower()
            if key not in seen:
                deduped_required.append(skill)
                seen.add(key)
                
        return {
            'required_skills': deduped_required,
            'job_title_features': job_title.lower().split()
        }

    def _calculate_gap_severity(self, missing_count: int, total_count: int) -> str:
        """Determine how severe the skill gap is."""
        if total_count == 0:
            return "None"
        
        ratio = missing_count / total_count
        
        if ratio == 0:
            return "None - Perfect Match"
        elif ratio <= 0.2:
            return "Minor"
        elif ratio <= 0.4:
            return "Moderate"
        elif ratio <= 0.6:
            return "Significant"
        else:
            return "Critical"

    def calculate_skill_match(self, resume_profile: Dict, job_req: Dict) -> Dict:
        """
        Matches Resume Skills (Flattened) vs Job Requirements using Semantic AI.
        """
        # Flatten resume skills into a single list
        resume_skill_list = []
        for cat, skills in resume_profile.get('skills_by_category', {}).items():
            for s in skills:
                # Handle both dict format and string format
                if isinstance(s, dict):
                    skill_name = s.get('skill', '')
                else:
                    skill_name = str(s)

                canonical = self.ai.normalize_skill(skill_name) or skill_name
                if canonical:
                    resume_skill_list.append(canonical)
        resume_skill_list = list(dict.fromkeys(resume_skill_list))
        
        matched = []
        missing = []
        ai_insights = []
        
        required = job_req.get('required_skills', [])
        
        if not required:
            return {
                'score': 0, 
                'required_coverage': 0.0,
                'gap_severity': "Unknown",
                'matched_required': [], 
                'missing_required': [], 
                'ai_insights': [],
                'details': 'No clear requirements found'
            }

        for req in required:
            # 1. Try Exact Match (Fastest)
            # Case-insensitive check
            if any(req.lower() == r.lower() for r in resume_skill_list):
                matched.append({'skill': req, 'method': 'Exact'})
                continue
                
            # 2. Try AI Semantic Match (Slower but Smarter)
            # Note: Since find_best_match is a semantic operation, we keep it here.
            # (It's 1-to-N comparison, which is fast enough for ~50 resume skills)
            best_match, score = self.ai.find_best_match(req, resume_skill_list, threshold=0.70)
            
            if best_match:
                matched.append({'skill': req, 'method': 'AI', 'matched_with': best_match})
                ai_insights.append(f"🧠 AI Inference: Job asked for '{req}', matched with your '{best_match}'")
            else:
                missing.append(req)
        
        # Calculate scores
        score = len(matched) / max(len(required), 1)
        severity = self._calculate_gap_severity(len(missing), len(required))
        
        return {
            'score': round(score, 3),
            'required_coverage': round(score * 100, 1),
            'gap_severity': severity,
            'matched_required': matched,
            'missing_required': missing,
            'ai_insights': ai_insights,
            'match_count': len(matched),
            'total_reqs': len(required)
        }

    @staticmethod
    def _title_tokens(value: str) -> set:
        return set(re.findall(r'[a-z]+', str(value or '').lower())) - {
            'senior', 'junior', 'lead', 'staff', 'principal', 'engineer',
            'developer', 'specialist', 'associate', 'the', 'and',
        }

    def _closest_target_profile(self, resume_profile: Dict, job_title: str):
        candidates = resume_profile.get('target_role_profiles', []) or []
        if not candidates:
            return None, 0.0
        scored = [
            (candidate, float(self.ai.get_similarity(job_title, candidate.get('target_role', '')) or 0))
            for candidate in candidates
        ]
        return max(scored, key=lambda item: item[1])

    def _professional_skill_names(self, resume_profile: Dict) -> set:
        names = set()
        for category in resume_profile.get('skills_by_category', {}).values():
            for item in category:
                if not isinstance(item, dict):
                    continue
                if any(evidence.get('type') == 'employment' for evidence in item.get('evidence', [])):
                    canonical = self.ai.normalize_skill(item.get('skill', '')) or item.get('skill', '')
                    if canonical:
                        names.add(str(canonical).lower())
        return names

    @staticmethod
    def _years_fit_score(relevant_years: float, required_years: int) -> float:
        if required_years == 0:
            return 1.0
        difference = float(relevant_years or 0) - required_years
        if difference >= 0:
            return 1.0
        if difference >= -1:
            return 0.8
        if difference >= -3:
            return 0.5
        return 0.2

    def calculate_experience_match(
        self,
        resume_profile_or_years,
        job_desc: str,
        job_title: str = '',
        required_skills: List[str] = None,
    ) -> Dict:
        """Match relevant duration, role scope, and professional technology evidence."""
        req_years_match = re.search(
            r'(\d+)(?:\s*(?:-|to)\s*\d+)?\+?\s*years?',
            str(job_desc or '').lower(),
        )
        required_years = int(req_years_match.group(1)) if req_years_match else 0

        # Retain the public years-only call for older integrations.
        if not isinstance(resume_profile_or_years, dict):
            relevant_years = float(resume_profile_or_years or 0)
            years_fit = self._years_fit_score(relevant_years, required_years)
            return {
                'score': years_fit,
                'required_years': required_years,
                'relevant_years': relevant_years,
                'years_fit': years_fit,
                'role_scope_alignment': None,
                'professional_technology_alignment': None,
                'years_analysis': (
                    'Not specified' if required_years == 0
                    else f"Relevant experience: {relevant_years:g} years; requirement: {required_years}+ years"
                ),
                'calculation_basis': 'legacy_years_only',
            }

        resume_profile = resume_profile_or_years
        total_years = float(resume_profile.get('experience', {}).get('total_years', 0) or 0)
        history = resume_profile.get('employment_history', []) or []
        required_skills = required_skills or []
        required_normalized = {
            str(self.ai.normalize_skill(skill) or skill).lower() for skill in required_skills
        }
        title_tokens = self._title_tokens(job_title)
        relevant_jobs = []
        for job in history:
            role_overlap = title_tokens & self._title_tokens(job.get('role', ''))
            job_skills = {
                str(self.ai.normalize_skill(skill) or skill).lower()
                for skill in job.get('skills_used', [])
            }
            if role_overlap or (required_normalized and job_skills & required_normalized):
                relevant_jobs.append(job)

        closest_target, target_similarity = self._closest_target_profile(resume_profile, job_title)
        direct_relevant_years = min(
            sum(float(job.get('duration_years', 0) or 0) for job in relevant_jobs),
            total_years,
        )
        target_relevant_years = (
            float(closest_target.get('relevant_years', 0) or 0)
            if closest_target and target_similarity >= 0.45 else 0.0
        )
        if history:
            relevant_years = min(max(direct_relevant_years, target_relevant_years), total_years)
        else:
            # Older profiles may have a verified total without structured roles.
            relevant_years = total_years
        years_fit = self._years_fit_score(relevant_years, required_years)

        scope_scores = [
            float(job.get('role_scope_score', 0) or 0) for job in relevant_jobs
        ]
        if closest_target and target_similarity >= 0.45:
            scope_scores.append(float(closest_target.get('role_scope_score', 0) or 0))
        if scope_scores:
            role_scope_alignment = max(scope_scores) / 100
        else:
            maturity_scope = resume_profile.get('experience', {}).get(
                'professional_maturity', {}
            ).get('components', {}).get('role_scope')
            role_scope_alignment = float(maturity_scope or 0) / 100

        professional_skills = self._professional_skill_names(resume_profile)
        matched_professional = sorted(required_normalized & professional_skills)
        if required_normalized:
            technology_alignment = len(matched_professional) / len(required_normalized)
        elif closest_target and target_similarity >= 0.45:
            technology_alignment = float(closest_target.get('technical_depth_score', 0) or 0) / 100
        elif relevant_jobs:
            technology_alignment = max(
                float(job.get('technology_evidence_score', 0) or 0) for job in relevant_jobs
            ) / 100
        else:
            technology_alignment = 0.0

        score = (
            years_fit * 0.50
            + min(max(role_scope_alignment, 0.0), 1.0) * 0.25
            + min(max(technology_alignment, 0.0), 1.0) * 0.25
        )
        years_analysis = (
            'No explicit years requirement; relevant professional evidence was assessed.'
            if required_years == 0
            else f"Relevant experience: {relevant_years:g} years; requirement: {required_years}+ years"
        )
        return {
            'score': round(score, 3),
            'required_years': required_years,
            'relevant_years': round(relevant_years, 1),
            'years_fit': round(years_fit, 3),
            'role_scope_alignment': round(role_scope_alignment, 3),
            'professional_technology_alignment': round(technology_alignment, 3),
            'matched_professional_skills': matched_professional,
            'relevant_roles': [job.get('role', 'Unknown Role') for job in relevant_jobs],
            'closest_target_role': closest_target.get('target_role') if closest_target else None,
            'years_analysis': years_analysis,
            'breakdown': {
                'required_relevant_years_fit': round(years_fit * 0.50, 3),
                'relevant_role_scope': round(role_scope_alignment * 0.25, 3),
                'professional_technology_alignment': round(technology_alignment * 0.25, 3),
            },
            'calculation_basis': 'relevant_years_role_scope_and_professional_technology',
        }

    def _generate_insights(self, skill_res: Dict) -> Dict:
        """Generate human-readable insights for the report."""
        strengths = []
        talking_points = []
        
        # Generate strengths based on matches
        if skill_res['matched_required']:
            top_skills = [m['skill'] for m in skill_res['matched_required'][:3]]
            strengths.append(f"Strong technical match for: {', '.join(top_skills)}")
        else:
            strengths.append("General profile alignment")
            
        if skill_res['ai_insights']:
            strengths.append(f"AI identified {len(skill_res['ai_insights'])} transferable skills")

        # Generate talking points
        if skill_res['matched_required']:
            skill = skill_res['matched_required'][0]['skill']
            talking_points.append(f"Highlight your practical experience with {skill}")
            
        if skill_res['missing_required']:
            missing = skill_res['missing_required'][0]
            talking_points.append(f"Address how you plan to learn {missing} quickly")

        return {
            'strengths_to_highlight': strengths,
            'talking_points': talking_points,
            'gaps_to_address': skill_res['missing_required'],
            'ai_matches': skill_res['ai_insights']
        }

    def _generate_action_items(self, skill_res: Dict) -> List[str]:
        """Generate actionable advice."""
        actions = []
        
        if skill_res['missing_required']:
            top_missing = skill_res['missing_required'][:2]
            actions.append(f"Prioritize learning: {', '.join(top_missing)}")
        
        if skill_res['score'] > 0.7:
            actions.append("Tailor resume summary to match job keywords")
        else:
            actions.append("Focus on bridging critical skill gaps before applying")
            
        return actions

    def match_with_intelligent_insights(self, resume_profile: Dict, job: Dict) -> Dict:
        """Main matching function called by main.py"""
        
        # 1. Extract Requirements
        job_desc = job.get('description', '')
        job_title = job.get('title', '')
        
        # The key fix is inside this method call
        job_reqs = self.extract_job_requirements(job_desc, job_title)
        
        # 2. Calculate Skill Match
        skill_res = self.calculate_skill_match(resume_profile, job_reqs)
        
        # 3. Calculate evidence-aware Experience Match
        exp_res = self.calculate_experience_match(
            resume_profile,
            job_desc,
            job_title,
            job_reqs.get('required_skills', []),
        )
        
        # 4. Semantic Title Match against real employment and selected target roles.
        candidate_titles = [
            item.get('target_role', '')
            for item in resume_profile.get('target_role_profiles', [])
            if item.get('target_role')
        ]
        candidate_titles.extend(
            job_item.get('role', '')
            for job_item in resume_profile.get('employment_history', [])
            if job_item.get('role') and job_item.get('role') != 'Unknown Role'
        )
        candidate_titles = list(dict.fromkeys(candidate_titles))
        if candidate_titles:
            title_candidates = [
                (title, float(self.ai.get_similarity(job_title, title) or 0))
                for title in candidate_titles
            ]
            candidate_title_proxy, title_sim = max(title_candidates, key=lambda item: item[1])
        else:
            candidate_title_proxy = 'Candidate professional profile'
            title_sim = float(self.ai.get_similarity(job_title, candidate_title_proxy) or 0)
        title_sim = min(max(title_sim, 0.0), 1.0)
        
        # 5. Final Weighted Score
        raw_final_score = (
            skill_res['score'] * self.weights.get('skills', 0.60)
            + title_sim * self.weights.get('title', 0.20)
            + exp_res['score'] * self.weights.get('experience', 0.20)
        )

        data_quality = job.get('data_quality', 'unknown')
        is_partial = data_quality == 'search_snippet_partial'
        score_capped = is_partial and raw_final_score > 0.60
        final_score = min(raw_final_score, 0.60) if is_partial else raw_final_score
        confidence_by_quality = {
            'verified_job_page': 1.0,
            'search_snippet_partial': 0.5,
            'synthetic_demo': 0.0,
        }
        score_confidence = confidence_by_quality.get(data_quality, 0.5)
        
        # 6. Determine Match Quality & Priority
        if final_score >= 0.8:
            match_quality = "Excellent"
            priority = "🔥 URGENT"
            recommendation = "Apply immediately"
        elif final_score >= 0.65:
            match_quality = "Strong"
            priority = "✅ HIGH"
            recommendation = "Highly recommended"
        elif final_score >= 0.5:
            match_quality = "Good"
            priority = "📝 MEDIUM"
            recommendation = "Good opportunity"
        else:
            match_quality = "Weak"
            priority = "⚠️ LOW"
            recommendation = "Focus on skills"
            
        # 7. Generate Insights
        insights = self._generate_insights(skill_res)
        action_items = self._generate_action_items(skill_res)

        return {
            'job_title': job_title,
            'company': job.get('company') or 'Employer not disclosed',
            'company_source': job.get('company_source', 'not_disclosed'),
            'company_confidence': float(job.get('company_confidence', 0.0) or 0.0),
            'company_inferred': bool(job.get('company_inferred', False)),
            'location': job.get('location', 'N/A'),
            'url': job.get('url', '#'),
            'source': job.get('source', 'Unknown'),
            'is_synthetic': bool(job.get('is_synthetic', False)),
            'data_quality': data_quality,
            'description_source': job.get('description_source', 'unknown'),
            'partial_reason': job.get('partial_reason'),
            'retrieved_at': job.get('retrieved_at'),
            'overall_score': round(final_score, 2),
            'score_confidence': score_confidence,
            'score_capped': score_capped,
            'match_quality': match_quality,
            'priority': priority,
            'recommendation': recommendation,
            'skill_match': skill_res,
            'experience_match': exp_res,
            'title_match': {
                'score': round(title_sim, 3),
                'candidate_title_proxy': candidate_title_proxy,
                'candidate_titles_considered': candidate_titles,
            },
            'score_breakdown': {
                'skills': round(skill_res['score'] * self.weights.get('skills', 0.60), 3),
                'title': round(title_sim * self.weights.get('title', 0.20), 3),
                'experience': round(exp_res['score'] * self.weights.get('experience', 0.20), 3),
            },
            'insights': insights,
            'action_items': action_items,
            # IMPORTANT: Pass raw data for the Resume Tailor feature
            'raw_text': job_desc 
        }
