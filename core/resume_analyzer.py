"""
Ultra-Intelligent Resume Analyzer (Enhanced v2.0)
Extracts structured data, calculates true experience timeline, utilizes vectorized NLP,
generates candidate profile summary, and provides actionable insights.
"""

import re
from typing import Dict, List, Tuple
from datetime import datetime
from collections import Counter
from utils.logger import logger
from core.semantic_matcher import SemanticMatcher


class UltraIntelligentResumeAnalyzer:
    def __init__(self):
        self.ai = SemanticMatcher()
        
        # Enhanced skill proficiency keywords
        self.proficiency_keywords = {
            'expert': ['expert', 'advanced', 'proficient', 'architect', 'lead', 'master', 
                      'specialist', 'guru', 'ninja', 'rockstar', '10+ years', '5+ years'],
            'intermediate': ['intermediate', 'solid', 'good', 'working knowledge', 'hands-on',
                           'experienced', 'comfortable', '3+ years', '2+ years'],
            'beginner': ['basic', 'familiar', 'learning', 'junior', 'exposure', 'beginner',
                        'entry-level', 'trainee', 'intern', 'studied', 'coursework']
        }
        
        # Industry recognition keywords
        self.achievement_keywords = [
            'award', 'recognition', 'achievement', 'published', 'patent', 'certified',
            'featured', 'speaker', 'presented', 'winner', 'finalist', 'top performer',
            'promoted', 'led', 'built', 'founded', 'launched', 'improved', 'increased',
            'reduced', 'optimized', 'achieved', 'delivered', 'managed'
        ]
        
    def extract_skills_dynamically(self, text: str) -> Dict:
        """
        Optimized Pipeline with Enhanced Proficiency Detection:
        1. Heuristic Extraction (Broad net)
        2. Vectorized Batch Validation (Fast filtering)
        3. Vectorized Categorization
        4. Context-Aware Proficiency Scoring
        """
        logger.info("  🧠 AI scanning for technical skills...")
        
        # 1. Candidate Extraction (Heuristics)
        pattern = r'\b[A-Z][a-zA-Z0-9]*\+?\+?#?(?:\s[A-Z][a-zA-Z0-9]*\+?)*\b|\b\.NET\b|\bNode\.js\b|\bReact\.js\b|\bVue\.js\b'
        raw_candidates = set(re.findall(pattern, text))
        known_skill_candidates = self.ai.extract_known_skills(text)
        
        stopwords = {
            "The", "A", "An", "In", "On", "To", "For", "Of", "And", "With", "By", "At", "From",
            "Work", "Experience", "Education", "University", "College", "School", "Institute",
            "Bachelor", "Master", "PhD", "Diploma", "Degree", "Certified", "Certificate",
            "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
            "January", "February", "March", "April", "May", "June", "July", "August", 
            "September", "October", "November", "December",
            "Present", "Current", "Date", "Year", "Month", "Project", "Role", "Manager", 
            "Team", "Member", "Senior", "Junior", "Lead", "Associate", "Developer", 
            "Engineer", "Analyst", "Consultant", "About", "Skills", "Technologies"
        }
        
        clean_candidates = []
        for c in raw_candidates:
            c_clean = c.strip().strip(',').strip('.')
            if len(c_clean) > 1 and c_clean not in stopwords and not c_clean.isdigit():
                clean_candidates.append(c_clean)
        
        candidate_list = []
        seen_candidates = set()
        for candidate in known_skill_candidates + clean_candidates:
            key = candidate.lower()
            if key not in seen_candidates:
                candidate_list.append(candidate)
                seen_candidates.add(key)
            if len(candidate_list) >= 250:
                break
        
        # 2. BATCH Validation
        valid_skill_names = self.ai.batch_filter_skills(candidate_list, threshold=0.40)
        
        # 3. BATCH Categorization
        categorized_skills = self.ai.batch_classify_categories(valid_skill_names)
        
        # 4. Attach Enhanced Proficiency with Context
        final_skills = {}
        for category, skills in categorized_skills.items():
            final_skills[category] = []
            for skill in skills:
                proficiency_score, proficiency_level = self._estimate_proficiency_enhanced(text, skill)
                final_skills[category].append({
                    'skill': skill,
                    'proficiency': proficiency_score,
                    'proficiency_level': proficiency_level,  # "Expert", "Intermediate", "Beginner"
                    'frequency': text.lower().count(skill.lower())
                })
        
        # Sort skills within each category by proficiency
        for category in final_skills:
            final_skills[category].sort(key=lambda x: x['proficiency'], reverse=True)
        
        total = sum(len(x) for x in final_skills.values())
        logger.info(f"  ✓ AI identified {total} skills across {len(final_skills)} categories.")
        return final_skills

    def _estimate_proficiency_enhanced(self, text: str, skill: str) -> Tuple[float, str]:
        """
        Enhanced proficiency estimation with multi-factor analysis.
        Returns (score, level_label)
        """
        try:
            matches = [m.start() for m in re.finditer(re.escape(skill), text, re.IGNORECASE)]
            if not matches: 
                return 0.75, "Intermediate"
            
            scores = []
            frequency_bonus = min(len(matches) * 0.05, 0.15)  # Max 15% bonus for frequency
            
            for idx in matches:
                window = text[max(0, idx-100):min(len(text), idx+100)].lower()
                
                # Check for expert indicators
                if any(keyword in window for keyword in self.proficiency_keywords['expert']):
                    scores.append(0.95)
                # Check for beginner indicators
                elif any(keyword in window for keyword in self.proficiency_keywords['beginner']):
                    scores.append(0.50)
                # Check for intermediate indicators
                elif any(keyword in window for keyword in self.proficiency_keywords['intermediate']):
                    scores.append(0.75)
                else:
                    # Default based on context
                    # Check if skill is in a project description (likely hands-on)
                    if any(word in window for word in ['built', 'developed', 'implemented', 'created', 'designed']):
                        scores.append(0.80)
                    else:
                        scores.append(0.70)
            
            base_score = max(scores) if scores else 0.70
            final_score = min(base_score + frequency_bonus, 1.0)
            
            # Determine level label
            if final_score >= 0.85:
                level = "Expert"
            elif final_score >= 0.65:
                level = "Intermediate"
            else:
                level = "Beginner"
            
            return final_score, level
            
        except Exception:
            return 0.75, "Intermediate"

    def _extract_contact_info(self, text: str) -> Dict:
        """Enhanced contact extraction with validation."""
        email = re.search(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text)
        phone = re.search(r'(?:\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}', text)
        name = self._extract_candidate_name(text)
        
        # Enhanced link extraction
        linkedin = re.search(r'(?:https?://)?(?:www\.)?linkedin\.com/in/([a-zA-Z0-9_-]+)', text)
        github = re.search(r'(?:https?://)?(?:www\.)?github\.com/([a-zA-Z0-9_-]+)', text)
        portfolio = re.search(r'(?:https?://)?(?:www\.)?([a-zA-Z0-9-]+\.(?:com|io|dev|me|portfolio))', text)
        
        links = []
        if linkedin:
            links.append({'type': 'LinkedIn', 'url': linkedin.group(0)})
        if github:
            links.append({'type': 'GitHub', 'url': github.group(0)})
        if portfolio and not any(domain in portfolio.group(0) for domain in ['linkedin', 'github']):
            links.append({'type': 'Portfolio', 'url': portfolio.group(0)})
        
        return {
            'name': name,
            'email': email.group(0) if email else None,
            'phone': phone.group(0) if phone else None,
            'links': links,
            'has_digital_presence': len(links) > 0
        }

    def _extract_candidate_name(self, text: str) -> str:
        """Best-effort candidate name extraction from the first few resume lines."""
        for line in text.splitlines()[:8]:
            candidate = line.strip()
            if not candidate or len(candidate) > 60:
                continue
            if any(token in candidate.lower() for token in ["@", "http", "linkedin", "github", "resume", "curriculum"]):
                continue
            if re.fullmatch(r"[A-Z][A-Za-z'.-]+(?:\s+[A-Z][A-Za-z'.-]+){1,3}", candidate):
                return candidate
        return "Candidate"

    def _calculate_experience_robust(self, text: str) -> Dict:
        """Calculate working years from employment dates, not skill seniority."""
        current_year = datetime.now().year
        total_years = 0
        work_section = self._extract_work_experience_section(text)
        experience_text = work_section or text
        calculation_source = "work_experience_section" if work_section else "resume_date_ranges"

        intervals = self._extract_experience_intervals(experience_text, current_year)
        if intervals:
            merged = []
            for start, end in sorted(intervals):
                if not merged or start > merged[-1][1]:
                    merged.append([start, end])
                else:
                    merged[-1][1] = max(merged[-1][1], end)

            total_years = round(sum(end - start for start, end in merged), 1)

        # Fallback: Extract explicit year mentions
        if total_years == 0:
            text_years = re.findall(
                r'(\d+(?:\.\d+)?)\+?\s*years?(?:\s+of)?\s+(?:work|professional|industry|relevant\s+)?experience',
                text.lower(),
            )
            if text_years:
                valid_years = [float(y) for y in text_years if float(y) < 40]
                if valid_years:
                    total_years = max(valid_years)
                    calculation_source = "explicit_work_experience_statement"

        seniority = self.seniority_from_years(total_years)
        
        return {
            'total_years': total_years, 
            'seniority_level': seniority,
            'career_stage': self._determine_career_stage(total_years),
            'calculation_source': calculation_source,
            'career_level_basis': 'working_years',
        }

    @staticmethod
    def _extract_work_experience_section(text: str) -> str:
        """Return a dedicated employment section without education/project dates."""
        if not text:
            return ""

        start_pattern = re.compile(
            r'^(?:professional\s+experience|work\s+experience|employment\s+history|'
            r'work\s+history|career\s+history|experience)\s*:?[\s-]*$',
            re.IGNORECASE,
        )
        end_pattern = re.compile(
            r'^(?:education|academic\s+background|skills|technical\s+skills|projects|'
            r'certifications?|awards?|publications?|volunteer(?:ing)?|languages?|'
            r'professional\s+summary|summary|references?)\s*:?[\s-]*$',
            re.IGNORECASE,
        )
        lines = text.splitlines()
        start_index = None
        for index, line in enumerate(lines):
            if start_pattern.fullmatch(line.strip()):
                start_index = index + 1
                break
        if start_index is None:
            return ""

        section_lines = []
        for line in lines[start_index:]:
            if end_pattern.fullmatch(line.strip()):
                break
            section_lines.append(line)
        return "\n".join(section_lines).strip()

    def _extract_experience_intervals(self, text: str, current_year: int) -> List[Tuple[int, int]]:
        """Extract year ranges such as 'Jan 2020 - Present' or '2019 to 2022'."""
        month = r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*'
        year = r'(?:19|20)\d{2}'
        present = r'(?:Present|Current|Now)'
        token = rf'(?:{month}\s+)?(?:{year}|{present})'
        pattern = rf'\b(?P<start>{token})\s*(?:-|–|—|to)\s*(?P<end>{token})\b'

        intervals = []
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            line_start = text.rfind('\n', 0, match.start()) + 1
            line_end = text.find('\n', match.end())
            if line_end == -1:
                line_end = len(text)
            current_line = text[line_start:line_end]
            line_without_range = current_line.replace(match.group(0), "").strip(" ,-–—|")
            if line_without_range:
                context = current_line
            else:
                previous_line_start = text.rfind('\n', 0, max(0, line_start - 1)) + 1
                context = text[previous_line_start:line_end]
            if self._is_non_work_date_context(context):
                continue
            start_year = self._year_from_token(match.group('start'), current_year)
            end_year = self._year_from_token(match.group('end'), current_year)
            if start_year and end_year and start_year <= end_year and (end_year - start_year) < 40:
                intervals.append((start_year, end_year))
        return intervals

    @staticmethod
    def _is_non_work_date_context(context: str) -> bool:
        """Reject academic, certification, and project date ranges as work history."""
        return bool(re.search(
            r'\b(?:education|academic|university|college|school|bachelor|master|phd|'
            r'degree|diploma|coursework|certification|certificate|personal\s+project|'
            r'academic\s+project)\b',
            context,
            re.IGNORECASE,
        ))

    def _extract_employment_history(self, text: str) -> List[Dict]:
        """Extract dated employment records with evidence and confidence."""
        current_year = datetime.now().year
        source = self._extract_work_experience_section(text) or text
        lines = [line.strip() for line in source.splitlines() if line.strip()]
        month = r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*'
        year = r'(?:19|20)\d{2}'
        present = r'(?:Present|Current|Now)'
        token = rf'(?:{month}\s+)?(?:{year}|{present})'
        date_pattern = re.compile(
            rf'(?P<start>{token})\s*(?:-|–|—|to)\s*(?P<end>{token})',
            re.IGNORECASE,
        )
        dated_lines = []
        for index, line in enumerate(lines):
            match = date_pattern.search(line)
            if match and not self._is_non_work_date_context(line):
                dated_lines.append((index, match))

        records = []
        previous_boundary = 0
        role_pattern = re.compile(
            r'\b(?:engineer|developer|scientist|analyst|architect|manager|consultant|'
            r'specialist|designer|administrator|director|lead|intern|officer|executive|'
            r'researcher|technician|coordinator|associate|founder|head)\b',
            re.IGNORECASE,
        )
        for position, (line_index, match) in enumerate(dated_lines):
            header_start = max(previous_boundary, line_index - 2)
            header_lines = lines[header_start:line_index]
            inline_header = line_index < len(lines) and lines[line_index][:match.start()].strip(" ,-–—|")
            if inline_header:
                header_lines.append(inline_header)

            candidates = [line for line in header_lines if len(line) <= 100 and not line.startswith(("•", "-"))]
            role = next((line for line in reversed(candidates) if role_pattern.search(line)), "Unknown Role")
            company = next((line for line in reversed(candidates) if line != role), "Unknown Company")
            if " at " in role.lower():
                role_parts = re.split(r'\s+at\s+', role, maxsplit=1, flags=re.IGNORECASE)
                role, company = role_parts[0].strip(), role_parts[1].strip()
            elif " | " in role:
                role_parts = role.split(" | ", 1)
                role, company = role_parts[0].strip(), role_parts[1].strip()

            if position + 1 < len(dated_lines):
                next_line_index = dated_lines[position + 1][0]
                next_header_start = max(line_index + 1, next_line_index - 2)
            else:
                next_header_start = len(lines)
            responsibility_lines = lines[line_index + 1:next_header_start]
            responsibilities = [
                re.sub(r'^[•*\-–—]\s*', '', line).strip()
                for line in responsibility_lines
                if line and not date_pattern.search(line)
            ][:10]

            start_year = self._year_from_token(match.group("start"), current_year)
            end_year = self._year_from_token(match.group("end"), current_year)
            duration_years = round(max(0, end_year - start_year), 1)
            block_text = " ".join(candidates + responsibility_lines)
            skills_used = self.ai.extract_known_skills(block_text)
            achievements = [
                line for line in responsibilities
                if re.search(r'\d+(?:\.\d+)?%|\b\d+[KMB]\+?\b|\$\s?\d+', line, re.IGNORECASE)
            ]
            confidence = 0.45
            confidence += 0.20 if role != "Unknown Role" else 0
            confidence += 0.10 if company != "Unknown Company" else 0
            confidence += 0.20 if start_year and end_year else 0
            confidence += 0.05 if responsibilities else 0

            records.append({
                "company": company,
                "role": role,
                "start_date": match.group("start").strip(),
                "end_date": match.group("end").strip(),
                "start_year": start_year,
                "end_year": end_year,
                "duration_years": duration_years,
                "responsibilities": responsibilities,
                "achievements": achievements,
                "skills_used": skills_used,
                "confidence": round(min(confidence, 1.0), 2),
                "source_excerpt": " | ".join((candidates + [lines[line_index]])[-3:])[:240],
            })
            previous_boundary = line_index + 1

        return records

    @staticmethod
    def seniority_from_years(years: float) -> str:
        """Map verified working years to a general professional level."""
        if years >= 10:
            return "Staff/Principal"
        if years >= 7:
            return "Senior"
        if years >= 5:
            return "Mid-Senior"
        if years >= 2:
            return "Mid-Level"
        if years >= 1:
            return "Junior"
        return "Entry-Level"

    def _attach_skill_evidence(
        self,
        skills: Dict[str, List[Dict]],
        employment_history: List[Dict],
        text: str,
    ) -> Dict[str, List[Dict]]:
        """Attach professional/project evidence, duration, recency, and confidence."""
        for category_skills in skills.values():
            for skill_item in category_skills:
                skill_name = skill_item.get("skill", "")
                evidence = []
                professional_years = 0.0
                last_used_year = 0
                for job in employment_history:
                    if any(skill_name.lower() == used.lower() for used in job.get("skills_used", [])):
                        evidence.append({
                            "type": "employment",
                            "role": job.get("role"),
                            "company": job.get("company"),
                            "date_range": f"{job.get('start_date')} - {job.get('end_date')}",
                            "confidence": job.get("confidence", 0.5),
                        })
                        professional_years += job.get("duration_years", 0)
                        last_used_year = max(last_used_year, job.get("end_year", 0))

                if not evidence:
                    match = re.search(re.escape(skill_name), text, re.IGNORECASE)
                    if match:
                        context = text[max(0, match.start() - 80): min(len(text), match.end() + 120)]
                        evidence_type = "project" if re.search(r'\bproject\b', context, re.IGNORECASE) else "resume_mention"
                        evidence.append({
                            "type": evidence_type,
                            "context": re.sub(r'\s+', ' ', context).strip()[:200],
                            "confidence": 0.70 if evidence_type == "project" else 0.55,
                        })

                skill_item["evidence"] = evidence[:3]
                skill_item["evidence_count"] = len(evidence)
                skill_item["professional_years"] = round(professional_years, 1)
                skill_item["last_used_year"] = last_used_year or None
                skill_item["evidence_confidence"] = round(
                    max((item.get("confidence", 0) for item in evidence), default=0), 2
                )
        return skills

    @staticmethod
    def calculate_profile_completeness(profile: Dict) -> Dict:
        """Score actionable profile completeness across five equally weighted areas."""
        contact = profile.get("contact_info", {})
        history = profile.get("employment_history", [])
        achievements = profile.get("achievements", [])
        all_skills = [
            skill for category in profile.get("skills_by_category", {}).values()
            for skill in category if isinstance(skill, dict)
        ]
        contact_score = sum([
            8 if contact.get("name") and contact.get("name") != "Candidate" else 0,
            8 if contact.get("email") else 0,
            4 if contact.get("phone") else 0,
        ])
        dated_jobs = sum(bool(job.get("start_date") and job.get("end_date")) for job in history)
        timeline_score = min(20, (10 if history else 0) + (10 * dated_jobs / max(len(history), 1)))
        achievement_score = min(20, len(achievements) / 3 * 20)
        evidenced_skills = sum(bool(skill.get("evidence")) for skill in all_skills)
        skill_score = min(20, evidenced_skills / max(len(all_skills), 1) * 20)
        digital_score = min(20, len(contact.get("links", [])) / 2 * 20)
        dimensions = {
            "contact": round(contact_score),
            "employment_timeline": round(timeline_score),
            "quantified_achievements": round(achievement_score),
            "skill_evidence": round(skill_score),
            "digital_presence": round(digital_score),
        }
        missing = []
        if contact_score < 20:
            missing.append("Complete name, email, and phone details")
        if timeline_score < 20:
            missing.append("Verify roles, employers, and employment dates")
        if achievement_score < 20:
            missing.append("Add at least three quantified achievements")
        if skill_score < 15:
            missing.append("Connect important skills to work or project evidence")
        if digital_score < 20:
            missing.append("Add LinkedIn, GitHub, or portfolio links")
        return {
            "score": round(sum(dimensions.values())),
            "dimensions": dimensions,
            "missing_items": missing,
        }

    def build_target_role_profiles(self, profile: Dict, target_roles: List[str]) -> List[Dict]:
        """Build role-specific readiness using relevant jobs and evidenced skills."""
        history = profile.get("employment_history", [])
        all_skills = [
            skill.get("skill", "")
            for category in profile.get("skills_by_category", {}).values()
            for skill in category if isinstance(skill, dict)
        ]
        role_skill_map = {
            "data": {"Python", "SQL", "Pandas", "NumPy", "Machine Learning", "Tableau", "Power BI"},
            "machine learning": {"Python", "PyTorch", "TensorFlow", "Machine Learning", "Deep Learning", "Docker", "AWS"},
            "ai": {"Python", "PyTorch", "TensorFlow", "LLM", "NLP", "Machine Learning", "Docker"},
            "developer": {"Python", "Java", "JavaScript", "TypeScript", "SQL", "Docker", "Git"},
            "cloud": {"AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform", "Linux"},
        }
        results = []
        total_years = profile.get("experience", {}).get("total_years", 0)
        for target_role in target_roles:
            role_lower = target_role.lower()
            role_tokens = set(re.findall(r'[a-z]+', role_lower)) - {"senior", "junior", "lead", "engineer", "specialist"}
            expected_skills = set()
            for key, mapped_skills in role_skill_map.items():
                if key in role_lower:
                    expected_skills.update(mapped_skills)
            relevant_roles = []
            relevant_years = 0.0
            for job in history:
                job_tokens = set(re.findall(r'[a-z]+', job.get("role", "").lower()))
                job_skills = {skill.lower() for skill in job.get("skills_used", [])}
                expected_lower = {skill.lower() for skill in expected_skills}
                if role_tokens & job_tokens or job_skills & expected_lower:
                    relevant_roles.append(job.get("role", "Unknown Role"))
                    relevant_years += job.get("duration_years", 0)
            relevant_years = round(min(relevant_years, total_years), 1)
            matched_skills = sorted(
                skill for skill in all_skills
                if skill.lower() in {expected.lower() for expected in expected_skills}
            )
            missing_skills = sorted(expected_skills - set(matched_skills))
            skill_coverage = len(matched_skills) / max(len(expected_skills), 1)
            experience_coverage = min(relevant_years / 3, 1.0)
            readiness_score = round((skill_coverage * 0.60 + experience_coverage * 0.40) * 100)
            results.append({
                "target_role": target_role,
                "relevant_years": relevant_years,
                "total_working_years": total_years,
                "relevant_roles": list(dict.fromkeys(relevant_roles)),
                "matched_skills": matched_skills,
                "missing_foundational_skills": missing_skills[:8],
                "readiness_score": readiness_score,
                "role_level": self.seniority_from_years(relevant_years),
                "calculation_basis": "employment_role_and_evidenced_skill_overlap",
            })
        return results

    @staticmethod
    def _year_from_token(token: str, current_year: int) -> int:
        if re.search(r'\b(Present|Current|Now)\b', token, re.IGNORECASE):
            return current_year
        match = re.search(r'\b(?:19|20)\d{2}\b', token)
        return int(match.group(0)) if match else 0

    def _determine_career_stage(self, years: int) -> str:
        """Categorize career stage for better insights."""
        if years >= 10:
            return "Established Expert"
        elif years >= 5:
            return "Experienced Professional"
        elif years >= 2:
            return "Growing Professional"
        elif years >= 1:
            return "Early Career"
        else:
            return "Starting Career"

    def _extract_achievements(self, text: str) -> List[Dict]:
        """
        Extract quantifiable achievements and accomplishments.
        """
        achievements = []
        
        # Pattern for percentages and metrics
        metric_patterns = [
            r'(\d+)%\s*(?:increase|improvement|growth|reduction|decrease)',
            r'(?:increased|improved|reduced|decreased|boosted)\s*(?:by\s*)?(\d+)%',
            r'(\d+[KMB]?)\+?\s*(?:users|customers|clients|downloads|sales)',
            r'saved\s*\$?(\d+[KMB]?)',
            r'generated\s*\$?(\d+[KMB]?)',
        ]
        
        for pattern in metric_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                # Get surrounding context
                start = max(0, match.start() - 100)
                end = min(len(text), match.end() + 100)
                context = text[start:end].strip()
                
                achievements.append({
                    'metric': match.group(0),
                    'context': context[:200]  # Limit context length
                })
        
        # Extract award/recognition mentions
        for keyword in ['award', 'recognition', 'certified', 'published', 'patent']:
            pattern = rf'\b{keyword}\w*\b'
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                start = max(0, match.start() - 50)
                end = min(len(text), match.end() + 100)
                context = text[start:end].strip()
                achievements.append({
                    'type': 'recognition',
                    'keyword': match.group(0),
                    'context': context[:150]
                })
        
        return achievements[:10]  # Limit to top 10

    def _analyze_skill_diversity(self, skills: Dict) -> Dict:
        """
        Analyze skill diversity and breadth vs. depth.
        """
        total_skills = sum(len(skills_list) for skills_list in skills.values())
        num_categories = len(skills)
        
        # Calculate average skills per category
        avg_per_category = total_skills / num_categories if num_categories > 0 else 0
        
        # Determine profile type
        if num_categories >= 4 and avg_per_category >= 5:
            profile_type = "Full-Stack / Generalist"
            recommendation = "Strong breadth across multiple domains. Consider deepening expertise in 1-2 areas for senior roles."
        elif num_categories <= 2 and avg_per_category >= 8:
            profile_type = "Specialist / Expert"
            recommendation = "Deep expertise in focused areas. Consider adding complementary skills for versatility."
        elif num_categories >= 3 and avg_per_category <= 4:
            profile_type = "Broad Explorer"
            recommendation = "Good exposure to various technologies. Focus on building depth in core areas."
        else:
            profile_type = "Balanced Professional"
            recommendation = "Solid balance of breadth and depth. Continue building on strengths."
        
        # Identify strongest category
        strongest_category = max(skills.items(), key=lambda x: len(x[1]))[0] if skills else "N/A"
        
        return {
            'total_skills': total_skills,
            'num_categories': num_categories,
            'avg_skills_per_category': round(avg_per_category, 1),
            'profile_type': profile_type,
            'strongest_category': strongest_category,
            'recommendation': recommendation
        }

    def _derive_strengths(self, skills: Dict, exp_data: Dict, achievements: List) -> List[str]:
        """Enhanced strength identification with achievement integration."""
        strengths = []
        years = exp_data['total_years']
        
        # Experience-based strengths
        if years >= 10:
            strengths.append(f"Veteran Professional with {years}+ years of industry leadership")
        elif years >= 5:
            strengths.append(f"Seasoned Professional with {years}+ years of proven expertise")
        elif years >= 2:
            strengths.append(f"Growing Professional with {years} years of hands-on experience")
        elif years >= 1:
            strengths.append(f"Emerging Talent with {years} year of practical experience")
        
        # Skill-based strengths
        max_cat = None
        max_count = 0
        for cat, s_list in skills.items():
            if len(s_list) > max_count:
                max_count = len(s_list)
                max_cat = cat
        
        if max_cat and max_count >= 5:
            # Count expert-level skills
            expert_skills = [s for s in skills[max_cat] if s.get('proficiency_level') == 'Expert']
            if len(expert_skills) >= 3:
                strengths.append(f"Expert-level mastery in {max_cat} ({len(expert_skills)} advanced skills)")
            else:
                strengths.append(f"Strong specialization in {max_cat} ({max_count} skills)")
        
        # Achievement-based strengths
        if achievements:
            metric_achievements = [a for a in achievements if 'metric' in a]
            if len(metric_achievements) >= 3:
                strengths.append(f"Results-driven with {len(metric_achievements)} quantifiable achievements")
        
        # Multi-domain strength
        if len(skills) >= 4:
            strengths.append(f"Versatile across {len(skills)} technical domains")
        
        return strengths

    def _generate_profile_summary(self, contact: Dict, exp_data: Dict, skills: Dict, 
                                 achievements: List, diversity: Dict) -> str:
        """
        Enhanced profile summary with comprehensive insights.
        """
        # 1. Opening Statement
        summary_parts = []
        
        career_descriptor = exp_data['career_stage']
        seniority = exp_data['seniority_level']
        years = exp_data['total_years']
        
        if years > 0:
            summary_parts.append(
                f"A {seniority} professional ({career_descriptor}) with {years} year{'s' if years != 1 else ''} of industry experience."
            )
        else:
            summary_parts.append(
                f"An {seniority} professional beginning their career journey with demonstrated technical capabilities."
            )
        
        # 2. Skill Profile Analysis
        profile_type = diversity['profile_type']
        strongest_cat = diversity['strongest_category']
        
        if strongest_cat and strongest_cat != "N/A":
            # Get top skills in strongest category
            top_skills = [s['skill'] for s in skills.get(strongest_cat, [])[:3]]
            if top_skills:
                skills_text = ", ".join(top_skills)
                summary_parts.append(
                    f"Profile demonstrates a {profile_type} orientation with particular strength in "
                    f"{strongest_cat}, showcasing proficiency in {skills_text}."
                )
        
        # 3. Technical Breadth
        total_skills = diversity['total_skills']
        num_categories = diversity['num_categories']
        
        if total_skills >= 20:
            summary_parts.append(
                f"Commands an impressive technical arsenal of {total_skills} validated skills "
                f"spanning {num_categories} categories."
            )
        elif total_skills >= 10:
            summary_parts.append(
                f"Possesses a solid foundation with {total_skills} technical skills "
                f"across {num_categories} domains."
            )
        
        # 4. Achievement Highlights
        if achievements:
            metric_achievements = [a for a in achievements if 'metric' in a]
            if metric_achievements:
                summary_parts.append(
                    f"Track record includes {len(metric_achievements)} quantifiable achievements, "
                    f"demonstrating measurable impact on projects and teams."
                )
        
        # 5. Digital Presence
        if contact['has_digital_presence']:
            link_count = len(contact['links'])
            summary_parts.append(
                f"Maintains professional visibility with {link_count} active "
                f"{'portfolio link' if link_count == 1 else 'portfolio links'}."
            )
        
        # 6. Career Stage Insight
        if years < 2 and total_skills > 10:
            summary_parts.append(
                "Shows exceptional learning velocity and breadth for early career stage—strong potential for rapid growth."
            )
        elif years >= 5 and len([s for cat in skills.values() for s in cat if s.get('proficiency_level') == 'Expert']) >= 5:
            summary_parts.append(
                "Exhibits deep technical expertise typical of senior practitioners, with multiple expert-level competencies."
            )
        
        return " ".join(summary_parts)

    def _generate_recommendations(self, profile_data: Dict) -> List[str]:
        """
        Generate actionable recommendations based on profile analysis.
        """
        recommendations = []
        
        years = profile_data['experience']['total_years']
        skills = profile_data['skills_by_category']
        diversity = profile_data['skill_diversity']
        contact = profile_data['contact_info']
        
        # Career advancement recommendations
        if years >= 5 and diversity['profile_type'] in ['Specialist / Expert']:
            recommendations.append({
                'category': 'Career Growth',
                'priority': 'High',
                'suggestion': 'Consider leadership roles or architect positions that leverage your deep expertise',
                'reasoning': 'Your specialized knowledge and experience level align with senior/lead positions'
            })
        
        # Skill development recommendations
        if diversity['profile_type'] == 'Broad Explorer':
            recommendations.append({
                'category': 'Skill Development',
                'priority': 'Medium',
                'suggestion': f"Focus on deepening expertise in {diversity['strongest_category']}",
                'reasoning': 'Building depth in your strongest area will increase competitiveness for senior roles'
            })
        
        # Digital presence recommendations
        if not contact['has_digital_presence'] or len(contact['links']) < 2:
            recommendations.append({
                'category': 'Professional Branding',
                'priority': 'Medium',
                'suggestion': 'Build stronger digital presence with GitHub, LinkedIn, and portfolio site',
                'reasoning': 'Active online presence significantly increases visibility to recruiters and opportunities'
            })
        
        # Experience-based recommendations
        if years < 2:
            recommendations.append({
                'category': 'Experience Building',
                'priority': 'High',
                'suggestion': 'Focus on building portfolio projects that demonstrate real-world impact',
                'reasoning': 'Concrete projects with metrics help compensate for limited work experience'
            })
        
        return recommendations

    def analyze_resume(self, text: str) -> Dict:
        """
        Main Entry Point - Comprehensive Resume Analysis
        """
        logger.info("🔍 Starting comprehensive resume analysis...")
        
        # 1. Extract Core Data
        contact = self._extract_contact_info(text)
        skills = self.extract_skills_dynamically(text)
        exp_data = self._calculate_experience_robust(text)
        employment_history = self._extract_employment_history(text)
        skills = self._attach_skill_evidence(skills, employment_history, text)
        achievements = self._extract_achievements(text)
        
        # 2. Perform Advanced Analysis
        diversity = self._analyze_skill_diversity(skills)
        strengths = self._derive_strengths(skills, exp_data, achievements)
        
        # 3. Generate Insights
        profile_summary = self._generate_profile_summary(
            contact, exp_data, skills, achievements, diversity
        )
        
        # 4. Compile Complete Profile
        profile = {
            # Basic Info
            'contact_info': contact,
            'skills_by_category': skills,
            'total_skills': diversity['total_skills'],
            
            # Experience Data
            'experience': exp_data,
            'career_level': exp_data['seniority_level'],
            'career_stage': exp_data['career_stage'],
            'career_level_basis': 'working_years',
            'employment_history': employment_history,
            
            # Advanced Analysis
            'skill_diversity': diversity,
            'achievements': achievements,
            'strengths': strengths,
            
            # AI-Generated Insights
            'profile_summary': profile_summary,
            'recommendations': self._generate_recommendations({
                'experience': exp_data,
                'skills_by_category': skills,
                'skill_diversity': diversity,
                'contact_info': contact
            }),
            
            # Metadata
            'analysis_timestamp': datetime.now().isoformat(),
            'analysis_version': '3.0'
        }

        profile['profile_completeness'] = self.calculate_profile_completeness(profile)
        
        logger.info("✅ Resume analysis complete!")
        return profile
