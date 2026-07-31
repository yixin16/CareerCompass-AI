"""
Ultra-Intelligent Resume Analyzer (Enhanced v2.0)
Extracts structured data, calculates true experience timeline, utilizes vectorized NLP,
generates candidate profile summary, and provides actionable insights.
"""

import re
from typing import Dict, List, Optional, Set, Tuple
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
            'timeline_seniority_level': seniority,
            'career_stage': self._determine_career_stage(total_years),
            'calculation_source': calculation_source,
            'career_level_basis': 'working_years',
        }

    @classmethod
    def _extract_work_experience_section(cls, text: str) -> str:
        """Return a dedicated employment section without education/project dates."""
        if not text:
            return ""

        start_pattern = re.compile(
            r'^(?:professional\s+experience|work\s+experience|employment\s+history|'
            r'work\s+history|career\s+history|experience)\s*:?[\s-]*$',
            re.IGNORECASE,
        )
        end_pattern = re.compile(
            r'^(?:education|academic\s+background|skills|technical\s+skills|projects?|'
            r'project\s+experience|'
            r'certifications?|awards?|publications?|volunteer(?:ing)?|languages?|'
            r'professional\s+summary|summary|references?)\s*:?[\s-]*$',
            re.IGNORECASE,
        )
        lines = text.splitlines()
        start_index = None
        for index, line in enumerate(lines):
            if start_pattern.fullmatch(line.strip()):
                start_index = index + 1
                # Multi-column PDFs sometimes emit the first role/date immediately
                # before the section heading. Preserve that adjacent header block.
                previous_non_empty = [
                    position for position in range(max(0, index - 8), index)
                    if lines[position].strip()
                ]
                if previous_non_empty:
                    date_position = previous_non_empty[-1]
                    if re.search(cls._date_range_pattern(), lines[date_position], re.IGNORECASE):
                        role_position = previous_non_empty[-2] if len(previous_non_empty) >= 2 else date_position
                        prefix = lines[role_position:index]
                    else:
                        prefix = []
                else:
                    prefix = []
                break
        if start_index is None:
            return ""

        section_lines = list(prefix)
        for line in lines[start_index:]:
            if end_pattern.fullmatch(line.strip()):
                break
            section_lines.append(line)
        return "\n".join(section_lines).strip()

    @staticmethod
    def _date_token_pattern() -> str:
        """Match year-only, month-first, year-first, and current-date tokens."""
        month = r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*'
        year = r'(?:19|20)\d{2}'
        present = r'(?:Present|Current|Now)'
        return rf'(?:{month}\s+{year}|{year}\s+{month}|{year}|{present})'

    @classmethod
    def _date_range_pattern(cls) -> str:
        token = cls._date_token_pattern()
        return rf'(?P<start>{token})\s*(?:-|–|—|to)\s*(?P<end>{token})'

    @staticmethod
    def _date_value(token: str, current_year: int, current_month: int, *, end: bool) -> float:
        """Convert a resume date token to a decimal-year boundary."""
        if re.search(r'\b(?:Present|Current|Now)\b', token, re.IGNORECASE):
            year_value = current_year
            month_value = current_month
            return year_value + month_value / 12 if end else year_value + (month_value - 1) / 12

        year_match = re.search(r'\b(?:19|20)\d{2}\b', token)
        if not year_match:
            return 0.0
        year_value = int(year_match.group(0))
        month_match = re.search(
            r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\b',
            token,
            re.IGNORECASE,
        )
        if not month_match:
            return float(year_value)
        month_lookup = {
            'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
            'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12,
        }
        month_value = month_lookup[month_match.group(0)[:3].lower()]
        return year_value + month_value / 12 if end else year_value + (month_value - 1) / 12

    def _extract_experience_intervals(self, text: str, current_year: int) -> List[Tuple[float, float]]:
        """Extract employment date ranges in month-aware decimal-year form."""
        pattern = self._date_range_pattern()
        current_month = datetime.now().month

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
            start_value = self._date_value(
                match.group('start'), current_year, current_month, end=False
            )
            end_value = self._date_value(
                match.group('end'), current_year, current_month, end=True
            )
            if start_value and end_value and start_value <= end_value and (end_value - start_value) < 40:
                intervals.append((start_value, end_value))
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
        current_month = datetime.now().month
        source = self._extract_work_experience_section(text) or text
        lines = [line.strip() for line in source.splitlines() if line.strip()]
        date_pattern = re.compile(self._date_range_pattern(), re.IGNORECASE)
        dated_lines = []
        for index, line in enumerate(lines):
            match = date_pattern.search(line)
            date_context = " ".join(lines[max(0, index - 2):index + 1])
            if match and not self._is_non_work_date_context(date_context):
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
                if line
                and not date_pattern.search(line)
                and not re.fullmatch(r'(?:work|professional|employment)\s+(?:experience|history)', line, re.IGNORECASE)
            ][:10]

            start_year = self._year_from_token(match.group("start"), current_year)
            end_year = self._year_from_token(match.group("end"), current_year)
            start_value = self._date_value(
                match.group("start"), current_year, current_month, end=False
            )
            end_value = self._date_value(
                match.group("end"), current_year, current_month, end=True
            )
            duration_years = round(max(0, end_value - start_value), 1)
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

            employment_type = self._infer_employment_type(role)
            evidence_record = {
                "role": role,
                "responsibilities": responsibilities,
                "achievements": achievements,
                "employment_type": employment_type,
            }
            role_scope_score, scope_signals = self._score_role_scope(evidence_record)
            impact_score, impact_signals = self._score_employment_impact(evidence_record)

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
                "employment_type": employment_type,
                "role_scope_score": role_scope_score,
                "impact_score": impact_score,
                "scope_signals": scope_signals,
                "impact_signals": impact_signals,
                "technology_evidence_score": 0.0,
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

    @staticmethod
    def professional_level_from_score(score: float) -> str:
        """Map explainable professional-maturity points to a conservative level."""
        if score >= 90:
            return "Staff/Principal"
        if score >= 80:
            return "Senior"
        if score >= 70:
            return "Mid-Senior"
        if score >= 55:
            return "Mid-Level"
        if score >= 30:
            return "Junior"
        return "Entry-Level"

    @staticmethod
    def _timeline_maturity_score(years: float) -> float:
        """Convert factual calendar years into a gradual 0-100 maturity component."""
        years = max(float(years or 0), 0.0)
        anchors = (
            (0.0, 0.0),
            (1.0, 35.0),
            (2.0, 55.0),
            (5.0, 70.0),
            (7.0, 80.0),
            (10.0, 90.0),
            (15.0, 100.0),
        )
        for (left_years, left_score), (right_years, right_score) in zip(anchors, anchors[1:]):
            if years <= right_years:
                span = right_years - left_years
                position = (years - left_years) / span if span else 0
                return round(left_score + position * (right_score - left_score), 1)
        return 100.0

    @staticmethod
    def _infer_employment_type(role: str) -> str:
        role_lower = str(role or "").lower()
        if re.search(r'\b(?:intern|internship|trainee|apprentice)\b', role_lower):
            return "internship"
        if re.search(r'\b(?:contract|contractor|freelance|consultant)\b', role_lower):
            return "contract"
        if re.search(r'\bpart[ -]?time\b', role_lower):
            return "part_time"
        return "full_time"

    @classmethod
    def _score_role_scope(cls, job: Dict) -> Tuple[float, List[str]]:
        """Score role responsibility using deterministic title and evidence signals."""
        role = str(job.get("role", ""))
        evidence_text = " ".join(
            [role]
            + [str(item) for item in job.get("responsibilities", [])]
            + [str(item) for item in job.get("achievements", [])]
        ).lower()
        employment_type = job.get("employment_type") or cls._infer_employment_type(role)
        signals = []

        if employment_type == "internship":
            score = 30.0
            signals.append("internship_or_trainee_scope")
        elif re.search(r'\b(?:principal|staff|architect|head|director)\b', role, re.IGNORECASE):
            score = 78.0
            signals.append("advanced_role_title")
        elif re.search(r'\b(?:lead|manager)\b', role, re.IGNORECASE):
            score = 70.0
            signals.append("leadership_role_title")
        elif re.search(r'\bsenior\b', role, re.IGNORECASE):
            score = 64.0
            signals.append("senior_role_title")
        elif re.search(
            r'\b(?:engineer|developer|scientist|analyst|researcher|specialist|consultant)\b',
            role,
            re.IGNORECASE,
        ):
            score = 48.0
            signals.append("professional_individual_contributor_role")
        elif role and role != "Unknown Role":
            score = 35.0
            signals.append("dated_employment_role")
        else:
            score = 10.0
            signals.append("unverified_role_scope")

        signal_rules = (
            (r'\b(?:own(?:ed|ership)?|led|managed|architected|end[- ]to[- ]end|responsible for)\b', 12, "ownership"),
            (r'\b(?:production|deployed|release|operationalized|monitoring|sla|uptime)\b', 8, "production_delivery"),
            (r'\b(?:mentor(?:ed|ing)?|coach(?:ed|ing)?|supervis(?:ed|ing))\b', 8, "mentoring"),
            (r'\b(?:cross[- ]functional|cross[- ]team|stakeholders?|clients?)\b', 6, "cross_team_collaboration"),
            (r'\b(?:designed|developed|implemented|built|trained|created|integrated)\b', 4, "hands_on_delivery"),
        )
        for pattern, points, label in signal_rules:
            if re.search(pattern, evidence_text, re.IGNORECASE):
                score += points
                signals.append(label)

        score = min(score, 100.0)
        if employment_type == "internship":
            score *= 0.60
            signals.append("internship_scope_weight_0.60")
        return round(score, 1), signals

    @classmethod
    def _score_employment_impact(cls, job: Dict) -> Tuple[float, List[str]]:
        """Score demonstrated results; internships retain evidence at reduced weight."""
        evidence_items = [str(item) for item in job.get("responsibilities", [])]
        evidence_items += [str(item) for item in job.get("achievements", [])]
        evidence_text = " ".join(evidence_items)
        employment_type = job.get("employment_type") or cls._infer_employment_type(
            job.get("role", "")
        )
        signals = []
        score = 0.0

        quantified = re.findall(
            r'\d+(?:\.\d+)?%|\b\d+(?:\.\d+)?[KMB]\+?\b|[$€£]\s?\d+|\b\d+\+?\s+(?:users|clients|models|services|projects|teams)\b',
            evidence_text,
            re.IGNORECASE,
        )
        if quantified:
            score += min(60.0, 25.0 * len(quantified))
            signals.append(f"quantified_results:{len(quantified)}")

        result_terms = set(re.findall(
            r'\b(?:improved|increased|reduced|decreased|optimized|accelerated|saved|grew|achieved|delivered|launched)\b',
            evidence_text,
            re.IGNORECASE,
        ))
        if result_terms:
            score += min(30.0, 10.0 * len(result_terms))
            signals.append("result_oriented_outcomes")

        if re.search(r'\b(?:production|deployed|adoption|revenue|cost|latency|accuracy|uptime|customers?|users?)\b', evidence_text, re.IGNORECASE):
            score += 10.0
            signals.append("operational_or_business_impact")
        elif re.search(r'\b(?:built|developed|implemented|created|trained|integrated)\b', evidence_text, re.IGNORECASE):
            score += 6.0
            signals.append("delivered_work_output")

        score = min(score, 100.0)
        if employment_type == "internship":
            score *= 0.60
            signals.append("internship_impact_weight_0.60")
        return round(score, 1), signals

    @staticmethod
    def _duration_weighted_component(jobs: List[Dict], score_key: str) -> float:
        if not jobs:
            return 0.0
        weights = [max(float(job.get("duration_years", 0) or 0), 0.1) for job in jobs]
        weighted = sum(
            float(job.get(score_key, 0) or 0) * weight
            for job, weight in zip(jobs, weights)
        )
        return round(weighted / sum(weights), 1)

    @staticmethod
    def _skill_recency_score(last_used_year: Optional[int]) -> float:
        if not last_used_year:
            return 40.0
        age = max(datetime.now().year - int(last_used_year), 0)
        if age == 0:
            return 100.0
        if age == 1:
            return 85.0
        if age == 2:
            return 70.0
        if age == 3:
            return 50.0
        if age <= 5:
            return 30.0
        return 10.0

    @staticmethod
    def _job_identity(job: Dict) -> Tuple[str, str]:
        return (
            str(job.get("role", "")).strip().lower(),
            str(job.get("company", "")).strip().lower(),
        )

    def calculate_technology_depth(
        self,
        skills: Dict[str, List[Dict]],
        relevant_jobs: Optional[List[Dict]] = None,
        allowed_skills: Optional[Set[str]] = None,
        include_supporting_evidence: bool = True,
    ) -> Dict:
        """Score the strongest eight employment-evidenced technologies."""
        allowed = {item.lower() for item in allowed_skills} if allowed_skills else None
        relevant_identities = (
            {self._job_identity(job) for job in relevant_jobs}
            if relevant_jobs is not None else None
        )
        scored_skills = []
        supporting_skills = set()
        domains = set()

        for category, category_skills in skills.items():
            for skill_item in category_skills:
                if not isinstance(skill_item, dict):
                    continue
                skill_name = str(skill_item.get("skill", ""))
                if not skill_name or (allowed is not None and skill_name.lower() not in allowed):
                    continue
                evidence = skill_item.get("evidence", [])
                employment_evidence = []
                for item in evidence:
                    if item.get("type") != "employment":
                        continue
                    identity = (
                        str(item.get("role", "")).strip().lower(),
                        str(item.get("company", "")).strip().lower(),
                    )
                    if relevant_identities is None or identity in relevant_identities:
                        employment_evidence.append(item)

                if employment_evidence:
                    professional_years = sum(
                        float(item.get("duration_years", 0) or 0)
                        for item in employment_evidence
                    )
                    if professional_years <= 0 and relevant_jobs is None:
                        professional_years = float(skill_item.get("professional_years", 0) or 0)
                    confidence = max(
                        [float(item.get("confidence", 0) or 0) for item in employment_evidence]
                        or [float(skill_item.get("evidence_confidence", 0) or 0)]
                    )
                    last_used_year = max(
                        [int(item.get("end_year", 0) or 0) for item in employment_evidence]
                        or [int(skill_item.get("last_used_year", 0) or 0)]
                    )
                    duration_score = min(professional_years / 2.0, 1.0) * 100
                    confidence_score = min(max(confidence, 0.0), 1.0) * 100
                    recency_score = self._skill_recency_score(last_used_year)
                    score = (
                        duration_score * 0.55
                        + confidence_score * 0.25
                        + recency_score * 0.20
                    )
                    scored_skills.append({
                        "skill": skill_name,
                        "score": round(score, 1),
                        "professional_years": round(professional_years, 1),
                        "confidence": round(confidence, 2),
                        "recency_score": recency_score,
                        "category": category,
                    })
                    domains.add(category)
                elif include_supporting_evidence and any(
                    item.get("type") in {"project", "certification"} for item in evidence
                ):
                    supporting_skills.add(skill_name.lower())

        strongest = sorted(scored_skills, key=lambda item: item["score"], reverse=True)[:8]
        if strongest:
            strongest_average = sum(item["score"] for item in strongest) / len(strongest)
            breadth_bonus = min(10.0, len(strongest) * 1.25)
            domain_bonus = min(5.0, len(domains) * 1.25)
            base_score = strongest_average * 0.85 + breadth_bonus + domain_bonus
        else:
            strongest_average = 0.0
            breadth_bonus = 0.0
            domain_bonus = 0.0
            base_score = 0.0
        supporting_bonus = min(5.0, len(supporting_skills) * 1.25) if include_supporting_evidence else 0.0
        overall = round(min(base_score + supporting_bonus, 100.0), 1)
        if overall >= 65:
            label = "Strong professional depth"
        elif overall >= 55:
            label = "Developing professional depth"
        elif overall > 0:
            label = "Limited professional evidence"
        else:
            label = "No dated professional evidence"
        return {
            "score": overall,
            "label": label,
            "strongest_skills": strongest,
            "professionally_evidenced_skill_count": len(scored_skills),
            "breadth_bonus": round(breadth_bonus, 1),
            "domain_bonus": round(domain_bonus, 1),
            "supporting_evidence_bonus": round(supporting_bonus, 1),
            "supporting_evidence_cap": 5.0,
        }

    def calculate_professional_maturity(
        self,
        total_years: float,
        employment_history: List[Dict],
        skills: Dict[str, List[Dict]],
        *,
        include_supporting_evidence: bool = True,
    ) -> Dict:
        """Combine timeline, responsibility, work technology, and impact evidence."""
        history = employment_history or []
        for job in history:
            job["employment_type"] = job.get("employment_type") or self._infer_employment_type(
                job.get("role", "")
            )
            job["role_scope_score"], job["scope_signals"] = self._score_role_scope(job)
            job["impact_score"], job["impact_signals"] = self._score_employment_impact(job)

        timeline_score = self._timeline_maturity_score(total_years)
        role_scope_score = self._duration_weighted_component(history, "role_scope_score")
        impact_score = self._duration_weighted_component(history, "impact_score")
        technology = self.calculate_technology_depth(
            skills,
            relevant_jobs=history,
            include_supporting_evidence=include_supporting_evidence,
        )
        components = {
            "timeline": timeline_score,
            "role_scope": role_scope_score,
            "technical_depth": technology["score"],
            "impact": impact_score,
        }
        raw_score = (
            timeline_score * 0.45
            + role_scope_score * 0.25
            + technology["score"] * 0.20
            + impact_score * 0.10
        )

        years = max(float(total_years or 0), 0.0)
        if years < 1:
            duration_cap = 29.0
        elif years < 2:
            duration_cap = 54.0
        elif years < 3:
            duration_cap = 69.0
        elif years < 5:
            duration_cap = 79.0
        elif years < 7:
            duration_cap = 89.0
        else:
            duration_cap = 100.0
        overall_score = round(min(raw_score, duration_cap), 1)
        level = self.professional_level_from_score(overall_score)
        duration_guard_applied = raw_score > duration_cap
        explanations = [
            f"Timeline contributes 45% from {years:g} verified working years.",
            f"Role scope contributes 25% from {len(history)} dated employment record(s).",
            f"Technical depth contributes 20% from {technology['professionally_evidenced_skill_count']} work-evidenced skill(s); project and certification support is capped at five points.",
            f"Demonstrated impact contributes 10% from quantified and result-oriented employment evidence.",
        ]
        if duration_guard_applied:
            explanations.append(
                "A duration guard prevented short employment history from producing an aggressive seniority level."
            )
        return {
            "overall_score": overall_score,
            "level": level,
            "components": components,
            "component_weights": {
                "timeline": 0.45,
                "role_scope": 0.25,
                "technical_depth": 0.20,
                "impact": 0.10,
            },
            "calculation_basis": "hybrid_professional_evidence",
            "explanations": explanations,
            "technical_depth": technology,
            "duration_guard_applied": duration_guard_applied,
        }

    def recompute_professional_experience(self, profile: Dict, resume_text: str = "") -> Dict:
        """Upgrade old profiles and refresh all hybrid evidence fields in place."""
        experience = profile.setdefault("experience", {})
        total_years = float(experience.get("total_years", 0) or 0)
        timeline_level = self.seniority_from_years(total_years)
        experience["seniority_level"] = timeline_level
        experience["timeline_seniority_level"] = timeline_level
        experience["career_stage"] = self._determine_career_stage(total_years)

        history = profile.setdefault("employment_history", [])
        skills = profile.setdefault("skills_by_category", {})
        if resume_text or history:
            skills = self._attach_skill_evidence(skills, history, resume_text)
            profile["skills_by_category"] = skills

        maturity = self.calculate_professional_maturity(total_years, history, skills)
        for job in history:
            job_skills = {str(item).lower() for item in job.get("skills_used", [])}
            relevant_skill_map = {
                category: [
                    skill for skill in category_skills
                    if isinstance(skill, dict)
                    and str(skill.get("skill", "")).lower() in job_skills
                ]
                for category, category_skills in skills.items()
            }
            job["technology_evidence_score"] = self.calculate_technology_depth(
                relevant_skill_map,
                relevant_jobs=[job],
                include_supporting_evidence=False,
            )["score"]

        experience["professional_maturity"] = maturity
        experience["career_level_basis"] = "hybrid_professional_evidence"
        profile["career_level"] = maturity["level"]
        profile["career_level_basis"] = "hybrid_professional_evidence"
        profile["career_stage"] = experience["career_stage"]
        return profile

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
                evidence = [
                    item for item in skill_item.get("evidence", [])
                    if item.get("type") in {"project", "certification", "user_verified"}
                ]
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
                            "duration_years": job.get("duration_years", 0),
                            "end_year": job.get("end_year", 0),
                            "employment_type": job.get("employment_type", "full_time"),
                        })
                        professional_years += job.get("duration_years", 0)
                        last_used_year = max(last_used_year, job.get("end_year", 0))

                if not any(item.get("type") == "employment" for item in evidence):
                    match = re.search(re.escape(skill_name), text, re.IGNORECASE)
                    if match:
                        context = text[max(0, match.start() - 80): min(len(text), match.end() + 120)]
                        if re.search(r'\b(?:certification|certificate|certified)\b', context, re.IGNORECASE):
                            evidence_type = "certification"
                        elif re.search(r'\bproject\b', context, re.IGNORECASE):
                            evidence_type = "project"
                        else:
                            evidence_type = "resume_mention"
                        if not any(item.get("type") == evidence_type for item in evidence):
                            evidence.append({
                                "type": evidence_type,
                                "context": re.sub(r'\s+', ' ', context).strip()[:200],
                                "confidence": 0.70 if evidence_type in {"project", "certification"} else 0.55,
                            })

                evidence.sort(key=lambda item: {
                    "employment": 0,
                    "project": 1,
                    "certification": 1,
                    "user_verified": 2,
                    "resume_mention": 3,
                }.get(item.get("type"), 4))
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

    @staticmethod
    def _expected_skills_for_role(target_role: str) -> Set[str]:
        role_lower = str(target_role or "").lower()
        role_skill_map = {
            "data scientist": {"Python", "SQL", "Pandas", "NumPy", "Machine Learning", "Statistics", "Tableau"},
            "data analyst": {"SQL", "Python", "Pandas", "Excel", "Tableau", "Power BI", "Statistics"},
            "machine learning": {"Python", "PyTorch", "TensorFlow", "Machine Learning", "Deep Learning", "Docker", "AWS"},
            "vision": {"Python", "OpenCV", "PyTorch", "TensorFlow", "Computer Vision", "Deep Learning", "Docker"},
            "ai": {"Python", "PyTorch", "TensorFlow", "LLM", "NLP", "Machine Learning", "Docker"},
            "software": {"Python", "Java", "JavaScript", "TypeScript", "SQL", "Docker", "Git"},
            "developer": {"Python", "Java", "JavaScript", "TypeScript", "SQL", "Docker", "Git"},
            "cloud": {"AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform", "Linux"},
        }
        expected = set()
        for key, mapped_skills in role_skill_map.items():
            if key in role_lower:
                expected.update(mapped_skills)
        return expected

    @staticmethod
    def _role_tokens(value: str) -> Set[str]:
        return set(re.findall(r'[a-z]+', str(value or "").lower())) - {
            "senior", "junior", "lead", "staff", "principal", "engineer",
            "developer", "specialist", "associate", "the", "and",
        }

    def _job_relevant_to_target(
        self,
        job: Dict,
        target_role: str,
        expected_skills: Set[str],
    ) -> bool:
        role_overlap = self._role_tokens(target_role) & self._role_tokens(job.get("role", ""))
        job_skills = {str(skill).lower() for skill in job.get("skills_used", [])}
        expected_lower = {skill.lower() for skill in expected_skills}
        responsibility_text = " ".join(job.get("responsibilities", [])).lower()
        responsibility_overlap = self._role_tokens(target_role) & set(
            re.findall(r'[a-z]+', responsibility_text)
        )
        return bool(role_overlap or job_skills & expected_lower or responsibility_overlap)

    def build_target_role_profiles(self, profile: Dict, target_roles: List[str]) -> List[Dict]:
        """Build role-specific maturity and readiness from relevant professional evidence."""
        history = profile.get("employment_history", [])
        skills_by_category = profile.get("skills_by_category", {})
        all_skills = {
            str(skill.get("skill", ""))
            for category in skills_by_category.values()
            for skill in category if isinstance(skill, dict) and skill.get("skill")
        }
        total_years = float(profile.get("experience", {}).get("total_years", 0) or 0)
        results = []

        for target_role in target_roles:
            expected_skills = self._expected_skills_for_role(target_role)
            relevant_jobs = [
                job for job in history
                if self._job_relevant_to_target(job, target_role, expected_skills)
            ]
            relevant_years = round(min(
                sum(float(job.get("duration_years", 0) or 0) for job in relevant_jobs),
                total_years,
            ), 1)
            relevant_roles = list(dict.fromkeys(
                job.get("role", "Unknown Role") for job in relevant_jobs
            ))

            expected_lower = {skill.lower() for skill in expected_skills}
            matched_skills = sorted(
                skill for skill in all_skills if skill.lower() in expected_lower
            )
            matched_lower = {skill.lower() for skill in matched_skills}
            missing_skills = sorted(
                skill for skill in expected_skills if skill.lower() not in matched_lower
            )
            skill_coverage_score = (
                len(matched_skills) / len(expected_skills) * 100
                if expected_skills else 0.0
            )

            role_skill_filter = expected_skills or {
                str(skill) for job in relevant_jobs for skill in job.get("skills_used", [])
            }
            technical_depth = self.calculate_technology_depth(
                skills_by_category,
                relevant_jobs=relevant_jobs,
                allowed_skills=role_skill_filter or None,
                include_supporting_evidence=False,
            )
            experience_score = min(relevant_years / 3.0, 1.0) * 100
            role_scope_score = self._duration_weighted_component(relevant_jobs, "role_scope_score")
            impact_score = self._duration_weighted_component(relevant_jobs, "impact_score")

            target_tokens = self._role_tokens(target_role)
            aligned_responsibilities = sum(
                bool(target_tokens & set(re.findall(
                    r'[a-z]+',
                    " ".join(job.get("responsibilities", [])).lower(),
                )))
                for job in relevant_jobs
            )
            alignment_bonus = min(10.0, aligned_responsibilities * 5.0)
            responsibility_impact_score = min(
                role_scope_score * 0.65 + impact_score * 0.35 + alignment_bonus,
                100.0,
            )

            readiness_breakdown = {
                "relevant_employment_duration": round(experience_score, 1),
                "expected_skill_coverage": round(skill_coverage_score, 1),
                "professional_target_stack_depth": technical_depth["score"],
                "responsibility_and_impact_alignment": round(responsibility_impact_score, 1),
            }
            readiness_score = round(
                experience_score * 0.30
                + skill_coverage_score * 0.30
                + technical_depth["score"] * 0.25
                + responsibility_impact_score * 0.15
            )

            role_maturity = self.calculate_professional_maturity(
                relevant_years,
                relevant_jobs,
                {
                    category: [
                        item for item in category_skills
                        if isinstance(item, dict)
                        and (not role_skill_filter or str(item.get("skill", "")).lower() in {
                            skill.lower() for skill in role_skill_filter
                        })
                    ]
                    for category, category_skills in skills_by_category.items()
                },
                include_supporting_evidence=False,
            )
            results.append({
                "target_role": target_role,
                "relevant_years": relevant_years,
                "total_working_years": total_years,
                "relevant_roles": relevant_roles,
                "matched_skills": matched_skills,
                "missing_foundational_skills": missing_skills[:8],
                "readiness_score": readiness_score,
                "experience_score": round(experience_score, 1),
                "role_scope_score": role_scope_score,
                "technical_depth_score": technical_depth["score"],
                "impact_score": impact_score,
                "readiness_breakdown": readiness_breakdown,
                "role_level": role_maturity["level"],
                "role_level_basis": "hybrid_professional_evidence_restricted_to_target",
                "professional_maturity_score": role_maturity["overall_score"],
                "calculation_basis": "relevant_duration_skill_coverage_professional_depth_and_impact",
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
        seniority = exp_data.get('professional_maturity', {}).get(
            'level', exp_data.get('timeline_seniority_level', exp_data['seniority_level'])
        )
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

        evidence_profile = {
            'experience': exp_data,
            'employment_history': employment_history,
            'skills_by_category': skills,
        }
        self.recompute_professional_experience(evidence_profile, text)
        exp_data = evidence_profile['experience']
        employment_history = evidence_profile['employment_history']
        skills = evidence_profile['skills_by_category']
        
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
            'career_level': exp_data['professional_maturity']['level'],
            'career_stage': exp_data['career_stage'],
            'career_level_basis': 'hybrid_professional_evidence',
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
