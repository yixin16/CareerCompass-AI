"""
Skill Dependency Graph Resolver
Resolves learning paths using topological sort over a skill ontology.
Produces ordered dependency chains with time estimates and priority scores.
"""

from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict

from utils.logger import logger

try:
    from data.skill_ontology import SKILL_ONTOLOGY
except ImportError:
    SKILL_ONTOLOGY = {}


class SkillDependencyResolver:
    """
    Resolves optimal learning paths by walking the skill ontology graph.

    Given a set of missing skills and known skills, produces:
    - A topologically sorted learning order
    - Per-skill time estimates and prerequisites status
    - Total time and priority ranking
    - A Mermaid.js flowchart for visual rendering
    """

    def __init__(self, ontology: Optional[Dict] = None):
        self.ontology = ontology or SKILL_ONTOLOGY

    def build_dependency_chain(
        self,
        missing_skills: List[str],
        known_skills: List[str],
        gap_severity: Optional[Dict[str, float]] = None,
    ) -> Dict:
        """
        Main entry point — build the full dependency chain.

        Args:
            missing_skills: Skills the candidate needs to learn.
            known_skills: Skills the candidate already has.
            gap_severity: Optional severity scores from gap_analyzer
                          {"Docker": 8.5, "Kubernetes": 12.1}

        Returns:
            {
                "learning_path": [...ordered list of SkillNodes...],
                "total_hours": 155,
                "total_weeks": 10.3,
                "total_months": 2.6,
                "priority_summary": {"Critical": 3, "High": 2, "Medium": 1},
                "mermaid_graph": "graph LR\\n..."
            }
        """
        gap_severity = gap_severity or {}
        known_set = self._normalize_set(known_skills)
        missing_set = self._normalize_set(missing_skills)

        # Step 1: Resolve all required skills (including transitive prerequisites)
        all_required = set()
        for skill in missing_set:
            self._collect_prerequisites(skill, known_set, all_required)

        # Step 2: Topological sort
        sorted_skills = self._topological_sort(all_required, known_set)

        # Step 3: Build enriched path
        learning_path = []
        for depth, skill in enumerate(sorted_skills):
            node = self._build_skill_node(skill, known_set, depth, gap_severity)
            learning_path.append(node)

        # Step 4: Assign priorities
        self._assign_priorities(learning_path, gap_severity)

        # Step 5: Compute totals
        total_hours = sum(n["estimated_hours"] for n in learning_path)
        total_weeks = round(total_hours / 15, 1)  # ~15 hrs/week study pace
        total_months = round(total_weeks / 4.3, 1)

        # Step 6: Priority summary
        priority_summary = defaultdict(int)
        for node in learning_path:
            priority_summary[node["priority"]] += 1

        # Step 7: Mermaid graph
        mermaid = self._generate_mermaid_graph(learning_path, known_set)

        return {
            "learning_path": learning_path,
            "total_hours": total_hours,
            "total_weeks": total_weeks,
            "total_months": total_months,
            "priority_summary": dict(priority_summary),
            "mermaid_graph": mermaid,
        }

    # ─── Graph Traversal ──────────────────────────────────────

    def _collect_prerequisites(
        self,
        skill: str,
        known_set: Set[str],
        required: Set[str],
        visited: Optional[Set[str]] = None,
    ):
        """
        Recursively collect all prerequisites NOT already known.
        Handles cycles by tracking visited nodes.
        """
        if visited is None:
            visited = set()

        skill_lower = skill.lower()
        if skill_lower in visited:
            return  # Prevent cycles
        visited.add(skill_lower)

        # Find in ontology (case-insensitive)
        canonical = self._find_canonical(skill)
        if not canonical:
            # Unknown skill — still add it, but with no prerequisites
            if skill_lower not in known_set:
                required.add(skill)
            return

        if canonical.lower() in known_set:
            return  # Already known — skip

        required.add(canonical)

        # Recurse into prerequisites
        prereqs = self.ontology.get(canonical, {}).get("prerequisites", [])
        for prereq in prereqs:
            self._collect_prerequisites(prereq, known_set, required, visited)

    def _topological_sort(
        self,
        skills: Set[str],
        known_set: Set[str],
    ) -> List[str]:
        """
        Kahn's algorithm: produces a learning order where prerequisites come first.
        """
        # Build adjacency list and in-degree count
        graph = defaultdict(set)  # skill -> set of skills that depend on it
        in_degree = defaultdict(int)

        for skill in skills:
            canonical = self._find_canonical(skill)
            if not canonical:
                canonical = skill
            if canonical not in in_degree:
                in_degree[canonical] = 0

            prereqs = self.ontology.get(canonical, {}).get("prerequisites", [])
            for prereq in prereqs:
                prereq_canonical = self._find_canonical(prereq)
                if not prereq_canonical:
                    prereq_canonical = prereq

                # Only count prerequisites that are in our required set
                if prereq_canonical in skills and prereq_canonical.lower() not in known_set:
                    graph[prereq_canonical].add(canonical)
                    in_degree[canonical] += 1
                    if prereq_canonical not in in_degree:
                        in_degree[prereq_canonical] = 0

        # Kahn's algorithm
        queue = [s for s in in_degree if in_degree[s] == 0]
        queue.sort()  # Deterministic order
        result = []

        while queue:
            node = queue.pop(0)
            result.append(node)

            for neighbor in sorted(graph.get(node, [])):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        # Add any remaining skills (in case of cycles or disconnected nodes)
        remaining = [s for s in skills if s not in result]
        result.extend(sorted(remaining))

        return result

    def _build_skill_node(
        self,
        skill: str,
        known_set: Set[str],
        depth: int,
        gap_severity: Dict,
    ) -> Dict:
        """Build a rich node dict for a single skill in the path."""
        canonical = self._find_canonical(skill) or skill
        ontology_data = self.ontology.get(canonical, {})

        prereqs = ontology_data.get("prerequisites", [])
        prereqs_met = [p for p in prereqs if p.lower() in known_set]
        prereqs_missing = [p for p in prereqs if p.lower() not in known_set]

        return {
            "skill": canonical,
            "estimated_hours": ontology_data.get("estimated_hours", 30),
            "difficulty": ontology_data.get("difficulty", "Intermediate"),
            "category": ontology_data.get("category", "Other"),
            "depth": depth,
            "prerequisites_met": prereqs_met,
            "prerequisites_missing": prereqs_missing,
            "prerequisites_all": prereqs,
            "severity_score": gap_severity.get(canonical, gap_severity.get(skill, 0)),
            "priority": "Medium",  # Will be assigned in _assign_priorities
            "in_ontology": canonical in self.ontology,
        }

    def _assign_priorities(
        self,
        learning_path: List[Dict],
        gap_severity: Dict,
    ):
        """
        Assign priority labels based on gap severity and dependency depth.

        Priority = severity × (1 / (depth + 1))
        - Critical: priority_score > 5.0
        - High:     priority_score > 2.0
        - Medium:   everything else
        """
        for node in learning_path:
            severity = node.get("severity_score", 0)
            depth = node.get("depth", 0)

            # Skills that block many others (low depth) get priority boost
            priority_score = severity * (1.0 / (depth + 1)) if severity > 0 else 0

            # Also boost skills that are direct targets (not just prerequisites)
            if severity > 0:
                priority_score = max(priority_score, severity * 0.5)

            if priority_score > 5.0:
                node["priority"] = "Critical"
            elif priority_score > 2.0 or severity > 3.0:
                node["priority"] = "High"
            else:
                node["priority"] = "Medium"

            node["priority_score"] = round(priority_score, 2)

    # ─── Mermaid Graph Generation ─────────────────────────────

    def _generate_mermaid_graph(
        self,
        learning_path: List[Dict],
        known_set: Set[str],
    ) -> str:
        """
        Generate a Mermaid.js flowchart showing the dependency chain.

        Known skills are green, target skills are blue, prerequisites are orange.
        """
        lines = ["graph LR"]

        # Style definitions
        lines.append('    classDef known fill:#10b981,stroke:#065f46,color:#fff')
        lines.append('    classDef target fill:#6366f1,stroke:#4338ca,color:#fff')
        lines.append('    classDef prereq fill:#f59e0b,stroke:#d97706,color:#000')
        lines.append('    classDef critical fill:#ef4444,stroke:#b91c1c,color:#fff')

        # Build edges
        seen_edges = set()
        all_skills_in_path = {n["skill"] for n in learning_path}

        for node in learning_path:
            skill = node["skill"]
            skill_id = self._sanitize_id(skill)

            hours = node["estimated_hours"]
            label = f"{skill}\\n({hours}h)"
            lines.append(f'    {skill_id}["{label}"]')

            # Add edges from prerequisites
            for prereq in node.get("prerequisites_all", []):
                prereq_id = self._sanitize_id(prereq)
                edge = f"{prereq_id} --> {skill_id}"

                if edge not in seen_edges:
                    seen_edges.add(edge)

                    if prereq.lower() in known_set:
                        # Prereq is known — show it as green
                        lines.append(f'    {prereq_id}["{prereq} ✅"]')
                        lines.append(f'    {edge}')
                        lines.append(f'    class {prereq_id} known')
                    elif prereq in all_skills_in_path:
                        lines.append(f'    {edge}')
                    else:
                        # Prereq not in path and not known
                        lines.append(f'    {prereq_id}["{prereq}"]')
                        lines.append(f'    {edge}')
                        lines.append(f'    class {prereq_id} prereq')

            # Style the target node
            if node["priority"] == "Critical":
                lines.append(f'    class {skill_id} critical')
            else:
                lines.append(f'    class {skill_id} target')

        return "\n".join(lines)

    # ─── Utility Helpers ──────────────────────────────────────

    def _find_canonical(self, skill: str) -> Optional[str]:
        """Case-insensitive lookup in ontology, returns canonical key."""
        for key in self.ontology:
            if key.lower() == skill.lower():
                return key
        return None

    def _normalize_set(self, skills: List[str]) -> Set[str]:
        """Convert skill list to lowercase set for matching."""
        return {s.lower().strip() for s in skills if s}

    @staticmethod
    def _sanitize_id(name: str) -> str:
        """Convert a skill name to a valid Mermaid node ID."""
        return (
            name.replace(" ", "_")
            .replace("/", "_")
            .replace(".", "_")
            .replace("-", "_")
            .replace("+", "plus")
            .replace("#", "sharp")
        )
