"""Data shapes.

* Pydantic models describe the JSON that Gemini must return (structured output).
  Their Field descriptions are sent to the model as part of the JSON schema.
* The Professor dataclass is the pipeline's own record for one professor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- Gemini outputs
class ResearchProfile(BaseModel):
    """What the student wants to research, built from the resume + interest list."""

    summary: str = Field(description="3-4 sentences describing the student's research identity and strengths.")
    core_research_areas: list[str] = Field(description="4-10 specific research areas the student wants to work in.")
    methods_and_techniques: list[str] = Field(description="Concrete methods, algorithms, tools and experimental techniques the student knows.")
    application_domains: list[str] = Field(description="Domains where the student's work applies.")
    related_fields: list[str] = Field(description="Adjacent fields that would still be a reasonable but weaker fit.")
    keywords: list[str] = Field(description="15-40 short keywords and synonyms a professor might use for this research.")
    relevant_departments: list[str] = Field(description="University departments or schools where matching professors usually work.")

    def as_text(self) -> str:
        """Plain-text version used for embeddings."""
        parts = [
            self.summary,
            "Core research areas: " + "; ".join(self.core_research_areas),
            "Methods and techniques: " + "; ".join(self.methods_and_techniques),
            "Application domains: " + "; ".join(self.application_domains),
            "Keywords: " + ", ".join(self.keywords),
        ]
        return "\n".join(p for p in parts if p.split(":")[-1].strip())

    def for_prompt(self) -> str:
        """Readable block used inside the judging prompt."""
        def line(label: str, items: list[str]) -> str:
            return f"{label}: {'; '.join(items) if items else '(none given)'}"

        return "\n".join([
            f"Summary: {self.summary}",
            line("Core research areas", self.core_research_areas),
            line("Methods and techniques", self.methods_and_techniques),
            line("Application domains", self.application_domains),
            line("Related fields (acceptable but weaker fit)", self.related_fields),
        ])


class ListingEntry(BaseModel):
    name: str = Field(description="Full name without titles such as Dr. or Prof.")
    designation: str = Field(description='Job title as written, e.g. "Associate Professor". Empty string if not shown.')
    department: str = Field(description="Department shown for this person on the page. Empty string if not shown.")
    email: str = Field(description="The person's email if it appears on the page (convert 'name [at] uni [dot] edu' to a normal address). Empty string if not shown.")
    research_areas: list[str] = Field(description="Research areas shown for this person on this page, as short phrases. Empty list if none.")
    profile_link_id: int = Field(description="Number of the [L<number>] link that opens this person's own profile or homepage. 0 if there is none.")


class ListingExtraction(BaseModel):
    is_faculty_directory: bool = Field(description="True if this page lists several faculty members.")
    page_institution: str = Field(description="University or institute name, if identifiable. Empty string otherwise.")
    page_department: str = Field(description="Department or school name, if identifiable. Empty string otherwise.")
    faculty: list[ListingEntry] = Field(description="Every faculty member listed on the page.")


class ProfileExtraction(BaseModel):
    page_id: int = Field(description="The page number given in the prompt.")
    is_faculty: bool = Field(description="True only if the page is mainly about ONE faculty member or research group leader.")
    name: str = Field(description="Full name without titles.")
    designation: str = Field(description='e.g. "Assistant Professor". Empty string if not stated.')
    department: str = Field(description="Department or school. Empty string if not stated.")
    institution: str = Field(description="University or institute. Empty string if not stated.")
    email: str = Field(description="The person's own email, chosen from the candidate emails given for this page. Empty string if none fits.")
    research_interests: list[str] = Field(description="3-12 short phrases describing the person's research topics, based only on the page.")
    research_summary: str = Field(description="1-3 sentences describing their research, based only on the page. Empty string if the page has no research information.")


class ProfileBatch(BaseModel):
    results: list[ProfileExtraction]


MatchLevel = Literal["Strong", "Good", "Moderate", "Weak", "None"]


class Judgment(BaseModel):
    professor_id: int = Field(description="The professor number given in the prompt, e.g. 3 for [P3].")
    score: int = Field(description="Research alignment score, an integer from 0 to 100, following the rubric.")
    match_level: MatchLevel = Field(description="Strong, Good, Moderate, Weak or None, consistent with the score.")
    matching_areas: list[str] = Field(description="1-5 specific research topics shared by the student and the professor. Empty if none.")
    reason: str = Field(description="One sentence explaining the score.")
    talking_point: str = Field(description="One specific, honest sentence the student could use in an email to this professor, linking the student's experience to the professor's work. Empty string if score is below 50.")


class JudgeBatch(BaseModel):
    results: list[Judgment]


def level_for_score(score: float) -> str:
    """Same bands as the rubric in the judging prompt."""
    if score >= 85:
        return "Strong"
    if score >= 70:
        return "Good"
    if score >= 50:
        return "Moderate"
    if score >= 25:
        return "Weak"
    return "None"


# --------------------------------------------------------------------------- pipeline record
@dataclass
class Professor:
    name: str
    designation: str = ""
    department: str = ""
    institution: str = ""
    email: str = ""
    research_interests: list[str] = field(default_factory=list)
    research_summary: str = ""
    profile_url: str = ""
    source_url: str = ""          # the faculty listing page where we found this person
    research_source: str = ""     # where the research information came from ("" = none found)

    # filled in by the matcher
    semantic_similarity: float | None = None   # cosine similarity of embeddings, -1..1
    semantic_score: float = 0.0                # similarity rescaled to 0..100 within this run
    llm_score: int | None = None               # Gemini (or keyword) alignment score, 0..100
    match_level: str = ""
    matching_areas: list[str] = field(default_factory=list)
    reason: str = ""
    talking_point: str = ""
    final_score: float = 0.0
    scored_by: str = ""

    def research_text(self) -> str:
        parts = []
        if self.research_interests:
            parts.append("Research interests: " + "; ".join(self.research_interests))
        if self.research_summary:
            parts.append("Research summary: " + self.research_summary)
        return "\n".join(parts)

    def has_research_info(self) -> bool:
        return bool(self.research_interests or self.research_summary)

    def key(self) -> str:
        """Identity used to merge duplicates: email if known, otherwise the name."""
        if self.email:
            return "email:" + self.email.lower()
        return "name:" + " ".join(self.name.lower().split())
