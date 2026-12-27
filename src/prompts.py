"""Every prompt sent to Gemini, in one place.

Prompt-engineering choices used here:
* A system instruction sets the role; the user prompt gives rules, then the data.
* Output is forced into a JSON schema (structured output), so no fragile text parsing.
* Explicit rubrics and "do not invent" rules make scores consistent and reduce hallucination.
* Links are shown as [L<n>] markers so the model returns a link *number*, never a made-up URL.

Change PROMPT_VERSION whenever you edit a prompt: cached answers from older prompts are ignored.
"""

PROMPT_VERSION = "v1"

# --------------------------------------------------------------------------- 1. research profile
PROFILE_SYSTEM = (
    "You are an experienced academic research advisor. You read a student's resume and interest "
    "list and describe their research profile precisely, so it can be matched with professors."
)

PROFILE_PROMPT = """Build a research profile for the student below.

Rules:
- Use only what the resume and the interest list support. Do not invent experience or skills.
- The interest list is the student's explicit priority: weight it above everything else.
- Be specific. "surface EMG signal processing" is useful; "biomedical" alone is too vague.
- relevant_departments: department names as a university website would write them.

STUDENT INTEREST LIST (highest priority):
{interests}

RESUME TEXT:
{resume}
"""

# --------------------------------------------------------------------------- 2. faculty directory page
LISTING_SYSTEM = (
    "You extract structured data about faculty members from university web pages. You copy facts "
    "exactly as they appear on the page and never invent people, emails or links."
)

LISTING_PROMPT = """Below is the text of a university web page. Links appear inline as [L<number>].

Task: list every faculty member shown on this page: professors of any rank (assistant, associate,
full, emeritus, adjunct, visiting, of practice), lecturers/readers, and research scientists who lead
a group.
Do NOT include administrative or technical staff, students, postdocs, alumni, or people who are only
mentioned in news, events or publications.

For each person:
- name: full name without titles such as Dr. or Prof.
- designation: as written, or "".
- department: the person's department if the page shows one for them (useful on university-wide
  directories), or "".
- email: only if it is on the page. Convert forms like "name [at] uni [dot] edu" into "name@uni.edu".
  Otherwise "".
- research_areas: research areas/interests shown for that person on this page, as short phrases, or [].
- profile_link_id: the number of the [L<number>] link that opens this person's own profile or homepage
  (often the link on their name, or a "View profile"/"More" link next to it). Use 0 if there is none.

Also give page_institution and page_department if the page shows them, and set is_faculty_directory.

PAGE URL: {url}
PAGE TITLE: {title}
PAGE TEXT:
{text}
"""

# --------------------------------------------------------------------------- 3. profile pages (batched)
PROFILE_EXTRACT_SYSTEM = (
    "You extract structured information about university faculty members from their web pages. "
    "You only use information that is present on each page."
)

PROFILE_EXTRACT_PROMPT = """Below are {count} web pages. Each one is probably about one university faculty member.
Return exactly one result per page, with the same page_id.

Rules:
- is_faculty: true only if the page is mainly about ONE faculty member or research-group leader.
  false for staff, students, department pages, news items or lists of many people.
- email: choose from the CANDIDATE EMAILS listed for that page: the person's own address, not a
  department or office address. Use "" if none fits. Never write an email that is not in the list.
- research_interests: 3-12 short phrases describing their research topics, taken from the page.
- research_summary: 1-3 sentences about their research, based only on the page ("" if none).
- Leave a field as "" when the page does not say it. Do not guess.

{pages}
"""

PROFILE_PAGE_BLOCK = """=== PAGE {page_id} ===
URL: {url}
CANDIDATE EMAILS: {emails}
TEXT:
{text}
"""

# --------------------------------------------------------------------------- 4. alignment judging (batched)
JUDGE_SYSTEM = (
    "You are a strict, fair academic research-matching assistant. You judge how well each professor's "
    "research fits a student who wants a research internship in that professor's group."
)

JUDGE_PROMPT = """STUDENT RESEARCH PROFILE
{profile}

Score each professor below from 0 to 100 for research alignment with this student:
- 85-100 Strong:   works directly on one or more of the student's core research areas, and the
                   student's methods would clearly be useful in their group.
- 70-84  Good:     clear overlap in research area or application domain; the student's skills
                   transfer directly.
- 50-69  Moderate: adjacent or related field with meaningful but partial overlap.
- 25-49  Weak:     only generic overlap (for example both use machine learning) with no shared domain.
- 0-24   None:     no meaningful overlap.

Rules:
- Judge only from the information given. Do not reward vague or generic words.
- If a professor's research information is missing or too thin to judge, score at most 30.
- match_level must agree with the score bands above.
- matching_areas: the specific shared topics (1-5), or [] if none.
- reason: one sentence.
- talking_point: one honest, specific sentence the student could put in an email to this professor,
  linking the student's actual experience to the professor's work. "" if the score is below 50.
Return exactly one result per professor, using the same professor_id number.

PROFESSORS
{professors}
"""

JUDGE_PROFESSOR_BLOCK = """[P{pid}] {name} | {designation} | {department}
{research}
"""
