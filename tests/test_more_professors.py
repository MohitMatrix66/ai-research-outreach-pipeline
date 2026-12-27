"""Finding more professors, papers as a second source, and spending fewer Gemini tokens (no internet)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.crawler import Crawler, score_link
from src.exporter import write_excel
from src.extractor import (DirectoryEntry, build_professors, dedupe_entries, prepare_profile_pages,
                           strip_menus)
from src.fetcher import Page
from src.html_tools import find_professor_links, make_soup
from src.matcher import rank_professors
from src.publications import OpenAlexLimit, add_publication_info, pick_author, same_name
from src.schemas import JudgeBatch, Judgment, Professor, ResearchProfile
from src.utils import JsonCache

U = "https://x.edu/en"
CARD = ('<div><a href="/en/persons/{slug}"><img><span>{first}</span><span>{last}</span>'
        '<div>{role}</div></a></div>')


def card(slug, first, last, role):
    return CARD.format(slug=slug, first=first, last=last, role=role)


# ------------------------------------------------------------------------------- finding people
def test_cards_with_split_names_are_read():
    html = "".join([card("a", "Timur", "Karimov", "Associate Professor"),
                    card("b", "Reza", "Ahmadi", "Expert</div><div>Associate Professor"),
                    card("c", "Irina", "Belova", "Research Engineer"),
                    card("d", "Boris", "Orlov", "Research Scientist"),
                    card("e", "Miguel", "Torres", "Research Scientist</div><div>Head of Physical AI"),
                    '<a href="/en/persons/f">en</a>'])
    names = {e["name"] for e in find_professor_links(make_soup(html), U + "/center/ai")}
    assert names == {"Timur Karimov", "Reza Ahmadi", "Miguel Torres"}   # no engineers, no plain scientists


def test_link_without_address_does_not_crash():
    assert find_professor_links(make_soup("<div class=card><a>Asha Rao</a><p>Professor</p></div>"), U) == []


def test_event_sub_sites_are_skipped():
    assert score_link("https://events.x.edu/iw", "Workshop", []) < 0 <= score_link("https://me.x.edu/iw", "Mech", [])


class FakeFetcher:
    def __init__(self, pages):
        self.pages, self.asked = pages, []

    def fetch(self, url):
        self.asked.append(url)
        return Page(url, url, self.pages[url]) if url in self.pages else None


def small_site():
    people = [("Asha", "Rao"), ("Rohan", "Mehta"), ("Kavita", "Desai"), ("Arjun", "Nair"), ("Leela", "Menon")]
    cards = [card(f"p{i}", f, s, "Professor") for i, (f, s) in enumerate(people)]
    return {
        U + "/faculty": "<title>Faculty</title>" + "".join(cards[:3]) + '<a href="/en/center/bio">Center for Bio</a>',
        U + "/center/bio": "<title>Bio</title>" + "".join(cards[2:]),
        **{f"{U}/persons/p{i}": f"<h1>{f} {s}</h1>" for i, (f, s) in enumerate(people)},
    }


@pytest.mark.parametrize("target,expected", [(0, 3), (300, 5), (3, 3)])
def test_target_people_controls_how_far_the_search_goes(target, expected):
    fetcher = FakeFetcher(small_site())
    _, report = Crawler(fetcher, {"target_people": target}).discover(U + "/faculty")
    assert len(report.professor_links) == expected
    assert not any("/persons/" in u for u in fetcher.asked)      # single people do not use the page budget


def test_other_language_copy_is_not_read_twice():
    pages = {U: '<a href="/en/center/bio">Bio</a><a href="/center/bio">Bio</a><a href="/center/old">Old</a>',
             U + "/center/bio": "<p>x</p>", "https://x.edu/center/bio": "<p>x</p>", "https://x.edu/center/old": "<p>x</p>"}
    fetcher = FakeFetcher(pages)
    Crawler(fetcher, {"target_people": 300}).discover(U)
    assert "https://x.edu/center/bio" not in fetcher.asked and "https://x.edu/center/old" in fetcher.asked


def test_two_people_with_the_same_name_stay_separate():
    a = DirectoryEntry("Amit Kumar", email="ak@x.edu", department="Physics", profile_url="https://x.edu/p/1")
    b = DirectoryEntry("Amit Kumar", email="amit@x.edu", department="Chemistry", profile_url="https://x.edu/p/2")
    again = DirectoryEntry("Amit Kumar", email="ak@x.edu", department="", profile_url="https://x.edu/p/1")
    entries = dedupe_entries([a, b, again])
    assert len(entries) == 2 and len(build_professors(entries, {})) == 2


def test_one_person_on_two_websites_is_listed_once():
    new = DirectoryEntry("Minh Duc Tran", designation="Full Professor", department="AI Center",
                         profile_url="https://www.x.edu/persons/tran")
    old = DirectoryEntry("Minh-Duc Tran", designation="Professor", department="Data Science", email="tran@x.edu",
                         profile_url="https://msc.x.edu/tran")
    entries = dedupe_entries([new, old])
    assert len(entries) == 1 and entries[0].designation == "Full Professor" and entries[0].email == "tran@x.edu"


def test_wrong_link_does_not_swallow_another_professor():
    cards = [DirectoryEntry("Artem Belov", profile_url="https://x.edu/persons/belov"),
             DirectoryEntry("Dmitry Sokolov", profile_url="https://x.edu/persons/sokolov")]
    wrong = DirectoryEntry("Dmitry Sokolov", email="da@x.edu", profile_url="https://x.edu/persons/belov")
    entries = dedupe_entries([*cards, wrong])
    assert [(e.name, e.profile_url.rsplit("/", 1)[-1]) for e in entries] == [
        ("Artem Belov", "belov"), ("Dmitry Sokolov", "sokolov")]
    assert entries[1].email == "da@x.edu"


# ------------------------------------------------------------------------------- fewer tokens
def test_repeated_menu_is_removed_but_content_stays():
    menu, footer = "Home\nAdmissions\nResearch", "Contacts\nPrivacy"
    texts = [f"{menu}\n{n}\nAssociate Professor\nStudies {t}\n{footer}"
             for n, t in (("Asha Rao", "EMG"), ("Rohan Mehta", "gait"), ("Leela Menon", "optics"))]
    assert strip_menus(texts)[0] == "Asha Rao\nAssociate Professor\nStudies EMG\nContacts\nPrivacy"   # footer too short
    long_footer = [t + "\nCareers\nMap\nTwitter" for t in texts]
    assert strip_menus(long_footer)[0] == "Asha Rao\nAssociate Professor\nStudies EMG"
    assert strip_menus(texts[:2]) == texts[:2]                   # too few pages to be sure
    assert strip_menus([menu] * 3) == [menu] * 3                 # never returns nothing


def test_shared_job_title_and_department_are_not_a_footer():
    end = "Associate Professor\nCenter for Energy\nroom 1\nbuilding 2\nMoscow\nRussia"
    texts = [f"{n}\n{end}" for n in ("Asha Rao", "Rohan Mehta", "Leela Menon")]
    assert all("Associate Professor" in t for t in strip_menus(texts))


def test_profile_pages_lose_the_shared_menu():
    pages = [Page(u, u, f"<body><h3>Research</h3><ul><li>centres of the university</li></ul>"
                        f"<div>Admissions</div><h1>{n}</h1><p>Professor</p><p>{n} works on {t}.</p></body>")
             for u, n, t in (("https://x.edu/1", "Asha Rao", "EMG"), ("https://x.edu/2", "Rohan Mehta", "gait"),
                             ("https://x.edu/3", "Leela Menon", "optics"))]
    first = prepare_profile_pages(pages)[0]
    assert first.text.startswith("Asha Rao") and "works on EMG" in first.text
    assert "centres of the university" not in first.text


class CountingLLM:
    model = "fake"

    def __init__(self, cache):
        self.cache, self.judged = cache, []

    def embed(self, texts):
        return [[1.0, 0.5] for _ in texts]

    def generate_json(self, prompt, schema_model, system=None, cache_key=None):
        assert schema_model is JudgeBatch
        self.judged.append(prompt)
        return JudgeBatch(results=[Judgment(professor_id=1, score=80, match_level="Good", matching_areas=["EMG"],
                                            reason="r", talking_point="t")])


PROFILE = ResearchProfile(summary="s", core_research_areas=["EMG"], methods_and_techniques=[],
                          application_domains=[], related_fields=[], keywords=[], relevant_departments=[])


def test_professor_without_research_text_costs_nothing_and_gets_own_sheet(tmp_path):
    llm = CountingLLM(JsonCache(tmp_path / "c"))
    known, unknown = Professor("Asha Rao", research_interests=["EMG"]), Professor("Leela Menon")
    kept, excluded, info = rank_professors(PROFILE, [unknown, known], llm, {"min_alignment_score": 0})
    assert [p.name for p in kept] == ["Asha Rao"] and [p.name for p in excluded] == ["Leela Menon"]
    assert info["judged"] == 1 and "Leela Menon" not in "".join(llm.judged)
    path = write_excel(tmp_path / "o.xlsx", kept, excluded, {}, PROFILE)
    assert list(pd.read_excel(path, sheet_name="Check By Hand")["Professor"]) == ["Leela Menon"]


def test_nobody_has_research_text(tmp_path):
    kept, excluded, _ = rank_professors(PROFILE, [Professor("Leela Menon")], CountingLLM(JsonCache(tmp_path)), {})
    assert kept == [] and len(excluded) == 1


# ------------------------------------------------------------------------------- published papers
@pytest.mark.parametrize("a,b,same", [
    ("Dmitriy Volkov", "Dmitriy M. Volkov", True), ("Aleksey Morozov", "Alexei N. Morozov", True),
    ("Aleksandr Lebedev", "Alexander Lebedev", True), ("Hassan Karimi", "Hasan Karimi", True),
    ("Olga Petrova", "Olga \u0410. Petrova", True),              # Cyrillic letter A in the database
    ("Dmitry Smirnov", "D A Smirnov", False), ("A. Rao", "Anil Rao", False), ("Maria Rao", "Marina Rao", False),
    ("Amit Kumar", "Amita Kumar", False), ("Alexey Ivanov", "Alexander Ivanov", False),
    ("Anil B Rao", "Anil K Rao", False), ("Asha Rao", "Asha Mehta", False)])
def test_same_name(a, b, same):
    assert same_name(a, b) is same


def author(name, works, field, id_="A1"):
    return {"id": f"https://openalex.org/{id_}", "display_name": name, "works_count": works,
            "topics": [{"display_name": f"{field} topic", "field": {"display_name": field}}]}


def test_two_equally_likely_authors_are_refused():
    assert pick_author("Amit Kumar", [author("Amit Kumar", 100, "Medicine"), author("Amit Kumar", 80, "Physics")]) is None
    assert pick_author("Amit Kumar", [author("Amit Kumar", 100, "Medicine"), author("Amit Kumar", 5, "Physics")])["works_count"] == 100
    assert pick_author("Amit Kumar", [author("Amit Kumar", 100, "Medicine"), author("Amit Kumar", 80, "Medicine")])


class FakeOpenAlex:
    limit = False

    def institution_id(self, site, name):
        return "I1"

    def find_authors(self, inst, names):
        return {n: author(n, 50, "Medicine") for n in names if n == "Asha Rao"}

    def recent_titles(self, author_id):
        if self.limit:
            raise OpenAlexLimit("used up")
        return ["EMG in gait"]


def test_papers_fill_only_missing_information(tmp_path):
    rich = Professor("Rohan Mehta", research_interests=["a1", "b1", "c1"], research_source="University website")
    empty, stranger = Professor("Asha Rao"), Professor("Leela Menon")
    assert add_publication_info([rich, empty, stranger], "x.edu", "X", JsonCache(tmp_path), FakeOpenAlex()) == 1
    assert empty.research_interests == ["Medicine topic"] and "EMG in gait" in empty.research_summary
    assert "openalex.org/A1" in empty.research_source
    assert rich.research_interests == ["a1", "b1", "c1"] and not stranger.has_research_info()


def test_openalex_limit_does_not_stop_the_run(tmp_path):
    client = FakeOpenAlex()
    client.limit = True
    assert add_publication_info([Professor("Asha Rao")], "x.edu", "X", JsonCache(tmp_path), client) == 0
