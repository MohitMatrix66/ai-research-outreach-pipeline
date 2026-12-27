from src.crawler import normalize_url, registered_domain, score_link
from src.html_tools import (LinkMap, clean_soup, element_text, find_person_entries, find_research_text,
                            guess_department, guess_institution, make_soup)
from src.resume_parser import redact_contact_info
from src.utils import clean_person_name, looks_like_person_name

from .conftest import SITE


def test_person_name_rules():
    for good in ["Dr. Ananya Rao", "R. K. Gupta", "PROF. VIKRAM IYER", "Rao, Ananya", "Arun K. Tangirala"]:
        assert looks_like_person_name(good), good
    for bad in ["View Profile", "Medical Imaging", "Associate Professor", "Contact Us",
                "Head of Department", "Research Areas", "Mechanical Engineering", "Read More"]:
        assert not looks_like_person_name(bad), bad
    assert clean_person_name("Ananya Rao, Ph.D. (HOD)") == "Ananya Rao"
    assert clean_person_name("Rao, Ananya") == "Ananya Rao"


def _entries(rel_path, base="http://localhost/"):
    html = (SITE / rel_path).read_text(encoding="utf-8")
    return {e["name"]: e for e in find_person_entries(make_soup(html), base + rel_path)}


def test_table_layout():
    entries = _entries("bme/faculty.html")
    assert set(entries) == {"Ananya Rao", "Vikram Iyer", "Meera Krishnan", "Suresh Pillai"}
    assert entries["Ananya Rao"]["email"] == "arao@northfield.edu"
    assert entries["Ananya Rao"]["profile_url"].endswith("/bme/faculty/ananya-rao.html")
    assert entries["Meera Krishnan"]["email"] == "meera.k@northfield.edu"
    assert entries["Suresh Pillai"]["is_staff"] and not entries["Ananya Rao"]["is_staff"]


def test_card_layout_with_view_profile_links():
    entries = _entries("me/people.html")
    assert set(entries) == {"Rohan Mehta", "Kavita Desai"}
    assert entries["Rohan Mehta"]["profile_url"].endswith("/me/profiles/rohan-mehta.html")
    assert entries["Rohan Mehta"]["designation"] == "Assistant Professor"
    assert "prosthetics" in entries["Rohan Mehta"]["research_areas"]


def test_list_layout_with_mailto():
    entries = _entries("ee/faculty-list.html")
    assert entries["Neha Gupta"]["email"] == "neha.gupta@northfield.edu"
    assert entries["Neha Gupta"]["profile_url"] == ""
    assert "biomedical signal processing" in entries["Neha Gupta"]["research_areas"]


def test_research_section_detection():
    for rel, expected in [("bme/faculty/ananya-rao.html", "Surface EMG"),
                          ("me/profiles/rohan-mehta.html", "biomechanics of human walking"),
                          ("bme/faculty/meera-krishnan.html", "Medical image reconstruction"),
                          ("history/faculty/leela-menon.html", "Colonial economic history")]:
        soup = clean_soup(make_soup((SITE / rel).read_text(encoding="utf-8")))
        assert expected in find_research_text(soup), rel


def test_link_markers_in_text():
    soup = make_soup((SITE / "me/people.html").read_text(encoding="utf-8"))
    links = LinkMap()
    text = element_text(clean_soup(soup).body, "http://localhost/me/people.html", links)
    assert "Dr. Rohan Mehta" in text and "View Profile [L" in text
    assert "http://localhost/me/profiles/rohan-mehta.html" in links.by_url


def test_title_guesses_and_urls():
    title = "Faculty | Department of Biomedical Engineering | Northfield Institute of Technology"
    assert guess_institution(title) == "Northfield Institute of Technology"
    assert guess_department(title) == "Biomedical Engineering"
    assert registered_domain("https://me.iitb.ac.in/people") == "iitb.ac.in"
    assert registered_domain("https://www.cs.ox.ac.uk/x") == "ox.ac.uk"
    assert normalize_url("https://Uni.edu/Faculty/#top") == "https://uni.edu/Faculty"
    assert score_link("https://uni.edu/faculty", "Faculty", []) > score_link("https://uni.edu/news", "News", [])
    assert score_link("https://uni.edu/bme", "Biomedical Engineering", ["Biomedical Engineering"]) >= 6


def test_resume_redaction():
    text = "Mail me: a.b@example.com, call +91 98765 43210, see github.com/someone. CGPA 8.9, 2024 - 2025"
    out = redact_contact_info(text)
    assert "example.com" not in out and "98765" not in out and "github.com/someone" not in out
    assert "8.9" in out and "2024 - 2025" in out


ASPNET_PAGE = """<html><head><title>Faculty | Example College</title></head><body>
<form id="form1" method="post" action="./Faculty.aspx"><div id="ContentPlaceHolder1">
<table id="GridView1">
  <tr><th>Faculty Name</th><th>Designation</th><th>Area of Specialization</th><th>Email</th></tr>
  <tr><td><a href="FacultyProfile.aspx?id=11">Dr. A. K. Sharma</a></td><td>Professor</td>
      <td>Biomechanics, Gait Analysis</td><td>aksharma[at]college[dot]ac[dot]in</td></tr>
  <tr><td><a href="FacultyProfile.aspx?id=12">Dr. Kavya Nair</a></td><td>Associate Professor</td>
      <td>Power Electronics</td><td>kavya[at]college[dot]ac[dot]in</td></tr>
  <tr><td><a href="FacultyProfile.aspx?id=13">Prof. S. Banerjee</a></td><td>Professor</td>
      <td>Fluid Mechanics, CFD</td><td>sbanerjee[at]college[dot]ac[dot]in</td></tr>
  <tr><td><a href="FacultyProfile.aspx?id=14">Ms. Ritu Singh</a></td><td>Assistant Professor</td>
      <td>EMG Signal Processing</td><td>ritu[at]college[dot]ac[dot]in</td></tr>
</table></div></form></body></html>"""

DRUPAL_PAGE = """<html><head><title>People | School of Engineering</title></head><body><div class="view-content">
<div class="views-row"><div class="views-field-title"><span class="field-content"><a href="/people/jane-doe">Jane Doe</a></span></div>
  <div class="views-field-field-position">Assistant Professor</div>
  <div class="views-field-field-research">Research Areas: Neural engineering; EMG; prosthetic control</div></div>
<div class="views-row"><div class="views-field-title"><span class="field-content"><a href="/people/john-roe">John Roe</a></span></div>
  <div class="views-field-field-position">Professor</div>
  <div class="views-field-field-research">Research Areas: Structural health monitoring</div></div>
</div></body></html>"""


def test_aspnet_page_wrapped_in_a_form():
    soup = make_soup(ASPNET_PAGE)
    entries = {e["name"]: e for e in find_person_entries(soup, "http://college.ac.in/Faculty.aspx")}
    assert set(entries) == {"A. K. Sharma", "Kavya Nair", "S. Banerjee", "Ritu Singh"}
    assert entries["A. K. Sharma"]["research_areas"] == ["Biomechanics", "Gait Analysis"]
    assert entries["A. K. Sharma"]["email"] == "aksharma@college.ac.in"
    assert entries["A. K. Sharma"]["profile_url"] == "http://college.ac.in/FacultyProfile.aspx?id=11"
    assert "Kavya Nair" in element_text(clean_soup(soup).body)     # the <form> must not be removed


def test_drupal_views_layout():
    entries = {e["name"]: e for e in find_person_entries(make_soup(DRUPAL_PAGE), "https://eng.example.edu/people")}
    assert set(entries) == {"Jane Doe", "John Roe"}
    assert entries["Jane Doe"]["designation"] == "Assistant Professor"
    assert entries["Jane Doe"]["research_areas"] == ["Neural engineering", "EMG", "prosthetic control"]
    assert entries["Jane Doe"]["profile_url"] == "https://eng.example.edu/people/jane-doe"
