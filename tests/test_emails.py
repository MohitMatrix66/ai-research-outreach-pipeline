from bs4 import BeautifulSoup

from src.emails import (best_email_for_name, decode_cfemail, emails_in_text, extract_emails, is_generic_email,
                        normalize_email)


def test_plain_and_obfuscated_forms():
    text = """
        Plain: rsharma@bme.example.edu
        Brackets: arao [at] northfield [dot] edu
        Parens: meera.k(at)uni(dot)ac(dot)in
        Words: kiran at example dot org
        Upper: SINGH AT IITX DOT AC DOT IN
        Mixed: priya@cse [dot] example [dot] edu
    """
    found = emails_in_text(text)
    assert "rsharma@bme.example.edu" in found
    assert "arao@northfield.edu" in found
    assert "meera.k@uni.ac.in" in found
    assert "kiran@example.org" in found
    assert "singh@iitx.ac.in" in found
    assert "priya@cse.example.edu" in found


def test_no_false_positives_from_prose():
    text = "She did her PhD at MIT. He works at example.edu and logo@2x.png is an image."
    assert emails_in_text(text) == []


def test_cloudflare_and_mailto():
    html = """<a href="mailto:Prof.X@Uni.edu?subject=Hi">Email</a>
              <a href="/cdn-cgi/l/email-protection#5a3b283b351a3435282e323c333f363e743f3e2f">[email protected]</a>"""
    found = extract_emails(BeautifulSoup(html, "lxml"))
    assert found == ["prof.x@uni.edu", "arao@northfield.edu"]
    assert decode_cfemail("5a3b283b351a3435282e323c333f363e743f3e2f") == "arao@northfield.edu"


def test_generic_and_best_for_name():
    assert is_generic_email("info@uni.edu")
    assert is_generic_email("bme-office@uni.edu")
    assert not is_generic_email("ananya.rao@uni.edu")
    emails = ["office@uni.edu", "neha.gupta@uni.edu", "rkumar@uni.edu"]
    assert best_email_for_name(emails, "Rajesh Kumar") == "rkumar@uni.edu"
    assert best_email_for_name(emails, "Neha Gupta") == "neha.gupta@uni.edu"
    assert best_email_for_name(emails, "Someone Else", allow_single=False) == ""
    assert best_email_for_name(["only.person@uni.edu"], "Unrelated Name") == "only.person@uni.edu"
    assert normalize_email("MAILTO:A.B@X.EDU") == "a.b@x.edu"
    assert normalize_email("not an email") == ""
