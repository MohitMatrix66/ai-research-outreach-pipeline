# AI Research Outreach Pipeline

[![tests](https://github.com/MohitMatrix66/ai-research-outreach-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/MohitMatrix66/ai-research-outreach-pipeline/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green)

**Find the professors whose research matches yours.**

Give it your resume and a link to a university page. It reads the professors' pages, scores how well
each one matches you (0-100), and saves a ranked Excel sheet with names, emails, research topics and
the reason for each match.

I built this because looking for a research internship means opening hundreds of faculty pages by hand.

## Quick start

You need [Python 3.10 or newer](https://www.python.org/downloads/) (on Windows, tick "Add Python to PATH"
when you install it) and a free Gemini API key.

**1. Download the project**

```bash
git clone https://github.com/MohitMatrix66/ai-research-outreach-pipeline.git
cd ai-research-outreach-pipeline
```

No Git? Click **Code > Download ZIP** on this page, unzip it, and open a terminal in that folder.

**2. Install the packages**

```bash
pip install -r requirements.txt
```

**3. Add your API key**

Get a free key at [Google AI Studio](https://aistudio.google.com/apikey). Make a copy of the file
`.env.example`, name the copy `.env`, and paste your key into it:

```text
GEMINI_API_KEY=paste_your_key_here
```

**4. Add your details**

- Put your resume (PDF or DOCX) in the `data` folder.
- Open `data/interests.txt` and **replace the example lines** with your own research interests, one per line.

**5. Check and run**

```bash
python check_setup.py
python main.py
```

The program asks for your resume and the university link. The Excel file is saved in the `output` folder.

## Which link should I give?

| Link | Result |
|---|---|
| A department's **Faculty** or **People** page | Best and fastest |
| A department home page | Good |
| A university home page | Slow, and it may find news pages instead of professors |

By default it searches the whole university website, starting from your link (often 15 minutes or more).
To read **only the page you give**, add `--target 0`:

```bash
python main.py --resume data/resume.pdf --target 0 --url "https://www.example.edu/bme/faculty"
```

If you stop it, run the same command again. Finished work is saved, so it continues quickly.

## What you get

| Sheet | What is inside |
|---|---|
| **Ranked Professors** | Best match first: name, department, email, score, shared topics, why it matches, and an idea for your email |
| **Check By Hand** | Professors with no research information anywhere, so they are not scored |
| **Run Summary** | How many professors were found, and the research profile made from your resume |

| Score | Meaning |
|---|---|
| 85-100 | Strong match |
| 70-84 | Good match |
| 50-69 | Moderate match |
| 30-49 | Weak match: read the reason before you decide |
| below 30 | Removed from the sheet |

Scores are a guide. They can change by several points between runs, so always read the professor's own
page before you write.

## Useful options

| Option | What it does |
|---|---|
| `--target 0` | Read only the page you give |
| `--min-score 50` | Keep only better matches |
| `--max-profiles 15` | Quick test with a few professors |
| `--no-llm` | Run without an API key (less accurate) |
| `--fresh` | Ignore saved pages and answers |

All other settings are in `config.yaml`, with a comment next to each one.

## Problems and fixes

| Problem | Fix |
|---|---|
| `No Gemini API key found` | Check that the file is named `.env`, not `.env.txt`, and that your key is in it |
| `Model ... is not available` | `python check_setup.py` lists the models you can use. Put one in `config.yaml` |
| `Gemini is busy` or a quota message | The free limit is reached or the model is overloaded. Wait, or run again the next day: finished work is saved |
| `Could not open ...` or HTTP 403 | The website blocks automated tools. Try another page of the same department |
| 0 professors found | Give the Faculty page directly. If the website needs JavaScript: `pip install playwright`, then `playwright install chromium`, then set `render_javascript: true` in `config.yaml` |
| Matches look wrong | Make `data/interests.txt` more specific, for example "surface EMG signal processing" instead of "biomedical" |

## How it works

```mermaid
flowchart LR
    A[Resume and interests] --> B[Research profile]
    C[University link] --> D[Find professors]
    D --> E[Read their research]
    E --> F[Score each match]
    B --> F
    F --> G[Excel sheet]
```

1. **Research profile**: Gemini turns your resume and interests into a list of topics and skills.
2. **Find professors**: the crawler follows the most promising links and respects each website's `robots.txt`.
3. **Read their research**: Gemini reads each professor's page. Names and emails must really be on the page,
   so invented ones are dropped. If a page says little, published papers from
   [OpenAlex](https://openalex.org) are used.
4. **Score**: embeddings pick the most similar professors, then Gemini scores them with a fixed rubric.

The code is in `src/`, one file per step. Start with `src/pipeline.py`, which runs the steps in order.

To run the tests (no API key needed):

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Privacy and fair use

- Your resume text is sent to Google Gemini. Your email, phone number and LinkedIn/GitHub links are removed
  first, but **your name, address and other links are not**. On the free tier, Google may use this text to
  improve its products.
- Your key, resume and results stay on your computer. Git ignores them.
- Write every email yourself. Copy-paste emails to many professors get ignored.

## Author

Built by **Mohit** ([@MohitMatrix66](https://github.com/MohitMatrix66)).

## License

[MIT](LICENSE)
