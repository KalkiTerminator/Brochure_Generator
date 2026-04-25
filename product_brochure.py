import os
import json
import sys
from dotenv import load_dotenv
from bs4 import BeautifulSoup
import requests
from openai import OpenAI

# ---------------------------------------------------------------------------
# Scraper (inlined from scraper.py)
# ---------------------------------------------------------------------------

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/117.0.0.0 Safari/537.36"
}


def fetch_website_contents(url):
    response = requests.get(url, headers=headers)
    soup = BeautifulSoup(response.content, "html.parser")
    title = soup.title.string if soup.title else "No title found"
    if soup.body:
        for irrelevant in soup.body(["script", "style", "img", "input"]):
            irrelevant.decompose()
        text = soup.body.get_text(separator="\n", strip=True)
    else:
        text = ""
    return (title + "\n\n" + text)[:2_000]


def fetch_website_links(url):
    response = requests.get(url, headers=headers)
    soup = BeautifulSoup(response.content, "html.parser")
    links = [link.get("href") for link in soup.find_all("a")]
    return [link for link in links if link]


# Use rich IPython display when inside a Jupyter kernel; fall back to print otherwise
_in_notebook = "ipykernel" in sys.modules
if _in_notebook:
    from IPython.display import Markdown, display, update_display

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv(override=True)
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    print("API key not found. Please set the OPENAI_API_KEY environment variable.")
elif not api_key.startswith("sk-proj-"):
    print("Invalid API key format. Please check your OPENAI_API_KEY.")
else:
    print("API key is valid.")

MODEL = "gpt-4o"
openai = OpenAI()

# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

# Instructs the model to pick brochure-relevant links from a page's link list
link_system_prompt = """
You are provided with a list of links found on a webpage.
You are able to decide which of the links would be most relevant to include in a brochure about the company,
such as links to an About page, or a Company page, or Careers/Jobs pages.
You should respond in JSON as in this example:

{
    "links": [
        {"type": "about page", "url": "https://full.url/goes/here/about"},
        {"type": "careers page", "url": "https://another.full.url/careers"}
    ]
}
"""

# Instructs the model to write the final markdown brochure
brochure_system_prompt = """
You are an assistant that analyzes the contents of several relevant pages from a company website and creates a short brochure about the company for prospective customers, investors and recruits.
Respond in markdown without code blocks.
Include details of company culture, customers and careers/jobs if you have the information.
"""

# ---------------------------------------------------------------------------
# Link selection helpers
# ---------------------------------------------------------------------------

def get_links_user_prompt(url):
    """Build the user prompt that lists all hrefs found on `url`."""
    user_prompt = (
        f"Here is the list of links on the website {url} -\n"
        "Please decide which of these are relevant web links for a brochure about the company, "
        "respond with the full https URL in JSON format.\n"
        "Do not include Terms of Service, Privacy, email links.\n\n"
        "Links (some might be relative links):\n\n"
    )
    links = fetch_website_links(url)
    user_prompt += "\n".join(links)
    return user_prompt


def select_relevant_links(url):
    """Ask the model to filter `url`'s links down to brochure-relevant ones."""
    response = openai.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": link_system_prompt},
            {"role": "user", "content": get_links_user_prompt(url)},
        ],
        response_format={"type": "json_object"},
    )
    result = response.choices[0].message.content
    links = json.loads(result)
    print(f"Found {len(links['links'])} relevant links")
    return links

# ---------------------------------------------------------------------------
# Content aggregation
# ---------------------------------------------------------------------------

def fetch_page_and_all_relevant_links(url):
    """Scrape the landing page and every relevant sub-page, return combined text."""
    contents = fetch_website_contents(url)
    relevant_links = select_relevant_links(url)

    result = f"## Landing Page:\n\n{contents}\n## Relevant Links:\n"
    for link in relevant_links["links"]:
        result += f"\n\n### Link: {link['type']}\n"
        result += f"{fetch_website_contents(link['url'])}\n"
    return result

# ---------------------------------------------------------------------------
# Brochure generation
# ---------------------------------------------------------------------------

def get_brochure_user_prompt(company_name, url):
    """Assemble the user prompt that contains scraped page content."""
    user_prompt = (
        f"You are looking at a company called: {company_name}\n"
        "Here are the contents of its landing page and other relevant pages;\n"
        "use this information to build a short brochure of the company in markdown without code blocks.\n\n\n"
    )
    user_prompt += fetch_page_and_all_relevant_links(url)
    # Truncate to stay within token budget
    return user_prompt[:5_000]


def create_brochure(company_name, url):
    """Generate and display a markdown brochure (single-shot, no streaming)."""
    response = openai.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": brochure_system_prompt},
            {"role": "user", "content": get_brochure_user_prompt(company_name, url)},
        ],
    )
    result = response.choices[0].message.content
    if _in_notebook:
        display(Markdown(result))
    else:
        print(result)


def stream_brochure(company_name, url):
    """Generate and stream a markdown brochure (typewriter effect in Jupyter, plain print in terminal)."""
    stream = openai.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": brochure_system_prompt},
            {"role": "user", "content": get_brochure_user_prompt(company_name, url)},
        ],
        stream=True,
    )

    if _in_notebook:
        response = ""
        display_handle = display(Markdown(""), display_id=True)
        for chunk in stream:
            response += chunk.choices[0].delta.content or ""
            update_display(Markdown(response), display_id=display_handle.display_id)
    else:
        # Terminal: print each token as it arrives
        for chunk in stream:
            print(chunk.choices[0].delta.content or "", end="", flush=True)
        print()  # newline after stream ends

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Change company name and URL to generate a brochure for any company
    stream_brochure("Firecrawl", "https://www.firecrawl.dev/")
