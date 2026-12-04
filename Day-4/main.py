import os
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    max_retries=0
)

# Auto-discover uncongested Gemini/Gemma chat models on your key
SKIP_KEYWORDS = ("tts", "image", "embedding", "aqa", "vision", "audio", "robotics")
all_models = [
    m.id.replace("models/", "")
    for m in client.models.list()
    if ("gemini" in m.id.lower() or "gemma" in m.id.lower())
    and not any(bad in m.id.lower() for bad in SKIP_KEYWORDS)
]
MODELS = sorted(
    all_models,
    key=lambda x: ("lite" not in x, "gemma" not in x, "3.5" not in x)
)


def normalize_and_validate_url(raw_url: str) -> str:
    """Ensures the URL has a valid scheme and domain."""
    url = raw_url.strip()
    if not url:
        raise ValueError("URL cannot be empty.")
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    parsed = urlparse(url)
    if not parsed.netloc or "." not in parsed.netloc:
        raise ValueError(f"Invalid URL format: '{raw_url}'")
    return url


def extract_website(url: str) -> tuple[str, str, int]:
    """Fetches a webpage, strips clutter tags, and returns (title, truncated_text, total_chars)."""
    response = requests.get(
        url,
        timeout=15,
        headers={"User-Agent": "LearningBot/1.0"}
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Extract page title before modifying DOM
    title = soup.title.get_text(strip=True) if soup.title else "Unknown Title"

    # Remove non-content elements
    for element in soup(["script", "style", "nav", "footer", "noscript"]):
        element.decompose()

    clean_text = soup.get_text(separator=" ", strip=True)
    total_chars = len(clean_text)

    if total_chars == 0:
        raise ValueError("No readable text could be extracted from this page (it may require JavaScript).")

    return title, clean_text[:10000], total_chars


def generate_summary(title: str, content: str) -> str:
    """Sends extracted website content to the LLM and returns a formatted summary."""
    prompt = f"""
Analyze and summarize the following website content.

Website Title: {title}
Website Content:
{content}

Format your response strictly with these two sections:

AI SUMMARY:

Provide a concise overview of what the website is about, its main services/purpose, and important details.

KEY TAKEAWAYS:

1. First key takeaway
2. Second key takeaway
3. Third key takeaway
"""

    for model_name in MODELS:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a professional research assistant that creates clear, structured website summaries."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.3
            )
            return response.choices[0].message.content.strip()
        except Exception:
            continue

    raise RuntimeError("All available LLM models are currently overloaded (503). Please try again shortly.")


def main():
    raw_url = input("Enter website URL: ")

    try:
        url = normalize_and_validate_url(raw_url)
        print("Fetching and extracting website content...")
        title, content, char_count = extract_website(url)

        print("Generating AI summary...")
        summary_output = generate_summary(title, content)

        print("\n====================================")
        print("       AI WEBSITE SUMMARIZER")
        print("====================================\n")
        print(f"Website URL:\n{url}\n")
        print(f"Website Title:\n{title}\n")
        print(f"Extracted Characters:\n{char_count}\n")
        print(summary_output)
        print("\n====================================")

    except ValueError as error:
        print(f"\nInput Error: {error}")
    except requests.exceptions.Timeout:
        print("\nNetwork Error: The request timed out while trying to reach the website.")
    except requests.exceptions.ConnectionError:
        print("\nNetwork Error: Could not connect to the website. Check the URL or your internet connection.")
    except requests.exceptions.HTTPError as error:
        print(f"\nHTTP Error: The website returned an error ({error}).")
    except requests.RequestException as error:
        print(f"\nWebsite Extraction Error: {error}")
    except Exception as error:
        print(f"\nApplication Error: {error}")


if __name__ == "__main__":
    main()