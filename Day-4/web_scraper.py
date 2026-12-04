import requests
from bs4 import BeautifulSoup

url = "https://example.com"

# Send HTTP GET request
response = requests.get(
    url,
    timeout=15,
    headers={"User-Agent": "LearningBot/1.0"}
)

# Check response status (raises an error for 4xx/5xx responses)
response.raise_for_status()

# Parse HTML
soup = BeautifulSoup(response.text, "html.parser")

# Extract title
title = soup.title.get_text(strip=True) if soup.title else "No title"

# Remove unnecessary elements
for element in soup(["script", "style", "nav", "footer"]):
    element.decompose()

# Extract clean text
content = soup.get_text(separator=" ", strip=True)

print("Website Title:", title)
print("\nWebsite Content:")
print(content)