import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    max_retries=0
)

# Automatically pull all text/chat models available on your key (including Gemma backups)
SKIP_KEYWORDS = ("tts", "image", "embedding", "aqa", "vision", "audio", "robotics")
all_models = [
    m.id.replace("models/", "")
    for m in client.models.list()
    if ("gemini" in m.id.lower() or "gemma" in m.id.lower())
    and not any(bad in m.id.lower() for bad in SKIP_KEYWORDS)
]

# Put faster/less congested models (like lite, 3.5, or gemma) first
MODELS = sorted(
    all_models,
    key=lambda x: (
        "lite" not in x,
        "gemma" not in x,
        "3.5" not in x
    )
)

messages = [
    {"role": "system", "content": "You are a helpful AI assistant."}
]

print("================================")
print("       MY FIRST AI CHATBOT")
print("================================")
print(f"Loaded {len(MODELS)} fallback models: {MODELS[:4]}...")
print("Type 'exit' to quit.\n")

while True:
    user_input = input("Enter your question:\n").strip()

    if user_input.lower() == "exit":
        print("\nGoodbye!")
        break

    if not user_input:
        continue

    messages.append({"role": "user", "content": user_input})

    for model_name in MODELS:
        try:
            print(f"Thinking (using {model_name})...")
            response = client.chat.completions.create(
                model=model_name,
                messages=messages
            )
            answer = response.choices[0].message.content
            messages.append({"role": "assistant", "content": answer})

            print("\nAI Response:")
            print(answer)
            print("\n================================\n")
            break
        except Exception as e:
            print(f"[{model_name}: {getattr(e, 'status_code', 'Error')}] Switching...")
    else:
        print("\nAll available models are currently overloaded. Try again in a moment.\n")
        messages.pop()