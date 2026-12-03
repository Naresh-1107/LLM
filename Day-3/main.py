import os
from dotenv import load_dotenv
from openai import OpenAI
from prompts import build_prompt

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

TECHNIQUE_NAMES = {
    "1": "Zero-Shot Prompting",
    "2": "Few-Shot Prompting",
    "3": "Role-Based Prompting",
}


def get_temperature() -> float:
    raw = input("Enter temperature (0.0 = focused, 0.7 = balanced, 1.5 = creative) [default 0.7]: ").strip()
    if not raw:
        return 0.7
    try:
        temp = float(raw)
        if 0.0 <= temp <= 2.0:
            return temp
        print("Out of range (0.0 - 2.0). Using default 0.7.")
        return 0.7
    except ValueError:
        print("Invalid number. Using default 0.7.")
        return 0.7


def main():
    print("==========================================")
    print("       PROMPT ENGINEERING PLAYGROUND      ")
    print("==========================================")

    while True:
        print("\nSelect a Prompting Technique:")
        print("  1. Zero-Shot Prompting")
        print("  2. Few-Shot Prompting")
        print("  3. Role-Based Prompting")
        print("  4. Exit")

        choice = input("\nEnter choice (1-4): ").strip()

        if choice == "4" or choice.lower() == "exit":
            print("\nExiting Prompt Playground. Goodbye!")
            break

        if choice not in TECHNIQUE_NAMES:
            print("Invalid option. Please choose 1, 2, 3, or 4.")
            continue

        role = "Senior Software Engineer"
        if choice == "3":
            custom_role = input("Enter a role/persona [default: Senior Software Engineer]: ").strip()
            if custom_role:
                role = custom_role

        user_input = input("\nEnter your prompt/question:\n").strip()
        if not user_input:
            print("Input cannot be empty.")
            continue

        temperature = get_temperature()

        # Generate the structured prompt
        messages = build_prompt(choice, user_input, role=role)

        print("\n------------------------------------------")
        print(f"Technique   : {TECHNIQUE_NAMES[choice]}")
        print(f"Temperature : {temperature}")
        print("Generated Prompt Messages:")
        for msg in messages:
            print(f"  [{msg['role'].upper()}]: {msg['content']}")
        print("------------------------------------------")

        # Send to LLM with model fallback
        for model_name in MODELS:
            try:
                print(f"Generating response (model: {model_name})...")
                response = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=temperature
                )
                print("\nAI Response:")
                print(response.choices[0].message.content)
                print("==========================================")
                break
            except Exception as e:
                print(f"[{model_name}: {getattr(e, 'status_code', 'Error')}] Switching...")
        else:
            print("\nAll models are currently busy. Try again in a moment.\n")


if __name__ == "__main__":
    main()