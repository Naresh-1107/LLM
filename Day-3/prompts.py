def build_prompt(technique: str, user_input: str, role: str = "Senior Software Engineer") -> list[dict]:
    """
    Constructs the Chat Completions messages list based on the selected prompting technique.
    """
    if technique == "1":  # Zero-Shot Prompting
        return [
            {
                "role": "system",
                "content": "You are a clear, concise, and helpful AI assistant."
            },
            {
                "role": "user",
                "content": user_input
            }
        ]

    elif technique == "2":  # Few-Shot Prompting
        # Provides input/output examples so the model follows a structured pattern
        return [
            {
                "role": "system",
                "content": "You are an expert technical explainer. Always answer using the exact structured format shown in the examples."
            },
            {
                "role": "user",
                "content": "Explain API"
            },
            {
                "role": "assistant",
                "content": (
                    "Concept: API (Application Programming Interface)\n"
                    "Analogy: Like a waiter in a restaurant taking your order to the kitchen and bringing back food.\n"
                    "Key Takeaway: It allows two separate software applications to talk to each other."
                )
            },
            {
                "role": "user",
                "content": "Explain Git"
            },
            {
                "role": "assistant",
                "content": (
                    "Concept: Git\n"
                    "Analogy: Like a video game save-point system for your code.\n"
                    "Key Takeaway: It tracks file changes over time so you can collaborate and revert mistakes."
                )
            },
            {
                "role": "user",
                "content": user_input
            }
        ]

    elif technique == "3":  # Role-Based Prompting
        return [
            {
                "role": "system",
                "content": (
                    f"You are acting as a {role}. Respond strictly from this persona's perspective, "
                    "using appropriate domain vocabulary, tone, and practical insights."
                )
            },
            {
                "role": "user",
                "content": user_input
            }
        ]

    else:
        raise ValueError("Invalid prompting technique selected.")