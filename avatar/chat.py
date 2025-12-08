import ollama

from . import config


def chat(user_text: str, history: list, client=ollama):
    history.append({"role": "user", "content": user_text})
    response = client.chat(
        model=config.MODEL_NAME,
        messages=[{"role": "system", "content": config.SYSTEM_PROMPT}] + history,
        options=config.LLM_OPTIONS,
    )
    reply = response["message"]["content"]
    history.append({"role": "assistant", "content": reply})
    trim_history(history)
    return reply


def trim_history(history: list):
    """Keep only the latest messages to limit context growth."""
    if len(history) > config.HISTORY_MAX_MESSAGES:
        del history[0:len(history) - config.HISTORY_MAX_MESSAGES]
