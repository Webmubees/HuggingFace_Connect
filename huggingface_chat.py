import os
from openai import OpenAI

# Set token if not in env (replace with yours; better to use env var)
if "HF_TOKEN" not in os.environ:
    os.environ["HF_TOKEN"] = ""  # Your valid token , Your hugging face token

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.environ["HF_TOKEN"],
)

MODEL = "HuggingFaceH4/zephyr-7b-beta:featherless-ai"  # Provider suffix; swap if needed (e.g., ":together")

def query(prompt):
    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},  # Optional system prompt for consistency
                {"role": "user", "content": prompt}
            ],
            max_tokens=100,  # Response length (adjust for shorter/longer)
            temperature=0.7,  # Creativity (0.1=deterministic, 1.0=creative)
            top_p=0.95,      # Nucleus sampling for variety
        )
        return completion.choices[0].message.content.strip() if completion.choices else "No response."
    except Exception as e:
        error_msg = str(e)
        if "401" in error_msg or "unauthorized" in error_msg.lower():
            return "Token invalid—regenerate at huggingface.co/settings/tokens."
        elif "404" in error_msg or "not found" in error_msg.lower():
            return "Model/provider not available. Try ':together' or check huggingface.co/models."
        elif "429" in error_msg:
            return "Rate limit—wait and retry."
        else:
            return f"Error: {error_msg}"

# -----------------------------
# Chat loop
print("🤖 Hugging Face Zephyr Chat (type 'exit' to quit)\n")

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        break
    ai_reply = query(user_input)
    print("AI:", ai_reply)
