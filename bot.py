from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from fastapi import FastAPI

MODEL_ID = "ibm-granite/granite-3.3-2b-instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load tokenizer + model
tok = AutoTokenizer.from_pretrained(MODEL_ID)
llm = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16
).to(device)

def ask_bot(user_text: str) -> str:
    """Send a user message to the model and get a reply"""
    messages = [
        {"role": "system", "content": "You are a helpful personal finance assistant. Keep answers clear and simple."},
        {"role": "user", "content": user_text}
    ]

    # Prepare input
    inp = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(inp, return_tensors="pt").to(device)

    # Generate response
    output = llm.generate(**inputs, max_new_tokens=300)
    reply = tok.decode(output[0], skip_special_tokens=True)

    # Extract assistant part only
    reply = reply.split("assistant\n")[-1].strip()
    return reply
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from fastapi import FastAPI

MODEL_ID = "ibm-granite/granite-3.3-2b-instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL_ID)
llm = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to(device)

# ----------------- Fake Finance Database -----------------
USER_DATA = {
    "balance": 5000.00,
    "expenses": [],
    "budget": {}
}

# ----------------- Finance Tools -----------------
def get_balance():
    return f"Your current balance is ${USER_DATA['balance']:.2f}."

def add_expense(category, amount):
    USER_DATA["expenses"].append({"category": category, "amount": amount})
    USER_DATA["balance"] -= amount
    return f"Added expense of ${amount:.2f} for {category}. Your new balance is ${USER_DATA['balance']:.2f}."

def set_budget(category, amount):
    USER_DATA["budget"][category] = amount
    return f"Budget set: ${amount:.2f} for {category}."

def analyze_expenses():
    if not USER_DATA["expenses"]:
        return "No expenses recorded yet."
    summary = {}
    for e in USER_DATA["expenses"]:
        summary[e["category"]] = summary.get(e["category"], 0) + e["amount"]
    report = "Here’s your expense summary:\n"
    for cat, amt in summary.items():
        report += f"- {cat}: ${amt:.2f}\n"
    return report

# ----------------- AI Response -----------------
def ask_bot(user_text: str) -> str:
    """Use Granite model for explanations and advice"""
    messages = [
        {"role": "system", "content": "You are a personal finance coach. Explain things in detail, step by step, and keep it simple."},
        {"role": "user", "content": user_text}
    ]
    inp = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(inp, return_tensors="pt").to(device)
    output = llm.generate(**inputs, max_new_tokens=400)
    reply = tok.decode(output[0], skip_special_tokens=True)
    return reply.split("assistant\n")[-1].strip()

# ----------------- Orchestration -----------------
def handle_query(user_text: str) -> str:
    """Decide if user wants finance action or explanation"""
    lower = user_text.lower()

    if "balance" in lower:
        return get_balance()
    elif "add expense" in lower:
        # Example: "add expense 200 food"
        try:
            parts = lower.split()
            amount = float(parts[2])
            category = parts[3]
            return add_expense(category, amount)
        except:
            return "Try: add expense 200 food"
    elif "set budget" in lower:
        # Example: "set budget 500 groceries"
            parts = lower.split()
            amount = float(parts[2])
            category = parts[3]
            return set_budget(category, a)


# ---------------- FASTAPI APP ----------------
app = FastAPI()

@app.post("/chat")
async def chat(msg: dict):
    user_text = msg.get("message", "")
    reply = ask_bot(user_text)
    return {"reply": reply}
from transformers import pipeline

# Load Granite speech model
speech = pipeline("text-to-speech", model="ibm-granite/granite-speech-3.3-2b")

# Finance mantra
text = "Pay yourself first. Invest early. Let compound interest do the heavy lifting."

# Generate speech
audio = speech(text)
with open("finance_lesson.wav", "wb") as f:
    f.write(audio["audio"])
