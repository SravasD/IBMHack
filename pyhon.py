import torch, torchaudio
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq, AutoModelForCausalLM, AutoTokenizer

ASR_ID = "ibm-granite/granite-speech-3.3-2b"
LLM_ID = "ibm-granite/granite-3.3-2b-instruct"

device = "cuda" if torch.cuda.is_available() else "cpu"
asr_proc = AutoProcessor.from_pretrained(ASR_ID)
asr = AutoModelForSpeechSeq2Seq.from_pretrained(ASR_ID, device_map=device, torch_dtype=torch.bfloat16)

tok = AutoTokenizer.from_pretrained(LLM_ID)
llm = AutoModelForCausalLM.from_pretrained(LLM_ID, device_map=device, torch_dtype=torch.bfloat16)
wav, sr = torchaudio.load("user_audio.wav", normalize=True)  # mono, 16k recommended
chat = [{"role":"system","content":"You are Granite."},
        {"role":"user","content":"<|audio|>Please transcribe."}]
prompt = asr_proc.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
model_in = asr_proc(prompt, wav, device=device, return_tensors="pt").to(device)
gen = asr.generate(**model_in, max_new_tokens=256)
text = asr_proc.tokenizer.decode(gen[0][model_in["input_ids"].shape[-1]:], skip_special_tokens=True)
TOOLS = {
 "get_balance": {"acct_id":"str"},
 "list_txns": {"acct_id":"str","since":"YYYY-MM-DD","until":"YYYY-MM-DD"},
 "set_budget": {"category":"str","amount":"float","period":"monthly|weekly"},
 "analyze_spend": {"window_days":"int"},
 "pay_bill": {"biller":"str","amount":"float","date":"YYYY-MM-DD"}
}
SYSTEM = """You are a cautious personal-finance coach. 
Always produce a single JSON object: {"action": <one of TOOLS>, "args": {...}, "thought": "<brief>"}.
If unsafe or unclear, use {"action":"none","args":{},"thought":"..."}."""
user = f"User said: {text}\nTOOLS={list(TOOLS.keys())}"
inp = tok.apply_chat_template([{"role":"system","content":SYSTEM},{"role":"user","content":user}],
                              tokenize=False, add_generation_prompt=True)
out = llm.generate(**tok(inp, return_tensors="pt").to(device), max_new_tokens=256)
intent_json = tok.decode(out[0], skip_special_tokens=True).split("assistant\n")[-1].strip()
from fastapi import FastAPI, UploadFile
app = FastAPI()

@app.post("/voice")
async def voice(file: UploadFile):
    import torchaudio, json
    wav, sr = torchaudio.load(file.file, normalize=True)
    # 1) ASR
    chat=[{"role":"system","content":"You are Granite."},
          {"role":"user","content":"<|audio|>Please transcribe."}]
    prompt = asr_proc.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    mi = asr_proc(prompt, wav, device=device, return_tensors="pt").to(device)
    gen = asr.generate(**mi, max_new_tokens=256)
    user_text = asr_proc.tokenizer.decode(gen[0][mi["input_ids"].shape[-1]:], skip_special_tokens=True)
    # 2) Intent
    inp = tok.apply_chat_template([{"role":"system","content":SYSTEM},{"role":"user","content":user_text}],
                                  tokenize=False, add_generation_prompt=True)
    out = llm.generate(**tok(inp, return_tensors="pt").to(device), max_new_tokens=256)
    intent = tok.decode(out[0], skip_special_tokens=True).split("assistant\n")[-1].strip()
    intent = json.loads(intent)  # validate!
    # 3) Act (example: balance)
    if intent["action"]=="get_balance":
        result = {"balance":"₹1,23,450","acct_id":intent["args"]["acct_id"]}
        reply_text = f"Your balance is {result['balance']}."
    else:
        reply_text = "I can help with balances, budgets, spend analysis, and bills."
    # 4) TTS (pseudo)
    # audio_bytes = tts.speak(reply_text)
    return {"transcript": user_text, "reply_text": reply_text}
