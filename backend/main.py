import os, json, base64, time
import httpx, fitz
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

P = os.getenv("LLM_PROVIDER", "gemini").lower()
KEY = os.getenv("LLM_API_KEY", "")
MODEL = os.getenv("LLM_MODEL") or {"gemini": "gemini-3.8-flash", "openai": "gpt-4o-mini", "anthropic": "claude-sonnet-5-5"}[P]
LANG = {"en": "English", "hi": "Hindi", "te": "Telugu"}
RULES = ("You help Indian citizens understand government notices. Use ONLY what is printed on the notice. "
         "Never invent dates, amounts, offices or legal consequences. If something is missing or unreadable, say so. "
         "Use short, simple, everyday words a village elder would follow. You are not a lawyer.")

app = FastAPI()

@app.exception_handler(httpx.HTTPStatusError)
def llm_error(_, e):
    if e.response.status_code in (429, 503):
        return JSONResponse({"detail": "The AI service is busy right now. Wait a few seconds and press the button again"}, status_code=502)
    return JSONResponse({"detail": f"The AI service said no ({e.response.status_code}): {e.response.text[:200]}"}, status_code=502)

def _llm_once(system, text, images=(), as_json=False):
    if not KEY:
        raise HTTPException(500, "LLM_API_KEY is empty. Add your key to .env and restart")
    with httpx.Client(timeout=90) as c:
        if P == "gemini":
            parts = [{"text": text}] + [{"inline_data": {"mime_type": m, "data": d}} for m, d in images]
            body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": [{"parts": parts}]}
            if as_json:
                body["generationConfig"] = {"responseMimeType": "application/json"}
            r = c.post(f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent", params={"key": KEY}, json=body)
            r.raise_for_status()
            return r.json()["candidates"][0]["content"]["parts"][0]["text"]
        if P == "openai":
            content = [{"type": "text", "text": text}] + [{"type": "image_url", "image_url": {"url": f"data:{m};base64,{d}"}} for m, d in images]
            body = {"model": MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
            if as_json:
                body["response_format"] = {"type": "json_object"}
            r = c.post("https://api.openai.com/v1/chat/completions", headers={"Authorization": f"Bearer {KEY}"}, json=body)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        content = [{"type": "image", "source": {"type": "base64", "media_type": m, "data": d}} for m, d in images] + [{"type": "text", "text": text}]
        r = c.post("https://api.anthropic.com/v1/messages", headers={"x-api-key": KEY, "anthropic-version": "2023-06-01"},
                   json={"model": MODEL, "max_tokens": 2000, "system": system, "messages": [{"role": "user", "content": content}]})
        r.raise_for_status()
        return r.json()["content"][0]["text"]

def llm(*a, **k):
    for i in range(5):
        try:
            return _llm_once(*a, **k)
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (429, 500, 503) and i < 4:
                time.sleep(2 * (i + 1))
                continue
            raise

def b64(b): return base64.b64encode(b).decode()

@app.get("/api/health")
def health(): return {"ok": True, "provider": P, "model": MODEL}

@app.post("/api/analyze")
def analyze(files: list[UploadFile] = File(...), lang: str = Form("en")):
    imgs = []
    for f in files:
        raw = f.file.read()
        if f.content_type == "application/pdf":
            for pg in list(fitz.open(stream=raw, filetype="pdf"))[:3]:
                imgs.append(("image/png", b64(pg.get_pixmap(dpi=110).tobytes("png"))))
        else:
            imgs.append((f.content_type or "image/jpeg", b64(raw)))
    L = LANG.get(lang, "English")
    prompt = f"""Read this government notice (all images are pages of one notice). Reply with JSON only, with these keys:
notice_type (short, in {L}), department, reference_no, amount (what must be paid, with the rupee sign, or null),
deadline_iso (YYYY-MM-DD of the last date, or null), deadline_text (the last date in plain words in {L}, or null),
consequence (what the notice says happens if the deadline is missed, in {L}, or null),
explanation (3 to 4 short sentences in {L} explaining the notice to someone who cannot read it),
next_steps (3 to 5 short action steps in {L}, only from the notice), documents_needed (list in {L}, may be empty),
unclear (list of things that were blurry or unreadable, in {L}, may be empty).
Keep numbers, dates, names and reference numbers exactly as printed."""
    out = llm(RULES, prompt, imgs, as_json=True).strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        return json.loads(out)
    except ValueError:
        raise HTTPException(502, "Could not read the AI reply")

class Ask(BaseModel):
    question: str
    lang: str = "en"
    notice: dict

@app.post("/api/ask")
def ask(a: Ask):
    L = LANG.get(a.lang, "English")
    t = f"Notice details (JSON): {json.dumps(a.notice, ensure_ascii=False)}\n\nQuestion: {a.question}\n\nAnswer in {L}, in at most 3 short sentences. If the notice does not say, say so and suggest calling the issuing office."
    return {"answer": llm(RULES, t).strip()}

class Reply(BaseModel):
    detail: str
    lang: str = "en"
    notice: dict

@app.post("/api/reply")
def reply(r: Reply):
    L = LANG.get(r.lang, "English")
    t = (f"Notice details (JSON): {json.dumps(r.notice, ensure_ascii=False)}\n\nThe citizen wants to say: {r.detail}\n\n"
         f"Write a short, polite, formal reply letter in {L}, addressed to the issuing office, quoting the reference number and account details from the notice. "
         "Use [placeholders] for anything not provided, such as name or payment date. Do not claim facts the citizen did not give. End with a line: 'This is a draft, not legal advice.'")
    return {"draft": llm(RULES, t).strip()}