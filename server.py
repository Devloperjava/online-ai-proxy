import os, base64
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import openai, anthropic, google.generativeai as genai

# FastAPI App
app = FastAPI(title="Online AI Proxy")
origins = os.getenv("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Config
PROVIDER = os.getenv("AI_PROVIDER", "openai").lower()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
USERNAME = os.getenv("AI_PROXY_USER", "admin")
PASSWORD = os.getenv("AI_PROXY_PASS", "12345")

# Basic Auth check
def check_auth(req: Request):
    auth = req.headers.get("Authorization")
    if not auth or not auth.startswith("Basic "):
        return False
    user, pw = base64.b64decode(auth.split(" ")[1]).decode().split(":", 1)
    return user == USERNAME and pw == PASSWORD

@app.get("/health")
async def health():
    return {"status": "ok", "provider": PROVIDER}

@app.post("/generate")
async def generate(req: Request):
    if not check_auth(req):
        raise HTTPException(status_code=401, detail="Unauthorized")

    body = await req.json()
    prompt = body.get("prompt", "")
    temperature = float(body.get("temperature", 0.4))
    max_tokens = int(body.get("max_tokens", 2000))
    model = body.get("model", "gpt-4o-mini")

    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt required")

    try:
        if PROVIDER == "openai":
            openai.api_key = OPENAI_API_KEY
            r = openai.ChatCompletion.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a professional software developer assistant."},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            text = r.choices[0].message.content

        elif PROVIDER == "anthropic":
            c = anthropic.Client(api_key=ANTHROPIC_API_KEY)
            r = c.create_completion(
                model=model,
                prompt=prompt,
                max_tokens_to_sample=max_tokens,
                temperature=temperature,
            )
            text = r["completion"]

        elif PROVIDER == "google":
            genai.configure(api_key=GOOGLE_API_KEY)
            model_ = genai.GenerativeModel(model)
            r = model_.generate_content(prompt)
            text = r.text

        else:
            raise HTTPException(status_code=400, detail="Unknown provider")

        return JSONResponse({"response": text})

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
