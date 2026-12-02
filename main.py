
import os
import requests

from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="NEXUS AI SERVER", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Nexus-Token"],
)

NEXUS_TOKEN = os.getenv("NEXUS_ACCESS_TOKEN")

PROVIDERS = {
    "openai": {
        "key": "OPENAI_API_KEY",
        "model": "OPENAI_MODEL",
        "default_model": "gpt-6.2-astra",
        "url": "https://api.openai.com/v1/chat/completions",
    },
    "deepseek": {
        "key": "DEEPSEEK_API_KEY",
        "model": "DEEPSEEK_MODEL",
        "default_model": "deepseek-flash",
        "url": "https://api.deepseek.com/chat/completions",
    },
}

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)

def check_token(token):
    if not NEXUS_TOKEN or token != NEXUS_TOKEN:
        raise HTTPException(
            status_code=401,
            detail="Token inválido ou não configurado."
        )

@app.get("/")
def home():
    return {
        "name": "NEXUS AI SERVER",
        "status": "online",
        "version": "1.0"
    }

@app.get("/health")
def health():
    return {"status": "online"}

@app.get("/status")
def status():
    return {
        "server": "online",
        "providers": {
            "openai": bool(os.getenv("OPENAI_API_KEY")),
            "gemini": bool(os.getenv("GEMINI_API_KEY")),
            "deepseek": bool(os.getenv("DEEPSEEK_API_KEY")),
        }
    }

@app.post("/chat/{provider}")
def chat(
    provider: str,
    data: ChatRequest,
    x_nexus_token: str = Header(default="")
):
    check_token(x_nexus_token)

    provider = provider.lower().strip()

    if provider == "gemini":
        return chat_gemini(data.message)

    if provider not in PROVIDERS:
        raise HTTPException(400, "Modelo não reconhecido.")

    config = PROVIDERS[provider]
    api_key = os.getenv(config["key"])

    if not api_key:
        raise HTTPException(
            503,
            f"API Key de {provider} não configurada."
        )

    model = os.getenv(config["model"], config["default_model"])

    try:
        response = requests.post(
            config["url"],
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": data.message
                    }
                ]
            },
            timeout=90
        )

        if not response.ok:
            raise HTTPException(
                response.status_code,
                f"Erro na API {provider}: {response.text[:1000]}"
            )

        result = response.json()
        answer = result["choices"][0]["message"]["content"]

        return {
            "provider": provider,
            "model": model,
            "response": answer,
            "success": True
        }

    except requests.RequestException:
        raise HTTPException(
            502,
            f"Falha na conexão com {provider}."
        )
    except (KeyError, IndexError, TypeError, ValueError):
        raise HTTPException(
            502,
            f"Resposta inesperada da API {provider}."
        )

def chat_gemini(message):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            503,
            "API Key do Gemini não configurada."
        )

    model = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.8-flash"
    )

    url = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{model}:generateContent"
    )

    try:
        response = requests.post(
            url,
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json"
            },
            json={
                "contents": [{
                    "parts": [{"text": message}]
                }]
            },
            timeout=90
        )

        if not response.ok:
            raise HTTPException(
                response.status_code,
                f"Erro na API Gemini: {response.text[:1000]}"
            )

        result = response.json()
        answer = result["candidates"][0]["content"]["parts"][0]["text"]

        return {
            "provider": "gemini",
            "model": model,
            "response": answer,
            "success": True
        }

    except requests.RequestException:
        raise HTTPException(
            502,
            "Falha na conexão com Gemini."
        )
    except (KeyError, IndexError, TypeError, ValueError):
        raise HTTPException(
            502,
            "Resposta inesperada do Gemini."
        )
