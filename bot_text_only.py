# bot_text_only.py
# Простой текстовый бот для испанского (B1–B2) с бесплатным LLM через Hugging Face Inference API.
# Без голосовых сообщений.
# Включён минимальный HTTP-слушатель для работы на Render Web Service.

import os
import logging
import asyncio
from typing import List, Dict, Any, Optional
from http.server import HTTPServer, BaseHTTPRequestHandler
import threading

from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from aiogram.types import Message
from huggingface_hub import InferenceClient

# ================= Config =================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
HF_TOKEN = os.getenv("HF_TOKEN")  # токен Hugging Face

if not TELEGRAM_TOKEN or not HF_TOKEN:
    logging.error("Не найдены TELEGRAM_TOKEN или HF_TOKEN в окружении.")
    raise SystemExit("Отсутствуют необходимые переменные окружения.")

# Выбираем модель для chat completion (можно заменить на другую)
HF_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"

client = InferenceClient(token=HF_TOKEN)

# Промпт для LLM (только испанский, B1–B2)
LLM_SYSTEM_PROMPT_ES = """
Eres un profesor de español nativo для estudiantes de nivel B1–B2.
Tu tarea es:

1) Responder al estudiante de manera natural en español, como en una conversación real.
2) Mostrar:
   - `original`: el texto original del estudiante.
   - `correction`: versión corregida y más natural de ese texto.
   - `explanation`: explicaciones breves en español de los errores (gramatica, vocabulario, naturalidad).
   - `bot_reply`: tu respuesta conversacional (solo texto, sin explicaciones).

Reglas:
- Solo usa español. No uses ruso ni otros idiomas.
- Mantente en nivel B1–B2: ni demasiado básico ni demasiado académico.
- Si el estudiante escribe algo muy corto o ambiguo, hazle preguntas para continuar la conversación.
- Las explicaciones de errores deben ser claras y útiles, pero no demasiado largas.

Estructura de respuesta:
Devuelve un JSON con estos campos:
{
  "original": "...",
  "correction": "...",
  "explanation": "...",
  "bot_reply": "..."
}

No incluyas texto extra fuera del JSON.
"""

# ================= Helpers =================

async def call_llm(user_text: str, history: List[Dict[str, str]]) -> Dict[str, Any]:
    """
    Invocar LLM (Hugging Face Inference) con contexto и вернуть JSON:
    original, correction, explanation, bot_reply.
    """
    messages = [
        {"role": "system", "content": LLM_SYSTEM_PROMPT_ES},
    ]

    # Добавить контекст (historial)
    for h in history:
        messages.append({"role": h["role"], "content": h["content"]})

    messages.append({"role": "user", "content": f"Texto del estudiante:\n{user_text}"})

    try:
        completion = client.chat.completions.create(
            model=HF_MODEL,
            messages=messages,
            max_tokens=1000,
            temperature=0.7,
        )
    except Exception as e:
        logging.error(f"Error en LLM (Hugging Face): {e}")
        return None

    raw = completion.choices[0].message.content
    import json
    try:
        data = json.loads(raw)
    except Exception as e:
        logging.error(f"Error parsing JSON de LLM: {e}")
        data = {
            "original": user_text,
            "correction": user_text,
            "explanation": "No se pudo generar explicacion automatica.",
            "bot_reply": raw,
        }
    return data

def build_text_with_corrections(result: Dict[str, Any]) -> str:
    """
    Construir texto final для пользователя:
    - original
    - correction
    - explanation
    - bot_reply
    """
    original = result.get("original", "")
    correction = result.get("correction", "")
    explanation = result.get("explanation", "")
    bot_reply = result.get("bot_reply", "")

    text = (
        f"📝 Tu texto:\n{original}\n\n"
        f"✅ Versión corregida:\n{correction}\n\n"
        f"💡 Explicación:\n{explanation}\n\n"
        f"🗣️ Mi respuesta:\n{bot_reply}"
    )
    return text

# ================= Bot setup =================

bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher()

user_history: Dict[int, List[Dict[str, str]]] = {}
MAX_HISTORY = 10

def get_history(user_id: int) -> List[Dict[str, str]]:
    return user_history.get(user_id, [])

def add_to_history(user_id: int, role: str, content: str):
    if user_id not in user_history:
        user_history[user_id] = []
    history = user_history[user_id]
    history.append({"role": role, "content": content})
    if len(history) > MAX_HISTORY:
        history.pop(0)

# ================= Commands =================

@dp.message(Command("start"))
async def cmd_start(message: Message):
    add_to_history(message.from_user.id, "system", "Inicio de conversación.")
    await message.answer(
        "Hola! Soy tu bot de práctica de español (nivel B1–B2).\n"
        "Escribe un mensaje en texto и yo:\n"
        "- mostraré¹¹ tu texto original,\n"
        "- lo corregiré¹¹,\n"
        "- explicaré¹¹ tus errores,\n"
        "- y te responderé¹¹ en español."
    )

# ================= Main logic =================

@dp.message()
async def handle_any_message(message: Message):
    user_id = message.from_user.id

    if not message.text:
        return

    user_text = message.text.strip()
    if not user_text:
        return

    # LLM
    history = get_history(user_id)
    result = await call_llm(user_text, history)
    if not result:
        await message.answer("No pude generar una respuesta. Por favor, intenta de nuevo.")
        return

    text_to_user = build_text_with_corrections(result)
    await message.answer(text_to_user)

    bot_reply = result.get("bot_reply", "")
    add_to_history(user_id, "user", user_text)
    add_to_history(user_id, "assistant", bot_reply)


# ================= HTTP server для Render Web Service =================

class DummyHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        self.wfile.write(b"OK")

    def log_message(self, format, *args):
        pass

def start_dummy_server():
    server = HTTPServer(("0.0.0.0", 8080), DummyHandler)
    server.serve_forever()

def run_dummy_server_in_thread():
    thread = threading.Thread(target=start_dummy_server, daemon=True)
    thread.start()


# ================= Main =================

async def main():
    run_dummy_server_in_thread()
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())