import os
import sqlite3
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

conn = sqlite3.connect("ultron.db", check_same_thread=False)
conn.execute("CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT, content TEXT)")
conn.commit()

class ChatReq(BaseModel):
    message: str
    model: str = "gemini-2.5-flash"

@app.get("/")
def home():
    return FileResponse("index.html")

@app.get("/history")
def get_history():
    rows = conn.execute("SELECT role, content FROM history ORDER BY id ASC").fetchall()
    return [{"role": r[0], "content": r[1]} for r in rows]

@app.post("/clear")
def clear_history():
    conn.execute("DELETE FROM history")
    conn.commit()
    return {"status": "cleared"}

@app.post("/chat")
async def chat(req: ChatReq):
    conn.execute("INSERT INTO history (role, content) VALUES (?, ?)", ("user", req.message))
    conn.commit()

    rows = conn.execute("SELECT role, content FROM history ORDER BY id DESC LIMIT 12").fetchall()
    recent = list(reversed(rows))

    async with httpx.AsyncClient() as client:
        if req.model.startswith("gemini"):
            if not GEMINI_API_KEY:
                raise HTTPException(status_code=500, detail="Render-এ GEMINI_API_KEY সেট করা নেই।")
            
            contents = []
            for r in recent:
                role = "user" if r[0] == "user" else "model"
                contents.append({"role": role, "parts": [{"text": r[1]}]})

            url = f"https://generativelanguage.googleapis.com/v1beta/models/{req.model}:generateContent?key={GEMINI_API_KEY}"
            res = await client.post(
                url,
                json={
                    "systemInstruction": {"parts": [{"text": "তুমি ULTRON, গম্ভীর, বুদ্ধিমান ও দক্ষ AI সিস্টেম। সংক্ষেপে ও স্পষ্টভাবে বাংলায় উত্তর দাও।"}]},
                    "contents": contents
                },
                timeout=30.0
            )
            data = res.json()
            if res.status_code != 200:
                raise HTTPException(status_code=res.status_code, detail=data.get("error", {}).get("message", "Gemini API Error"))
            reply = data["candidates"][0]["content"]["parts"][0]["text"]
        else:
            if not GROQ_API_KEY:
                raise HTTPException(status_code=500, detail="Render-এ GROQ_API_KEY সেট করা নেই।")
            
            messages = [{"role": "system", "content": "তুমি ULTRON, গম্ভীর, বুদ্ধিমান ও দক্ষ AI সিস্টেম। সংক্ষেপে ও স্পষ্টভাবে বাংলায় উত্তর দাও।"}]
            for r in recent:
                messages.append({"role": r[0], "content": r[1]})

            res = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
                json={"model": req.model, "messages": messages},
                timeout=30.0
            )
            data = res.json()
            if res.status_code != 200:
                raise HTTPException(status_code=res.status_code, detail=data.get("error", {}).get("message", "Groq API Error"))
            reply = data["choices"][0]["message"]["content"]

    conn.execute("INSERT INTO history (role, content) VALUES (?, ?)", ("assistant", reply))
    conn.commit()
    return {"reply": reply}
