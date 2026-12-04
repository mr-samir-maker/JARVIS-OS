import os
import sqlite3
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

conn = sqlite3.connect("jarvis_os.db", check_same_thread=False)
conn.execute("""
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")
conn.execute("""
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    role TEXT,
    content TEXT
)
""")
conn.commit()

class ChatReq(BaseModel):
    session_id: str
    message: str
    model: str = "gemini-3.5-flash-lite"

@app.get("/", response_class=HTMLResponse)
def home():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    html_path = os.path.join(base_dir, "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())

@app.get("/sessions")
def list_sessions():
    rows = conn.execute("SELECT id, title FROM sessions ORDER BY created_at DESC").fetchall()
    return [{"id": r[0], "title": r[1]} for r in rows]

@app.get("/history/{session_id}")
def get_history(session_id: str):
    rows = conn.execute("SELECT role, content FROM messages WHERE session_id = ? ORDER BY id ASC", (session_id,)).fetchall()
    return [{"role": r[0], "content": r[1]} for r in rows]

@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
    conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    conn.commit()
    return {"status": "deleted"}

@app.post("/chat")
async def chat(req: ChatReq):
    exists = conn.execute("SELECT 1 FROM sessions WHERE id = ?", (req.session_id,)).fetchone()
    if not exists:
        title = req.message[:28] + ("..." if len(req.message) > 28 else "")
        conn.execute("INSERT INTO sessions (id, title) VALUES (?, ?)", (req.session_id, title))

    conn.execute("INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)", (req.session_id, "user", req.message))
    conn.commit()

    rows = conn.execute("SELECT role, content FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT 12", (req.session_id,)).fetchall()
    recent = list(reversed(rows))

    sys_prompt = "তুমি JARVIS-OS, সামিরের একটি অত্যন্ত বুদ্ধিমান, দ্রুত ও বিশ্বস্ত ব্যক্তিগত সাইবারনেটিক AI সিস্টেম। সামিরকে সংক্ষেপে, স্পষ্ট ও আত্মবিশ্বাসের সাথে বাংলায় বা ইংরেজিতে উত্তর দাও।"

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
                json={"systemInstruction": {"parts": [{"text": sys_prompt}]}, "contents": contents},
                timeout=30.0
            )
            data = res.json()
            if res.status_code != 200:
                raise HTTPException(status_code=res.status_code, detail=data.get("error", {}).get("message", "Gemini API Error"))
            reply = data["candidates"][0]["content"]["parts"][0]["text"]
        else:
            if not GROQ_API_KEY:
                raise HTTPException(status_code=500, detail="Render-এ GROQ_API_KEY সেট করা নেই।")
            messages = [{"role": "system", "content": sys_prompt}]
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

    conn.execute("INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)", (req.session_id, "assistant", reply))
    conn.commit()
    return {"reply": reply}
    
