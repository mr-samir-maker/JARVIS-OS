import os
import sqlite3
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

conn = sqlite3.connect("ultron.db", check_same_thread=False)
conn.execute("CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT, content TEXT)")
conn.commit()

class ChatReq(BaseModel):
    message: str

@app.get("/")
def home():
    return FileResponse("index.html")

@app.get("/history")
def get_history():
    rows = conn.execute("SELECT role, content FROM history ORDER BY id ASC").fetchall()
    return [{"role": r[0], "content": r[1]} for r in rows]

@app.post("/chat")
async def chat(req: ChatReq):
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="Server GROQ_API_KEY missing")
    
    conn.execute("INSERT INTO history (role, content) VALUES (?, ?)", ("user", req.message))
    conn.commit()

    rows = conn.execute("SELECT role, content FROM history ORDER BY id DESC LIMIT 10").fetchall()
    messages = [{"role": "system", "content": "তুমি ULTRON, গম্ভীর ও বুদ্ধিমান AI।"}]
    for r in reversed(rows):
        messages.append({"role": r[0], "content": r[1]})

    async with httpx.AsyncClient() as client:
        res = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
            json={"model": GROQ_MODEL, "messages": messages},
            timeout=30.0
        )
        data = res.json()
        if res.status_code != 200:
            raise HTTPException(status_code=res.status_code, detail=data.get("error", {}).get("message", "Groq Error"))
        
        reply = data["choices"][0]["message"]["content"]
        conn.execute("INSERT INTO history (role, content) VALUES (?, ?)", ("assistant", reply))
        conn.commit()
        return {"reply": reply}
      
