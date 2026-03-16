from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Comment(BaseModel):
    text: str
    lang: str

@app.post("/analyze")
def analyze(comment: Comment):

    if "bitch" in comment.text.lower():
        return {"prediction": "toxic"}

    return {"prediction": "non-toxic"}