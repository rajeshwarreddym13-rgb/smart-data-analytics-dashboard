
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import plotly.express as px
from openai import OpenAI

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

df = None
client = OpenAI()

@app.post("/upload/")
async def upload(file: UploadFile = File(...)):
    global df
    df = pd.read_csv(file.file)
    return {"columns": list(df.columns)}

@app.get("/summary/")
def summary():
    return df.describe().to_dict()

@app.get("/chart/")
def chart(x: str, y: str):
    fig = px.bar(df, x=x, y=y)
    return fig.to_json()

@app.get("/insights/")
def insights():
    summary = df.describe().to_string()
    prompt = f"Analyze this dataset and give 3 key insights:\n{summary}"
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return {"insights": response.choices[0].message.content}
