# -*- coding: utf-8 -*-
"""----------------------------------------------------
Author: LEGIONYK
Project->file: Model_inference -> server
IDE: PyCharm
Creation time: 2026/10/21 19:45
----------------------------------------------------"""
from fastapi import FastAPI
from pydantic import BaseModel
from engine import Engine

# 这里先用 Qwen 最小的模型测速。跑通后，把你的路径填在这里即可，比如 "E:/models/llama-7b"
MODEL_PATH = "Qwen/Qwen2.5-0.5B-Instruct"

app = FastAPI(title="模型推理服务")

print("正在初始化服务，请稍候...")
engine = Engine(MODEL_PATH)

class Req(BaseModel):
    prompt: str
    max_new_tokens: int = 100

@app.post("/infer")
def infer(req: Req):
    result = engine.infer(req.prompt, req.max_new_tokens)
    return {"result": result}