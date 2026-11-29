# -*- coding: utf-8 -*-
"""----------------------------------------------------
Author: LEGIONYK
Project->file: Model_inference -> engine
IDE: PyCharm
Creation time: 2026/10/21 19:45
----------------------------------------------------"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class Engine:
    def __init__(self, model_path):
        print(f"正在加载模型: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        # float16 半精度 + device_map 自动分配，完美压榨你的 6GB 显存
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto"
        ).eval()
        print(f"模型加载完毕，运行设备: {self.model.device}")

    @torch.inference_mode()
    def infer(self, prompt, max_new_tokens=100):
        # 适配对话模型 (Qwen) 的格式
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        # 转成 tensor 并推到 GPU
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        # 生成
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.eos_token_id
        )

        # 截取掉输入的 prompt，只提取模型生成的新内容
        generated_ids = outputs[0][inputs.input_ids.shape[1]:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True)