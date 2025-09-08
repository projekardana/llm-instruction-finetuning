# src/inference_example.py

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_path = "./fine_tuned_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")

user_prompt = "How do I reset my password in the mobile banking app?"
input_text = f"<|user|>\n{user_prompt}\n<|assistant|>\n"

inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=200,
    do_sample=True,
    top_p=0.9,
    temperature=0.7
)

generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
instruction_output = generated_text.split("<|assistant|>")[-1].strip()

print("Generated Instructions:")
print(instruction_output)
