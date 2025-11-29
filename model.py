from huggingface_hub import InferenceClient
from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate
import os
import json
import re


# ---------------------------
# HF Client
# ---------------------------
client = InferenceClient(
    api_key=os.getenv("HF_API_KEY")
)


# ---------------------------
# Models
# ---------------------------
LLAMA3_MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
GRANITE_MODEL_ID = "google/gemma-2-2b-it"
MIXTRAL_MODEL_ID = "mistralai/Mixtral-8x7B-Instruct-v0.1"


# ---------------------------
# Output Schema
# ---------------------------
class AIResponse(BaseModel):
    summary: str
    sentiment: int
    response: str


# ---------------------------
# Prompt Template (common)
# ---------------------------
TEMPLATE = PromptTemplate(
    template="""
SYSTEM:
{system_prompt}

You must reply ONLY in valid JSON format:

{{
  "summary": "...",
  "sentiment": 0-100 integer,
  "response": "..."
}}

USER:
{user_prompt}
""",
    input_variables=["system_prompt", "user_prompt"]
)


# ---------------------------
# HF Call
# ---------------------------
def call_hf(model_id, prompt):
    result = client.chat_completion(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300
    )
    # Return content safely
    msg = result.choices[0].message
    return msg["content"] if isinstance(msg, dict) else msg.content


# ---------------------------
# Extract JSON safely
# ---------------------------
def extract_json(text):
    # Try code block JSON
    m = re.search(r'\{.*\}', text, re.DOTALL)
    if not m:
        raise ValueError("No JSON found in model output")
    return json.loads(m.group(0))


# ---------------------------
# Universal call function
# ---------------------------
def generate(model_id, system_prompt, user_prompt):
    final_prompt = TEMPLATE.format(system_prompt=system_prompt, user_prompt=user_prompt)
    raw_output = call_hf(model_id, final_prompt)
    json_data = extract_json(raw_output)
    return AIResponse(**json_data)


# ---------------------------
# Final exposed functions
# ---------------------------
def llama3_response(system_prompt, user_prompt):
    return generate(LLAMA3_MODEL_ID, system_prompt, user_prompt)

def granite_response(system_prompt, user_prompt):
    return generate(GRANITE_MODEL_ID, system_prompt, user_prompt)

def mixtral_response(system_prompt, user_prompt):
    return generate(MIXTRAL_MODEL_ID, system_prompt, user_prompt)
