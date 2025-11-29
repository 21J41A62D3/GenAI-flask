# from huggingface_hub import InferenceClient
# import os

# # Set your HuggingFace API Key
# client = InferenceClient(
#     api_key=os.getenv("HF_API_KEY")
# )

# # Llama 3 model from HuggingFace
# LLAMA_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
# MIXTRAL_MODEL = "mistralai/Mixtral-8x7B-Instruct-v0.1"
# GRANITE_MODEL = "google/gemma-2-2b-it"     # best alternative to IBM Granite


# def llama3_response(system_prompt, user_prompt):
#     combined_prompt = f"[SYSTEM]: {system_prompt}\n[USER]: {user_prompt}"

#     response = client.chat_completion(
#         model=LLAMA_MODEL,
#         messages=[{"role": "user", "content": combined_prompt}],
#         max_tokens=200
#     )

#     return response.choices[0].message


# def granite_response(system_prompt, user_prompt):
#     combined_prompt = f"[SYSTEM]: {system_prompt}\n[USER]: {user_prompt}"

#     response = client.chat_completion(
#         model=GRANITE_MODEL,
#         messages=[{"role": "user", "content": combined_prompt}],
#         max_tokens=200
#     )

#     return response.choices[0].message


# def mixtral_response(system_prompt, user_prompt):
#     combined_prompt = f"[SYSTEM]: {system_prompt}\n[USER]: {user_prompt}"

#     response = client.chat_completion(
#         model=MIXTRAL_MODEL,
#         messages=[{"role": "user", "content": combined_prompt}],
#         max_tokens=200
#     )

#     return response.choices[0].message



from model import llama3_response, granite_response, mixtral_response

def call_all_models(system_prompt, user_prompt):
    llama_result = llama3_response(system_prompt, user_prompt)
    granite_result = granite_response(system_prompt, user_prompt)
    mixtral_result = mixtral_response(system_prompt, user_prompt)

    print("\n===== Llama3 Response =====\n")
    print(llama_result.content)

    print("\n===== Granite (Gemma) Response =====\n")
    print(granite_result.content)

    print("\n===== Mixtral Response =====\n")
    print(mixtral_result.content)

# Run test
call_all_models(
    "You are a helpful assistant who provides concise and accurate answers.",
    "What is the capital of Canada? Tell me a cool fact about it also."
)
