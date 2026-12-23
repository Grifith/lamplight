from openai import OpenAI
import os
from utils import read_databricks_config, get_llm_model_name, get_env_variable

# Read configuration from environment variables
profile = get_env_variable("DATABRICKS_PROFILE", default="DEFAULT")
workspace_url, databricks_token = read_databricks_config(profile)
model_name = get_llm_model_name()

client = OpenAI(
  api_key=databricks_token,
  base_url=f"{workspace_url}/serving-endpoints"
)

chat_completion = client.chat.completions.create(
  messages=[
  {
    "role": "system",
    "content": "You are an AI assistant"
  },
  {
    "role": "user",
    "content": "Tell me about Large Language Models"
  }
  ],
  model=model_name,
  max_tokens=256
)

print(chat_completion.choices[0].message.content)