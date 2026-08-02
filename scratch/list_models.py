import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv(".env")
key = os.environ.get("GEMINI_API_KEY")
print("Using key:", key[:10] + "..." if key else "None")

genai.configure(api_key=key)

try:
    print("Available embedding models:")
    models = genai.list_models()
    found = False
    for m in models:
        # Check if the model supports embedding
        if 'embedContent' in m.supported_generation_methods:
            print(f"- {m.name} (methods: {m.supported_generation_methods})")
            found = True
    if not found:
        print("No models supporting 'embedContent' were found in ListModels.")
except Exception as e:
    print("Error listing models:", e)
