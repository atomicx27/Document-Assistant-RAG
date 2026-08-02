import requests

url = "https://api.groq.com/openai/v1/models"
headers = {"Authorization": "Bearer YOUR_GROQ_API_KEY"}

try:
    response = requests.get(url, headers=headers)
    data = response.json()
    print("Groq Models:")
    for m in data.get("data", []):
        print(f"- {m.get('id')}")
except Exception as e:
    print("Error querying Groq:", e)
