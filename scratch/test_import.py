try:
    import langchain
    print("langchain ok")
except Exception as e:
    print("langchain error:", e)

try:
    import langchain_community
    print("langchain_community ok")
except Exception as e:
    print("langchain_community error:", e)

try:
    import chromadb
    print("chromadb ok")
except Exception as e:
    print("chromadb error:", e)

try:
    import litellm
    print("litellm ok")
except Exception as e:
    print("litellm error:", e)

try:
    import langchain_google_genai
    print("langchain_google_genai ok")
except Exception as e:
    print("langchain_google_genai error:", e)
