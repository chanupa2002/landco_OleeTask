import google.generativeai as genai
genai.configure(api_key="AIzaSyDX5Vs9F231vBZpnvcTG1bLbrAfmiiYPOE")
resp = genai.embed_content(model="models/embedding-001", content="Hello world")
print(resp)
