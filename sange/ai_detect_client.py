import requests

url = "http://127.0.0.1:5000/ai/detect"

with open("test.png", "rb") as f:
    files = {"file": f}
    data = {"ext": "jpg",'confidence': 0.5}
    response = requests.post(url, files=files, data=data)

print(response.json())