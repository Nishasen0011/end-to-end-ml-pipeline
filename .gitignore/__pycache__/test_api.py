import requests

url = "http://127.0.0.1:5000/predict"
data = {"input": [120, 0.15, 5, 132, 60]}

response = requests.post(url, json=data)
print(response.json())
