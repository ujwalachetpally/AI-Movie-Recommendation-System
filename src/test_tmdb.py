import requests

url = "https://api.themoviedb.org"

try:
    response = requests.get(
        url,
        timeout=30
    )

    print("STATUS:", response.status_code)
    print("CONNECTION TO TMDB WORKS")

except Exception as e:

    print("CONNECTION FAILED")
    print(type(e).__name__)
    print(e)