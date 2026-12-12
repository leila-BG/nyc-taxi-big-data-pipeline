"""Télécharge les données de l'atelier dans data/."""
import os, urllib.request
os.makedirs("data", exist_ok=True)
FILES = {
    "data/yellow_tripdata_2025-01.parquet": "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet",
    "data/taxi_zone_lookup.csv": "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv",
}
for path, url in FILES.items():
    if not os.path.exists(path):
        print("Téléchargement", path)
        urllib.request.urlretrieve(url, path)
print("OK")
