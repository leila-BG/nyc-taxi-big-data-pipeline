# Atelier PySpark — NYC Yellow Taxi (janvier 2025)

Contenu :
- `atelier_pyspark_nyc_taxi.ipynb` : notebook complet (énoncés + solutions SQL et API DataFrame)
- `atelier_pyspark_nyc_taxi.py` : même contenu en script (cellules `# %%`)
- `download_data.py` : télécharge le Parquet et le CSV des zones dans `data/`
- `docs/` : dictionnaire de données, énoncé et corrigé (PDF)

Utilisation :
```
pip install pyspark==4.0.1 jupyter     # Java 21 requis
python download_data.py
jupyter notebook atelier_pyspark_nyc_taxi.ipynb
```
Si le téléchargement automatique échoue, placez manuellement `yellow_tripdata_2025-01.parquet`
et `taxi_zone_lookup.csv` (source : NYC TLC Trip Record Data) dans `data/`.
# nyc-taxi-big-data-pipeline
