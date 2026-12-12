# %% [markdown]
# # Atelier PySpark — Requêtes de sélection (NYC Yellow Taxi, janvier 2025)
# Spark SQL **et** API DataFrame. Chaque exercice : énoncé, solution SQL, solution API.
#
# Prérequis : `pip install pyspark==4.0.1`, Java 21, et les fichiers dans `data/`
# (`python download_data.py` les télécharge).

# %% [markdown]
# ## Partie 1 — Mise en place
# ### Exercice 1.1 — SparkSession et lecture des données

# %%
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

spark = (SparkSession.builder
         .appName("Atelier-Requetes-PySpark")
         .master("local[*]")
         .config("spark.driver.memory", "4g")
         .config("spark.sql.shuffle.partitions", "8")
         .config("spark.ui.showConsoleProgress", "false")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

taxi  = spark.read.parquet("data/yellow_tripdata_2025-01.parquet")
zones = spark.read.csv("data/taxi_zone_lookup.csv", header=True, inferSchema=True)
print("Spark", spark.version, "| courses :", taxi.count(), "| zones :", zones.count())

# %% [markdown]
# ### Exercice 1.2 — Vues temporaires et schéma

# %%
taxi.createOrReplaceTempView("taxi")
zones.createOrReplaceTempView("zones")

# SQL
spark.sql("DESCRIBE taxi").show(25, truncate=False)

# API DataFrame
zones.printSchema()

# %% [markdown]
# ## Partie 2 — Projection, tri, DISTINCT, LIMIT
# ### Exercice 2.1 — Sélectionner des colonnes
# 5 premières courses : date-heure de prise en charge, zone de départ, zone d'arrivée, distance, montant total.

# %%
# SQL
spark.sql('''
    SELECT tpep_pickup_datetime, PULocationID, DOLocationID, trip_distance, total_amount
    FROM taxi
    LIMIT 5
''').show()

# API DataFrame
taxi.select("tpep_pickup_datetime", "PULocationID", "DOLocationID",
            "trip_distance", "total_amount").show(5)

# %% [markdown]
# ### Exercice 2.2 — Alias et colonnes calculées
# `depart`, `distance_km` (1 mile = 1,609 km, 2 décimales), `tarif`, `pourboire`, `total_hors_pourboire`.

# %%
# SQL
spark.sql('''
    SELECT tpep_pickup_datetime                 AS depart,
           ROUND(trip_distance * 1.609, 2)      AS distance_km,
           fare_amount                          AS tarif,
           tip_amount                           AS pourboire,
           total_amount - tip_amount            AS total_hors_pourboire
    FROM taxi
    LIMIT 5
''').show()

# API DataFrame
taxi.select(
    F.col("tpep_pickup_datetime").alias("depart"),
    F.round(F.col("trip_distance") * 1.609, 2).alias("distance_km"),
    F.col("fare_amount").alias("tarif"),
    F.col("tip_amount").alias("pourboire"),
    (F.col("total_amount") - F.col("tip_amount")).alias("total_hors_pourboire"),
).show(5)

# %% [markdown]
# ### Exercice 2.3 — Valeurs distinctes
# 1. Valeurs distinctes de `payment_type` (triées) ; 2. nombre de couples distincts (`VendorID`, `RatecodeID`).

# %%
# SQL
spark.sql("SELECT DISTINCT payment_type FROM taxi ORDER BY payment_type").show()
spark.sql('''
    SELECT COUNT(*) AS nb_couples
    FROM (SELECT DISTINCT VendorID, RatecodeID FROM taxi)
''').show()

# API DataFrame
taxi.select("payment_type").distinct().orderBy("payment_type").show()
print("nb_couples =", taxi.select("VendorID", "RatecodeID").distinct().count())

# %% [markdown]
# ### Exercice 2.4 — Trier
# 10 courses les plus chères (`total_amount` décroissant, puis distance croissante), moins de 1 000 $.

# %%
# SQL
spark.sql('''
    SELECT tpep_pickup_datetime, PULocationID, DOLocationID, trip_distance, total_amount
    FROM taxi
    WHERE total_amount < 1000
    ORDER BY total_amount DESC, trip_distance ASC
    LIMIT 10
''').show()

# API DataFrame
(taxi.filter(F.col("total_amount") < 1000)
     .select("tpep_pickup_datetime", "PULocationID", "DOLocationID", "trip_distance", "total_amount")
     .orderBy(F.col("total_amount").desc(), F.col("trip_distance").asc())
     .show(10))

# %% [markdown]
# ### Exercice 2.5 — Compter
# Nombre de courses, de `passenger_count` non nuls, de zones de départ distinctes.

# %%
# SQL
spark.sql('''
    SELECT COUNT(*)                      AS nb_courses,
           COUNT(passenger_count)        AS nb_passagers_renseignes,
           COUNT(DISTINCT PULocationID)  AS nb_zones_depart
    FROM taxi
''').show()

# API DataFrame
taxi.agg(
    F.count("*").alias("nb_courses"),
    F.count("passenger_count").alias("nb_passagers_renseignes"),
    F.countDistinct("PULocationID").alias("nb_zones_depart"),
).show()

# %% [markdown]
# ## Partie 3 — Filtrage avec WHERE
# ### Exercice 3.1 — AND / OR
# Courses de plus de 20 miles payées par carte (1) ou en espèces (2).

# %%
# SQL
spark.sql('''
    SELECT COUNT(*) AS nb
    FROM taxi
    WHERE trip_distance > 20 AND (payment_type = 1 OR payment_type = 2)
''').show()

# API DataFrame
n = taxi.filter((F.col("trip_distance") > 20) &
                ((F.col("payment_type") == 1) | (F.col("payment_type") == 2))).count()
print("nb =", n)

# %% [markdown]
# ### Exercice 3.2 — BETWEEN et IN

# %%
# SQL
spark.sql('''
    SELECT passenger_count, fare_amount, RatecodeID, trip_distance
    FROM taxi
    WHERE passenger_count BETWEEN 2 AND 4
      AND fare_amount BETWEEN 50 AND 60
      AND RatecodeID IN (1, 5)
    LIMIT 5
''').show()

# API DataFrame
(taxi.filter(F.col("passenger_count").between(2, 4)
             & F.col("fare_amount").between(50, 60)
             & F.col("RatecodeID").isin(1, 5))
     .select("passenger_count", "fare_amount", "RatecodeID", "trip_distance")
     .show(5))

# %% [markdown]
# ### Exercice 3.3 — IS NULL
# Courses avec `passenger_count` nul, et leur `payment_type`.

# %%
# SQL
spark.sql('''
    SELECT payment_type, COUNT(*) AS nb
    FROM taxi
    WHERE passenger_count IS NULL
    GROUP BY payment_type
''').show()

# API DataFrame
taxi.filter(F.col("passenger_count").isNull()).groupBy("payment_type").count().show()

# %% [markdown]
# Les courses sans passagers sont toutes des courses *Flex Fare* (`payment_type = 0`).
# Attention : `passenger_count = NULL` est toujours faux, il faut `IS NULL`.
#
# ### Exercice 3.4 — LIKE, RLIKE

# %%
# SQL
spark.sql("SELECT * FROM zones WHERE Zone LIKE '%Airport%'").show(truncate=False)
spark.sql("SELECT LocationID, Zone FROM zones WHERE Borough = 'Manhattan' AND Zone LIKE 'Upper%'").show(truncate=False)
spark.sql("SELECT Borough, Zone FROM zones WHERE Zone RLIKE '(North|South)$' LIMIT 8").show(truncate=False)

# API DataFrame
zones.filter(F.col("Zone").contains("Airport")).show(truncate=False)
zones.filter((F.col("Borough") == "Manhattan") & F.col("Zone").startswith("Upper")) \
     .select("LocationID", "Zone").show(truncate=False)
zones.filter(F.col("Zone").rlike("(North|South)$")).select("Borough", "Zone").show(8, truncate=False)

# %% [markdown]
# ### Exercice 3.5 — Dates et heures
# Courses du mardi 14 janvier 2025 entre 8 h et 9 h (intervalle, puis `to_date` + `hour`).

# %%
# SQL — intervalle
spark.sql('''
    SELECT COUNT(*) AS nb
    FROM taxi
    WHERE tpep_pickup_datetime >= TIMESTAMP '2025-01-14 08:00:00'
      AND tpep_pickup_datetime <  TIMESTAMP '2025-01-14 09:00:00'
''').show()

# SQL — fonctions
spark.sql('''
    SELECT COUNT(*) AS nb
    FROM taxi
    WHERE to_date(tpep_pickup_datetime) = DATE '2025-01-14' AND hour(tpep_pickup_datetime) = 8
''').show()

# API DataFrame
n = taxi.filter((F.to_date("tpep_pickup_datetime") == "2025-01-14")
                & (F.hour("tpep_pickup_datetime") == 8)).count()
print("nb =", n)

# %% [markdown]
# La version par intervalle est préférable sur de gros volumes : la colonne n'est pas transformée,
# Spark peut exploiter les statistiques min/max du Parquet.
#
# ### Exercice 3.6 — Négation et données suspectes

# %%
cond = '''total_amount < 0 OR trip_distance = 0
          OR tpep_dropoff_datetime <= tpep_pickup_datetime'''

# SQL
spark.sql(f'''
    SELECT SUM(CASE WHEN {cond} THEN 1 ELSE 0 END)      AS suspectes,
           SUM(CASE WHEN NOT ({cond}) THEN 1 ELSE 0 END) AS saines
    FROM taxi
''').show()

# API DataFrame
c = ((F.col("total_amount") < 0) | (F.col("trip_distance") == 0)
     | (F.col("tpep_dropoff_datetime") <= F.col("tpep_pickup_datetime")))
print("suspectes =", taxi.filter(c).count(), "| saines =", taxi.filter(~c).count())

# %% [markdown]
# ## Partie 4 — Fonctions et expressions
# ### Exercice 4.1 — Date et heure

# %%
# SQL
spark.sql('''
    SELECT tpep_pickup_datetime                                                    AS depart,
           to_date(tpep_pickup_datetime)                                           AS jour,
           year(tpep_pickup_datetime)                                              AS annee,
           dayofmonth(tpep_pickup_datetime)                                        AS jour_mois,
           hour(tpep_pickup_datetime)                                              AS heure,
           date_format(tpep_pickup_datetime, 'EEEE')                               AS nom_jour,
           dayofweek(tpep_pickup_datetime)                                         AS num_jour,
           timestampdiff(MINUTE, tpep_pickup_datetime, tpep_dropoff_datetime)      AS duree_min
    FROM taxi
    LIMIT 5
''').show()

# API DataFrame
taxi.select(
    F.col("tpep_pickup_datetime").alias("depart"),
    F.to_date("tpep_pickup_datetime").alias("jour"),
    F.year("tpep_pickup_datetime").alias("annee"),
    F.dayofmonth("tpep_pickup_datetime").alias("jour_mois"),
    F.hour("tpep_pickup_datetime").alias("heure"),
    F.date_format("tpep_pickup_datetime", "EEEE").alias("nom_jour"),
    F.dayofweek("tpep_pickup_datetime").alias("num_jour"),
    ((F.unix_timestamp("tpep_dropoff_datetime") - F.unix_timestamp("tpep_pickup_datetime")) / 60)
        .cast("int").alias("duree_min"),
).show(5)

# %% [markdown]
# Les noms de jours sont en anglais : `date_format` utilise la locale par défaut de la JVM.
#
# ### Exercice 4.2 — Fonctions numériques

# %%
# SQL
spark.sql('''
    SELECT trip_distance,
           ROUND(trip_distance)  AS arrondi,
           CEIL(trip_distance)   AS plafond,
           FLOOR(trip_distance)  AS plancher,
           ROUND(trip_distance / (timestampdiff(SECOND, tpep_pickup_datetime, tpep_dropoff_datetime) / 3600.0), 1) AS vitesse_mph,
           ROUND(100 * tip_amount / fare_amount, 1) AS pourboire_pct
    FROM taxi
    WHERE trip_distance > 10 AND fare_amount > 0 AND tpep_dropoff_datetime > tpep_pickup_datetime
    LIMIT 5
''').show()

# API DataFrame
duree_h = (F.unix_timestamp("tpep_dropoff_datetime") - F.unix_timestamp("tpep_pickup_datetime")) / 3600
(taxi.filter((F.col("trip_distance") > 10) & (F.col("fare_amount") > 0)
             & (F.col("tpep_dropoff_datetime") > F.col("tpep_pickup_datetime")))
     .select("trip_distance",
             F.round("trip_distance").alias("arrondi"),
             F.ceil("trip_distance").alias("plafond"),
             F.floor("trip_distance").alias("plancher"),
             F.round(F.col("trip_distance") / duree_h, 1).alias("vitesse_mph"),
             F.round(100 * F.col("tip_amount") / F.col("fare_amount"), 1).alias("pourboire_pct"))
     .show(5))

# %% [markdown]
# ### Exercice 4.3 — Chaînes de caractères

# %%
# SQL
spark.sql('''
    SELECT Zone,
           upper(Zone)                         AS majuscules,
           length(Zone)                        AS longueur,
           substring(Zone, 1, 5)               AS debut,
           regexp_replace(Zone, '/', ' - ')    AS sans_slash,
           split(Zone, ' ')[0]                 AS premier_mot,
           concat(Zone, ' (', Borough, ')')    AS libelle
    FROM zones
    WHERE Borough = 'Brooklyn'
    LIMIT 6
''').show(truncate=False)

# API DataFrame
(zones.filter(F.col("Borough") == "Brooklyn")
      .select("Zone",
              F.upper("Zone").alias("majuscules"),
              F.length("Zone").alias("longueur"),
              F.substring("Zone", 1, 5).alias("debut"),
              F.regexp_replace("Zone", "/", " - ").alias("sans_slash"),
              F.split("Zone", " ")[0].alias("premier_mot"),
              F.concat("Zone", F.lit(" ("), "Borough", F.lit(")")).alias("libelle"))
      .show(6, truncate=False))

# %% [markdown]
# ### Exercice 4.4 — CASE WHEN
# Catégories de distance : Très courte (< 1), Courte (1–3), Moyenne (3–10), Longue (≥ 10), avec 0 < distance ≤ 100.

# %%
# SQL
spark.sql('''
    SELECT CASE WHEN trip_distance < 1  THEN '1. Très courte'
                WHEN trip_distance < 3  THEN '2. Courte'
                WHEN trip_distance < 10 THEN '3. Moyenne'
                ELSE '4. Longue' END AS categorie,
           COUNT(*) AS nb
    FROM taxi
    WHERE trip_distance > 0 AND trip_distance <= 100
    GROUP BY 1
    ORDER BY 1
''').show()

# API DataFrame
categorie = (F.when(F.col("trip_distance") < 1, "1. Très courte")
              .when(F.col("trip_distance") < 3, "2. Courte")
              .when(F.col("trip_distance") < 10, "3. Moyenne")
              .otherwise("4. Longue"))
(taxi.filter((F.col("trip_distance") > 0) & (F.col("trip_distance") <= 100))
     .groupBy(categorie.alias("categorie")).count()
     .orderBy("categorie").show())

# %% [markdown]
# ### Exercice 4.5 — Remplacer les NULL (COALESCE / fillna)

# %%
# SQL
spark.sql('''
    SELECT payment_type,
           COALESCE(passenger_count, 1)      AS passagers,
           COALESCE(Airport_fee, 0)          AS frais_aeroport,
           COALESCE(store_and_fwd_flag, '?') AS flag
    FROM taxi
    WHERE payment_type = 0
    LIMIT 5
''').show()

# API DataFrame
(taxi.filter(F.col("payment_type") == 0)
     .fillna({"passenger_count": 1, "Airport_fee": 0, "store_and_fwd_flag": "?"})
     .select("payment_type", "passenger_count", "Airport_fee", "store_and_fwd_flag")
     .show(5))

# %% [markdown]
# ### Exercice 4.6 — CAST

# %%
# SQL
spark.sql('''
    SELECT CAST(trip_distance AS INT)                        AS distance_entiere,
           concat(CAST(total_amount AS STRING), ' USD')      AS total_texte,
           CAST(tpep_pickup_datetime AS DATE)                AS jour,
           CAST(VendorID AS STRING)                          AS vendor_txt
    FROM taxi
    LIMIT 5
''').show()

# API DataFrame
taxi.select(
    F.col("trip_distance").cast("int").alias("distance_entiere"),
    F.concat(F.col("total_amount").cast("string"), F.lit(" USD")).alias("total_texte"),
    F.col("tpep_pickup_datetime").cast("date").alias("jour"),
    F.col("VendorID").cast("string").alias("vendor_txt"),
).show(5)

# %% [markdown]
# ## Partie 5 — Agrégations
# ### Exercice 5.1 — Agrégats globaux (courses valides)

# %%
# SQL
spark.sql('''
    SELECT COUNT(*)                                AS nb,
           CAST(ROUND(SUM(total_amount)) AS BIGINT) AS ca_total,
           ROUND(AVG(total_amount), 2)             AS moyenne,
           MIN(total_amount)                       AS mini,
           MAX(total_amount)                       AS maxi,
           ROUND(STDDEV(total_amount), 2)          AS ecart_type
    FROM taxi
    WHERE total_amount > 0 AND trip_distance > 0 AND trip_distance <= 100
''').show()

# API DataFrame
(taxi.filter((F.col("total_amount") > 0) & (F.col("trip_distance") > 0) & (F.col("trip_distance") <= 100))
     .agg(F.count("*").alias("nb"),
          F.round(F.sum("total_amount")).cast("bigint").alias("ca_total"),
          F.round(F.avg("total_amount"), 2).alias("moyenne"),
          F.min("total_amount").alias("mini"),
          F.max("total_amount").alias("maxi"),
          F.round(F.stddev("total_amount"), 2).alias("ecart_type"))
     .show())

# %% [markdown]
# ### Exercice 5.2 — GROUP BY sur une colonne

# %%
# SQL
spark.sql('''
    SELECT payment_type,
           CASE payment_type WHEN 0 THEN 'Flex Fare' WHEN 1 THEN 'Carte' WHEN 2 THEN 'Espèces'
                             WHEN 3 THEN 'Gratuit'   WHEN 4 THEN 'Litige' ELSE 'Inconnu' END AS mode,
           COUNT(*)                     AS nb,
           ROUND(AVG(total_amount), 2)  AS montant_moyen,
           ROUND(AVG(tip_amount), 2)    AS pourboire_moyen
    FROM taxi
    GROUP BY payment_type
    ORDER BY nb DESC
''').show()

# API DataFrame
libelle = (F.when(F.col("payment_type") == 0, "Flex Fare").when(F.col("payment_type") == 1, "Carte")
            .when(F.col("payment_type") == 2, "Espèces").when(F.col("payment_type") == 3, "Gratuit")
            .when(F.col("payment_type") == 4, "Litige").otherwise("Inconnu"))
(taxi.groupBy("payment_type")
     .agg(F.first(libelle).alias("mode"),
          F.count("*").alias("nb"),
          F.round(F.avg("total_amount"), 2).alias("montant_moyen"),
          F.round(F.avg("tip_amount"), 2).alias("pourboire_moyen"))
     .orderBy(F.desc("nb")).show())

# %% [markdown]
# Le pourboire moyen en espèces vaut 0 : le taximètre n'enregistre que les pourboires par carte.
#
# ### Exercice 5.3 — GROUP BY multi-colonnes

# %%
# SQL
spark.sql('''
    SELECT dayofmonth(tpep_pickup_datetime) AS jour, VendorID, COUNT(*) AS nb
    FROM taxi
    WHERE tpep_pickup_datetime >= TIMESTAMP '2025-01-01 00:00:00'
      AND tpep_pickup_datetime <  TIMESTAMP '2025-01-08 00:00:00'
      AND VendorID IN (1, 2)
    GROUP BY jour, VendorID
    ORDER BY jour, VendorID
''').show(14)

# API DataFrame
(taxi.filter((F.col("tpep_pickup_datetime") >= "2025-01-01") & (F.col("tpep_pickup_datetime") < "2025-01-08")
             & F.col("VendorID").isin(1, 2))
     .groupBy(F.dayofmonth("tpep_pickup_datetime").alias("jour"), "VendorID").count()
     .orderBy("jour", "VendorID").show(14))

# %% [markdown]
# ### Exercice 5.4 — HAVING

# %%
# SQL
spark.sql('''
    SELECT PULocationID, COUNT(*) AS nb, ROUND(AVG(trip_distance), 2) AS dist_moy
    FROM taxi
    GROUP BY PULocationID
    HAVING COUNT(*) > 100000
    ORDER BY nb DESC
''').show()

# API DataFrame
(taxi.groupBy("PULocationID")
     .agg(F.count("*").alias("nb"), F.round(F.avg("trip_distance"), 2).alias("dist_moy"))
     .filter(F.col("nb") > 100000)
     .orderBy(F.desc("nb")).show())

# %% [markdown]
# ### Exercice 5.5 — Agrégats conditionnels

# %%
# SQL
spark.sql('''
    SELECT hour(tpep_pickup_datetime)                                    AS heure,
           COUNT(*)                                                      AS nb,
           SUM(CASE WHEN payment_type = 1 THEN 1 ELSE 0 END)             AS nb_carte,
           count_if(payment_type = 2)                                    AS nb_especes,
           ROUND(100 * count_if(payment_type = 1) / COUNT(*), 1)         AS pct_carte
    FROM taxi
    GROUP BY heure
    ORDER BY heure
''').show(24)

# API DataFrame
(taxi.groupBy(F.hour("tpep_pickup_datetime").alias("heure"))
     .agg(F.count("*").alias("nb"),
          F.sum(F.when(F.col("payment_type") == 1, 1).otherwise(0)).alias("nb_carte"),
          F.count_if(F.col("payment_type") == 2).alias("nb_especes"),
          F.round(100 * F.count_if(F.col("payment_type") == 1) / F.count("*"), 1).alias("pct_carte"))
     .orderBy("heure").show(24))

# %% [markdown]
# ### Exercice 5.6 — Médiane et percentiles

# %%
# SQL
spark.sql('''
    SELECT ROUND(AVG(trip_distance), 2)                           AS moyenne,
           percentile_approx(trip_distance, 0.5)                  AS mediane,
           percentile_approx(trip_distance, array(0.9, 0.99))     AS p90_p99,
           MAX(trip_distance)                                     AS maximum
    FROM taxi
''').show(truncate=False)

# API DataFrame
taxi.agg(F.round(F.avg("trip_distance"), 2).alias("moyenne"),
         F.percentile_approx("trip_distance", 0.5).alias("mediane"),
         F.percentile_approx("trip_distance", [0.9, 0.99]).alias("p90_p99"),
         F.max("trip_distance").alias("maximum")).show(truncate=False)

# %% [markdown]
# Médiane ≈ 1,7 mile mais moyenne ≈ 5,9 : quelques distances absurdes (jusqu'à 276 423 miles) faussent la moyenne.
#
# ### Exercice 5.7 — PIVOT

# %%
# SQL
spark.sql('''
    SELECT * FROM (
        SELECT passenger_count, payment_type
        FROM taxi
        WHERE passenger_count BETWEEN 1 AND 6
    )
    PIVOT (COUNT(*) FOR payment_type IN (1 AS Carte, 2 AS Especes, 4 AS Litige))
    ORDER BY passenger_count
''').show()

# API DataFrame
(taxi.filter(F.col("passenger_count").between(1, 6))
     .groupBy("passenger_count")
     .pivot("payment_type", [1, 2, 4]).count()
     .withColumnsRenamed({"1": "Carte", "2": "Especes", "4": "Litige"})
     .orderBy("passenger_count").show())

# %% [markdown]
# ## Partie 6 — Jointures
# ### Exercice 6.1 — Jointure interne

# %%
# SQL
spark.sql('''
    SELECT t.tpep_pickup_datetime, t.PULocationID, z.Borough, z.Zone, t.total_amount
    FROM taxi t
    JOIN zones z ON t.PULocationID = z.LocationID
    LIMIT 5
''').show(truncate=False)

# API DataFrame
(taxi.alias("t")
     .join(zones.alias("z"), F.col("t.PULocationID") == F.col("z.LocationID"), "inner")
     .select("t.tpep_pickup_datetime", "t.PULocationID", "z.Borough", "z.Zone", "t.total_amount")
     .show(5, truncate=False))

# %% [markdown]
# ### Exercice 6.2 — Double jointure : top 10 des trajets

# %%
# SQL
spark.sql('''
    SELECT zd.Zone AS depart, za.Zone AS arrivee, COUNT(*) AS nb
    FROM taxi t
    JOIN zones zd ON t.PULocationID = zd.LocationID
    JOIN zones za ON t.DOLocationID = za.LocationID
    GROUP BY zd.Zone, za.Zone
    ORDER BY nb DESC
    LIMIT 10
''').show(truncate=False)

# API DataFrame
zd = zones.select(F.col("LocationID").alias("PULocationID"), F.col("Zone").alias("depart"))
za = zones.select(F.col("LocationID").alias("DOLocationID"), F.col("Zone").alias("arrivee"))
(taxi.join(zd, "PULocationID").join(za, "DOLocationID")
     .groupBy("depart", "arrivee").count().withColumnRenamed("count", "nb")
     .orderBy(F.desc("nb")).show(10, truncate=False))

# %% [markdown]
# ### Exercice 6.3 — LEFT JOIN

# %%
# SQL
spark.sql('''
    SELECT z.Borough, COUNT(t.PULocationID) AS nb_courses
    FROM zones z
    LEFT JOIN taxi t ON t.PULocationID = z.LocationID
    GROUP BY z.Borough
    ORDER BY nb_courses DESC
''').show()

# API DataFrame
(zones.join(taxi, zones.LocationID == taxi.PULocationID, "left")
      .groupBy("Borough").agg(F.count("PULocationID").alias("nb_courses"))
      .orderBy(F.desc("nb_courses")).show())

# %% [markdown]
# ### Exercice 6.4 — Semi-jointure et anti-jointure

# %%
# SQL
spark.sql('''
    SELECT z.LocationID, z.Zone
    FROM zones z LEFT SEMI JOIN taxi t ON t.PULocationID = z.LocationID
    WHERE z.Borough = 'Staten Island'
    ORDER BY z.LocationID
''').show(truncate=False)

spark.sql('''
    SELECT z.LocationID, z.Borough, z.Zone
    FROM zones z LEFT ANTI JOIN taxi t ON t.PULocationID = z.LocationID
    ORDER BY z.LocationID
''').show(truncate=False)

# API DataFrame
(zones.filter(F.col("Borough") == "Staten Island")
      .join(taxi, zones.LocationID == taxi.PULocationID, "left_semi")
      .select("LocationID", "Zone").orderBy("LocationID").show(truncate=False))
(zones.join(taxi, zones.LocationID == taxi.PULocationID, "left_anti")
      .select("LocationID", "Borough", "Zone").orderBy("LocationID").show(truncate=False))

# %% [markdown]
# ### Exercice 6.5 — Auto-jointure : aller / retour

# %%
# SQL
spark.sql('''
    WITH od AS (
        SELECT PULocationID AS a, DOLocationID AS b, COUNT(*) AS nb
        FROM taxi GROUP BY PULocationID, DOLocationID
    )
    SELECT za.Zone AS zone_a, zb.Zone AS zone_b, aller.nb AS nb_aller, retour.nb AS nb_retour
    FROM od aller
    JOIN od retour ON aller.a = retour.b AND aller.b = retour.a
    JOIN zones za  ON aller.a = za.LocationID
    JOIN zones zb  ON aller.b = zb.LocationID
    WHERE aller.a < aller.b AND aller.nb >= 5000
    ORDER BY nb_aller DESC
    LIMIT 8
''').show(truncate=False)

# API DataFrame
od = taxi.groupBy(F.col("PULocationID").alias("a"), F.col("DOLocationID").alias("b")).agg(F.count("*").alias("nb"))
aller, retour = od.alias("aller"), od.alias("retour")
(aller.join(retour, (F.col("aller.a") == F.col("retour.b")) & (F.col("aller.b") == F.col("retour.a")))
      .filter((F.col("aller.a") < F.col("aller.b")) & (F.col("aller.nb") >= 5000))
      .join(zones.alias("za"), F.col("aller.a") == F.col("za.LocationID"))
      .join(zones.alias("zb"), F.col("aller.b") == F.col("zb.LocationID"))
      .select(F.col("za.Zone").alias("zone_a"), F.col("zb.Zone").alias("zone_b"),
              F.col("aller.nb").alias("nb_aller"), F.col("retour.nb").alias("nb_retour"))
      .orderBy(F.desc("nb_aller")).show(8, truncate=False))

# %% [markdown]
# ## Partie 7 — Sous-requêtes et CTE
# ### Exercice 7.1 — Sous-requête scalaire

# %%
# SQL
spark.sql('''
    SELECT ROUND(AVG(total_amount), 2) AS moyenne_generale,
           ROUND(100.0 * count_if(total_amount > (SELECT AVG(total_amount) FROM taxi WHERE total_amount > 0))
                 / COUNT(*), 1) AS pct_au_dessus
    FROM taxi
    WHERE total_amount > 0
''').show()

# API DataFrame : on calcule d'abord la valeur scalaire, puis on l'utilise
positives = taxi.filter(F.col("total_amount") > 0)
moy = positives.agg(F.avg("total_amount")).first()[0]
pct = 100 * positives.filter(F.col("total_amount") > moy).count() / positives.count()
print(f"moyenne_generale = {moy:.2f} | pct_au_dessus = {pct:.1f}")

# %% [markdown]
# ### Exercice 7.2 — Sous-requête avec IN

# %%
# SQL
spark.sql('''
    SELECT CASE WHEN PULocationID IN (SELECT PULocationID FROM taxi
                                      GROUP BY PULocationID ORDER BY COUNT(*) DESC LIMIT 5)
                THEN 'Top 5 zones' ELSE 'Autres zones' END AS groupe,
           COUNT(*) AS nb,
           ROUND(AVG(total_amount), 2) AS montant_moyen
    FROM taxi
    WHERE total_amount > 0
    GROUP BY 1
''').show()

# API DataFrame
top5 = [r.PULocationID for r in taxi.groupBy("PULocationID").count().orderBy(F.desc("count")).limit(5).collect()]
print("Top 5 :", top5)
(taxi.filter(F.col("total_amount") > 0)
     .withColumn("groupe", F.when(F.col("PULocationID").isin(top5), "Top 5 zones").otherwise("Autres zones"))
     .groupBy("groupe").agg(F.count("*").alias("nb"), F.round(F.avg("total_amount"), 2).alias("montant_moyen"))
     .show())

# %% [markdown]
# ### Exercice 7.3 — Sous-requête dans le FROM

# %%
# SQL
spark.sql('''
    SELECT MAX(nb) AS jour_max, MIN(nb) AS jour_min, ROUND(AVG(nb)) AS moyenne_jour
    FROM (
        SELECT to_date(tpep_pickup_datetime) AS jour, COUNT(*) AS nb
        FROM taxi
        WHERE tpep_pickup_datetime >= TIMESTAMP '2025-01-01 00:00:00'
          AND tpep_pickup_datetime <  TIMESTAMP '2025-02-01 00:00:00'
        GROUP BY jour
    ) AS par_jour
''').show()

# API DataFrame
par_jour = (taxi.filter((F.col("tpep_pickup_datetime") >= "2025-01-01") & (F.col("tpep_pickup_datetime") < "2025-02-01"))
                .groupBy(F.to_date("tpep_pickup_datetime").alias("jour")).count())
par_jour.agg(F.max("count").alias("jour_max"), F.min("count").alias("jour_min"),
             F.round(F.avg("count")).alias("moyenne_jour")).show()

# %% [markdown]
# ### Exercice 7.4 — CTE en plusieurs étapes

# %%
# SQL
spark.sql('''
    WITH courses AS (
        SELECT z.Borough, 100 * t.tip_amount / t.fare_amount AS pourboire_pct
        FROM taxi t JOIN zones z ON t.PULocationID = z.LocationID
        WHERE t.payment_type = 1 AND t.fare_amount >= 5
    ),
    stats AS (
        SELECT Borough, COUNT(*) AS nb, ROUND(AVG(pourboire_pct), 1) AS pourboire_moyen_pct
        FROM courses
        GROUP BY Borough
    )
    SELECT * FROM stats WHERE nb >= 100 ORDER BY pourboire_moyen_pct DESC
''').show()

# API DataFrame : chaque CTE devient une variable Python
courses = (taxi.filter((F.col("payment_type") == 1) & (F.col("fare_amount") >= 5))
               .join(zones, taxi.PULocationID == zones.LocationID)
               .select("Borough", (100 * F.col("tip_amount") / F.col("fare_amount")).alias("pourboire_pct")))
stats = courses.groupBy("Borough").agg(F.count("*").alias("nb"),
                                       F.round(F.avg("pourboire_pct"), 1).alias("pourboire_moyen_pct"))
stats.filter(F.col("nb") >= 100).orderBy(F.desc("pourboire_moyen_pct")).show()

# %% [markdown]
# ### Exercice 7.5 — EXISTS

# %%
# SQL
spark.sql('''
    SELECT COUNT(*) AS nb_destinations_depuis_jfk
    FROM zones z
    WHERE EXISTS (SELECT 1 FROM taxi t
                  WHERE t.DOLocationID = z.LocationID AND t.PULocationID = 132)
''').show()

# API DataFrame (EXISTS ≈ semi-jointure)
depuis_jfk = taxi.filter(F.col("PULocationID") == 132)
print("nb_destinations_depuis_jfk =",
      zones.join(depuis_jfk, zones.LocationID == depuis_jfk.DOLocationID, "left_semi").count())

# %% [markdown]
# ## Partie 8 — Fonctions de fenêtre
# ### Exercice 8.1 — ROW_NUMBER : 3 plus longues courses par jour

# %%
# SQL
spark.sql('''
    SELECT jour, rang, trip_distance, total_amount
    FROM (
        SELECT to_date(tpep_pickup_datetime) AS jour, trip_distance, total_amount,
               ROW_NUMBER() OVER (PARTITION BY to_date(tpep_pickup_datetime)
                                  ORDER BY trip_distance DESC) AS rang
        FROM taxi
        WHERE trip_distance <= 100
          AND tpep_pickup_datetime >= TIMESTAMP '2025-01-01 00:00:00'
          AND tpep_pickup_datetime <  TIMESTAMP '2025-01-06 00:00:00'
    )
    WHERE rang <= 3
    ORDER BY jour, rang
''').show(15)

# API DataFrame
w = Window.partitionBy("jour").orderBy(F.desc("trip_distance"))
(taxi.filter((F.col("trip_distance") <= 100) & (F.col("tpep_pickup_datetime") >= "2025-01-01")
             & (F.col("tpep_pickup_datetime") < "2025-01-06"))
     .withColumn("jour", F.to_date("tpep_pickup_datetime"))
     .withColumn("rang", F.row_number().over(w))
     .filter(F.col("rang") <= 3)
     .select("jour", "rang", "trip_distance", "total_amount")
     .orderBy("jour", "rang").show(15))

# %% [markdown]
# ### Exercice 8.2 — RANK et DENSE_RANK

# %%
# SQL
spark.sql('''
    WITH par_zone AS (
        SELECT z.Borough, z.Zone, COUNT(*) AS nb
        FROM taxi t JOIN zones z ON t.PULocationID = z.LocationID
        WHERE z.Borough IN ('Manhattan', 'Brooklyn', 'Queens', 'Bronx')
        GROUP BY z.Borough, z.Zone
    )
    SELECT * FROM (
        SELECT Borough, Zone, nb,
               RANK()       OVER (PARTITION BY Borough ORDER BY nb DESC) AS rang,
               DENSE_RANK() OVER (PARTITION BY Borough ORDER BY nb DESC) AS rang_dense
        FROM par_zone
    )
    WHERE rang <= 3
    ORDER BY Borough, rang
''').show(truncate=False)

# API DataFrame
w = Window.partitionBy("Borough").orderBy(F.desc("nb"))
(taxi.join(zones, taxi.PULocationID == zones.LocationID)
     .filter(F.col("Borough").isin("Manhattan", "Brooklyn", "Queens", "Bronx"))
     .groupBy("Borough", "Zone").agg(F.count("*").alias("nb"))
     .withColumn("rang", F.rank().over(w))
     .withColumn("rang_dense", F.dense_rank().over(w))
     .filter(F.col("rang") <= 3).orderBy("Borough", "rang").show(truncate=False))

# %% [markdown]
# `RANK` laisse des trous après une égalité (1, 1, 3), `DENSE_RANK` n'en laisse pas (1, 1, 2),
# `ROW_NUMBER` numérote sans égalité (1, 2, 3).
#
# ### Exercice 8.3 — LAG et LEAD

# %%
# SQL
spark.sql('''
    WITH par_jour AS (
        SELECT to_date(tpep_pickup_datetime) AS jour, COUNT(*) AS nb
        FROM taxi
        WHERE tpep_pickup_datetime >= TIMESTAMP '2025-01-01 00:00:00'
          AND tpep_pickup_datetime <  TIMESTAMP '2025-02-01 00:00:00'
        GROUP BY jour
    )
    SELECT jour, date_format(jour, 'EEEE') AS nom_jour, nb,
           LAG(nb)  OVER (ORDER BY jour) AS veille,
           LEAD(nb) OVER (ORDER BY jour) AS lendemain,
           ROUND(100.0 * (nb - LAG(nb) OVER (ORDER BY jour)) / LAG(nb) OVER (ORDER BY jour), 1) AS variation_pct
    FROM par_jour
    ORDER BY jour
''').show(10)

# API DataFrame
w = Window.orderBy("jour")
(taxi.filter((F.col("tpep_pickup_datetime") >= "2025-01-01") & (F.col("tpep_pickup_datetime") < "2025-02-01"))
     .groupBy(F.to_date("tpep_pickup_datetime").alias("jour")).agg(F.count("*").alias("nb"))
     .withColumn("nom_jour", F.date_format("jour", "EEEE"))
     .withColumn("veille", F.lag("nb").over(w))
     .withColumn("lendemain", F.lead("nb").over(w))
     .withColumn("variation_pct", F.round(100 * (F.col("nb") - F.col("veille")) / F.col("veille"), 1))
     .orderBy("jour").show(10))

# %% [markdown]
# ### Exercice 8.4 — Cumul et moyenne mobile

# %%
# SQL
spark.sql('''
    WITH ca_jour AS (
        SELECT to_date(tpep_pickup_datetime) AS jour, ROUND(SUM(total_amount)) AS ca
        FROM taxi
        WHERE total_amount > 0
          AND tpep_pickup_datetime >= TIMESTAMP '2025-01-01 00:00:00'
          AND tpep_pickup_datetime <  TIMESTAMP '2025-02-01 00:00:00'
        GROUP BY jour
    )
    SELECT jour, CAST(ca AS BIGINT) AS ca,
           CAST(SUM(ca) OVER (ORDER BY jour ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS BIGINT) AS ca_cumule,
           CAST(AVG(ca) OVER (ORDER BY jour ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS BIGINT)         AS moy_mobile_7j
    FROM ca_jour
    ORDER BY jour
''').show(14)

# API DataFrame
w_cumul  = Window.orderBy("jour").rowsBetween(Window.unboundedPreceding, Window.currentRow)
w_mobile = Window.orderBy("jour").rowsBetween(-6, Window.currentRow)
(taxi.filter((F.col("total_amount") > 0) & (F.col("tpep_pickup_datetime") >= "2025-01-01")
             & (F.col("tpep_pickup_datetime") < "2025-02-01"))
     .groupBy(F.to_date("tpep_pickup_datetime").alias("jour"))
     .agg(F.round(F.sum("total_amount")).alias("ca"))
     .withColumn("ca_cumule", F.sum("ca").over(w_cumul).cast("bigint"))
     .withColumn("moy_mobile_7j", F.avg("ca").over(w_mobile).cast("bigint"))
     .withColumn("ca", F.col("ca").cast("bigint"))
     .orderBy("jour").show(14))

# %% [markdown]
# ### Exercice 8.5 — Part dans le groupe

# %%
# SQL
spark.sql('''
    SELECT z.Borough,
           CASE t.payment_type WHEN 1 THEN 'Carte' ELSE 'Espèces' END AS mode,
           COUNT(*) AS nb,
           ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY z.Borough), 1) AS part_pct
    FROM taxi t JOIN zones z ON t.PULocationID = z.LocationID
    WHERE t.payment_type IN (1, 2) AND z.Borough IN ('Manhattan', 'Brooklyn', 'Queens', 'Bronx')
    GROUP BY z.Borough, mode
    ORDER BY z.Borough, mode
''').show()

# API DataFrame
w = Window.partitionBy("Borough")
(taxi.filter(F.col("payment_type").isin(1, 2))
     .join(zones, taxi.PULocationID == zones.LocationID)
     .filter(F.col("Borough").isin("Manhattan", "Brooklyn", "Queens", "Bronx"))
     .groupBy("Borough", F.when(F.col("payment_type") == 1, "Carte").otherwise("Espèces").alias("mode"))
     .agg(F.count("*").alias("nb"))
     .withColumn("part_pct", F.round(100 * F.col("nb") / F.sum("nb").over(w), 1))
     .orderBy("Borough", "mode").show())

# %% [markdown]
# ### Exercice 8.6 — NTILE : quartiles de distance (15 janvier)

# %%
# SQL
spark.sql('''
    SELECT quartile, COUNT(*) AS nb, MIN(trip_distance) AS dist_min, MAX(trip_distance) AS dist_max,
           ROUND(AVG(fare_amount), 2) AS tarif_moyen
    FROM (
        SELECT trip_distance, fare_amount, NTILE(4) OVER (ORDER BY trip_distance) AS quartile
        FROM taxi
        WHERE to_date(tpep_pickup_datetime) = DATE '2025-01-15'
          AND trip_distance > 0 AND trip_distance <= 100
    )
    GROUP BY quartile
    ORDER BY quartile
''').show()

# API DataFrame
(taxi.filter((F.to_date("tpep_pickup_datetime") == "2025-01-15")
             & (F.col("trip_distance") > 0) & (F.col("trip_distance") <= 100))
     .withColumn("quartile", F.ntile(4).over(Window.orderBy("trip_distance")))
     .groupBy("quartile")
     .agg(F.count("*").alias("nb"), F.min("trip_distance").alias("dist_min"),
          F.max("trip_distance").alias("dist_max"), F.round(F.avg("fare_amount"), 2).alias("tarif_moyen"))
     .orderBy("quartile").show())

# %% [markdown]
# ## Partie 9 — Opérations ensemblistes
# ### Exercice 9.1 — UNION ALL

# %%
# SQL
spark.sql('''
    SELECT 'Départ de JFK'  AS sens, COUNT(*) AS nb FROM taxi WHERE PULocationID = 132
    UNION ALL
    SELECT 'Arrivée à JFK'  AS sens, COUNT(*) AS nb FROM taxi WHERE DOLocationID = 132
''').show()

# API DataFrame
dep = taxi.filter(F.col("PULocationID") == 132).agg(F.count("*").alias("nb")).select(F.lit("Départ de JFK").alias("sens"), "nb")
arr = taxi.filter(F.col("DOLocationID") == 132).agg(F.count("*").alias("nb")).select(F.lit("Arrivée à JFK").alias("sens"), "nb")
dep.unionByName(arr).show()

# %% [markdown]
# `UNION ALL` conserve les doublons, `UNION` les supprime (plus coûteux : tri ou hachage).
#
# ### Exercice 9.2 — INTERSECT

# %%
# SQL
spark.sql('''
    SELECT z.Zone FROM zones z
    WHERE z.LocationID IN (
        (SELECT PULocationID FROM taxi GROUP BY PULocationID ORDER BY COUNT(*) DESC LIMIT 10)
        INTERSECT
        (SELECT DOLocationID FROM taxi GROUP BY DOLocationID ORDER BY COUNT(*) DESC LIMIT 10)
    )
    ORDER BY z.Zone
''').show(truncate=False)

# API DataFrame
top_dep = taxi.groupBy("PULocationID").count().orderBy(F.desc("count")).limit(10).select(F.col("PULocationID").alias("id"))
top_arr = taxi.groupBy("DOLocationID").count().orderBy(F.desc("count")).limit(10).select(F.col("DOLocationID").alias("id"))
communes = top_dep.intersect(top_arr)
zones.join(communes, zones.LocationID == communes.id).select("Zone").orderBy("Zone").show(truncate=False)

# %% [markdown]
# ### Exercice 9.3 — EXCEPT

# %%
# SQL
spark.sql('''
    SELECT 'départ sans arrivée' AS cas, COUNT(*) AS nb_zones FROM (
        SELECT DISTINCT PULocationID FROM taxi
        EXCEPT
        SELECT DISTINCT DOLocationID FROM taxi)
    UNION ALL
    SELECT 'arrivée sans départ', COUNT(*) FROM (
        SELECT DISTINCT DOLocationID FROM taxi
        EXCEPT
        SELECT DISTINCT PULocationID FROM taxi)
''').show()

spark.sql('''
    SELECT z.LocationID, z.Borough, z.Zone FROM zones z
    WHERE z.LocationID IN (SELECT DOLocationID FROM taxi EXCEPT SELECT PULocationID FROM taxi)
    ORDER BY z.LocationID
''').show(truncate=False)

# API DataFrame
dep = taxi.select(F.col("PULocationID").alias("id")).distinct()
arr = taxi.select(F.col("DOLocationID").alias("id")).distinct()
print("départ sans arrivée :", dep.subtract(arr).count(), "| arrivée sans départ :", arr.subtract(dep).count())

# %% [markdown]
# ## Partie 10 — Défis de synthèse
# ### Défi 1 — Heure de pointe par jour de la semaine

# %%
# SQL
spark.sql('''
    WITH par_heure AS (
        SELECT weekday(tpep_pickup_datetime)                          AS num_jour,   -- 0 = lundi
               date_format(tpep_pickup_datetime, 'EEEE')              AS nom_jour,
               hour(tpep_pickup_datetime)                             AS heure,
               COUNT(*) / COUNT(DISTINCT to_date(tpep_pickup_datetime)) AS courses_par_jour
        FROM taxi
        WHERE tpep_pickup_datetime >= TIMESTAMP '2025-01-01 00:00:00'
          AND tpep_pickup_datetime <  TIMESTAMP '2025-02-01 00:00:00'
        GROUP BY 1, 2, 3
    )
    SELECT nom_jour, heure AS heure_de_pointe, CAST(ROUND(courses_par_jour) AS INT) AS courses_par_jour
    FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY num_jour ORDER BY courses_par_jour DESC) AS rn
          FROM par_heure)
    WHERE rn = 1
    ORDER BY num_jour
''').show()

# API DataFrame
w = Window.partitionBy("num_jour").orderBy(F.desc("courses_par_jour"))
(taxi.filter((F.col("tpep_pickup_datetime") >= "2025-01-01") & (F.col("tpep_pickup_datetime") < "2025-02-01"))
     .groupBy(F.weekday("tpep_pickup_datetime").alias("num_jour"),
              F.date_format("tpep_pickup_datetime", "EEEE").alias("nom_jour"),
              F.hour("tpep_pickup_datetime").alias("heure"))
     .agg((F.count("*") / F.countDistinct(F.to_date("tpep_pickup_datetime"))).alias("courses_par_jour"))
     .withColumn("rn", F.row_number().over(w)).filter("rn = 1")
     .select("nom_jour", F.col("heure").alias("heure_de_pointe"),
             F.round("courses_par_jour").cast("int").alias("courses_par_jour"))
     .orderBy("num_jour").show())

# %% [markdown]
# ### Défi 2 — Les aéroports

# %%
# SQL
spark.sql('''
    SELECT z.Zone AS aeroport,
           COUNT(*)                                                                                   AS nb,
           ROUND(AVG(t.trip_distance), 1)                                                             AS dist_moy,
           ROUND(AVG(timestampdiff(SECOND, t.tpep_pickup_datetime, t.tpep_dropoff_datetime)) / 60, 1) AS duree_moy,
           ROUND(AVG(t.total_amount), 2)                                                              AS montant_moy,
           ROUND(100.0 * count_if(t.payment_type = 1) / COUNT(*), 1)                                  AS pct_carte
    FROM taxi t JOIN zones z ON t.PULocationID = z.LocationID
    WHERE z.Zone LIKE '%Airport%' AND t.total_amount > 0
    GROUP BY z.Zone
    ORDER BY nb DESC
''').show(truncate=False)

# API DataFrame
duree = (F.unix_timestamp("tpep_dropoff_datetime") - F.unix_timestamp("tpep_pickup_datetime")) / 60
(taxi.join(zones, taxi.PULocationID == zones.LocationID)
     .filter(F.col("Zone").contains("Airport") & (F.col("total_amount") > 0))
     .groupBy(F.col("Zone").alias("aeroport"))
     .agg(F.count("*").alias("nb"),
          F.round(F.avg("trip_distance"), 1).alias("dist_moy"),
          F.round(F.avg(duree), 1).alias("duree_moy"),
          F.round(F.avg("total_amount"), 2).alias("montant_moy"),
          F.round(100 * F.count_if(F.col("payment_type") == 1) / F.count("*"), 1).alias("pct_carte"))
     .orderBy(F.desc("nb")).show(truncate=False))

# %% [markdown]
# ### Défi 3 — Effet de la redevance de congestion

# %%
# SQL
spark.sql('''
    SELECT to_date(tpep_pickup_datetime)                                  AS jour,
           date_format(tpep_pickup_datetime, 'EEEE')                      AS nom_jour,
           COUNT(*)                                                       AS nb,
           ROUND(100.0 * count_if(cbd_congestion_fee > 0) / COUNT(*), 1)  AS pct_soumises,
           CAST(ROUND(SUM(cbd_congestion_fee)) AS BIGINT)                 AS collecte_usd
    FROM taxi
    WHERE tpep_pickup_datetime >= TIMESTAMP '2025-01-01 00:00:00'
      AND tpep_pickup_datetime <  TIMESTAMP '2025-01-11 00:00:00'
    GROUP BY 1, 2
    ORDER BY 1
''').show()

# API DataFrame
(taxi.filter((F.col("tpep_pickup_datetime") >= "2025-01-01") & (F.col("tpep_pickup_datetime") < "2025-01-11"))
     .groupBy(F.to_date("tpep_pickup_datetime").alias("jour"),
              F.date_format("tpep_pickup_datetime", "EEEE").alias("nom_jour"))
     .agg(F.count("*").alias("nb"),
          F.round(100 * F.count_if(F.col("cbd_congestion_fee") > 0) / F.count("*"), 1).alias("pct_soumises"),
          F.round(F.sum("cbd_congestion_fee")).cast("bigint").alias("collecte_usd"))
     .orderBy("jour").show())

# %% [markdown]
# La redevance n'apparaît massivement qu'à partir du **5 janvier 2025** (≈ 65 % des courses).
#
# ### Défi 4 — Le trajet le plus rentable à la minute

# %%
# SQL
spark.sql('''
    WITH valides AS (
        SELECT PULocationID, DOLocationID, fare_amount,
               timestampdiff(SECOND, tpep_pickup_datetime, tpep_dropoff_datetime) / 60.0 AS duree_min
        FROM taxi
        WHERE fare_amount > 0 AND trip_distance > 0 AND PULocationID <> DOLocationID
          AND timestampdiff(SECOND, tpep_pickup_datetime, tpep_dropoff_datetime) >= 120
    )
    SELECT zd.Zone AS depart, za.Zone AS arrivee, COUNT(*) AS nb,
           ROUND(SUM(v.fare_amount) / SUM(v.duree_min), 2) AS usd_par_minute
    FROM valides v
    JOIN zones zd ON v.PULocationID = zd.LocationID
    JOIN zones za ON v.DOLocationID = za.LocationID
    GROUP BY zd.Zone, za.Zone
    HAVING COUNT(*) >= 1000
    ORDER BY usd_par_minute DESC
    LIMIT 5
''').show(truncate=False)

# API DataFrame
valides = (taxi.withColumn("duree_min", (F.unix_timestamp("tpep_dropoff_datetime")
                                         - F.unix_timestamp("tpep_pickup_datetime")) / 60)
               .filter((F.col("fare_amount") > 0) & (F.col("trip_distance") > 0)
                       & (F.col("PULocationID") != F.col("DOLocationID")) & (F.col("duree_min") >= 2)))
zd = zones.select(F.col("LocationID").alias("PULocationID"), F.col("Zone").alias("depart"))
za = zones.select(F.col("LocationID").alias("DOLocationID"), F.col("Zone").alias("arrivee"))
(valides.join(zd, "PULocationID").join(za, "DOLocationID")
        .groupBy("depart", "arrivee")
        .agg(F.count("*").alias("nb"),
             F.round(F.sum("fare_amount") / F.sum("duree_min"), 2).alias("usd_par_minute"))
        .filter(F.col("nb") >= 1000)
        .orderBy(F.desc("usd_par_minute")).show(5, truncate=False))

# %% [markdown]
# ## Fin de l'atelier

# %%
spark.stop()
print("Session Spark arrêtée.")
