from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when, desc, isnotnull
import matplotlib.pyplot as plt
import seaborn as sns

# Initialize Spark session
spark = SparkSession.builder \
    .appName("BeePlantAnalysis") \
    .getOrCreate()

# Read the data
data = spark.read.csv("data/plants_and_bees.csv", header=True, inferSchema=True)

# Display data info
data.show(5)
data.printSchema()

# Convert nonnative_bee from 0/1 to descriptive labels
data_with_bee_type = data.withColumn(
    "bee_type",
    when(col("nonnative_bee") == 0, "Native bee")
    .when(col("nonnative_bee") == 1, "Non-native bee")
    .otherwise("Unknown")
)

# Filter out None/null plant_species first, then group by plant species and bee type
plant_preferences = data_with_bee_type \
    .filter(col("plant_species").isNotNull() & (col("plant_species") != "")) \
    .groupBy("plant_species", "bee_type") \
    .agg(count("*").alias("visit_count"))

# Get top plants for native bees
native_bee_plants = plant_preferences \
    .filter(col("bee_type") == "Native bee") \
    .orderBy(desc("visit_count")) \
    .limit(10)

print("Top plants preferred by native bees:")
native_bee_plants.show()

# Get top plants for non-native bees
nonnative_bee_plants = plant_preferences \
    .filter(col("bee_type") == "Non-native bee") \
    .orderBy(desc("visit_count")) \
    .limit(10)

print("Top plants preferred by non-native bees:")
nonnative_bee_plants.show()

# Convert to Pandas for visualization
native_bee_pandas = native_bee_plants.toPandas()
nonnative_bee_pandas = nonnative_bee_plants.toPandas()

# Create visualization
plt.figure(figsize=(14, 8))
plt.subplot(1, 2, 1)
sns.barplot(x='visit_count', y='plant_species', data=native_bee_pandas, color='green')
plt.title('Top Plants Preferred by Native Bees')
plt.xlabel('Number of Visits')

plt.subplot(1, 2, 2)
sns.barplot(x='visit_count', y='plant_species', data=nonnative_bee_pandas, color='orange')
plt.title('Top Plants Preferred by Non-Native Bees')
plt.xlabel('Number of Visits')
plt.tight_layout()
plt.show()

# Get native plants list more efficiently
native_plants_df = data_with_bee_type \
    .filter((col("native_or_non") == "native") &
            col("plant_species").isNotNull() &
            (col("plant_species") != "")) \
    .select("plant_species") \
    .distinct()

# Filter for native plants visited by native bees
native_plant_native_bee = data_with_bee_type \
    .join(native_plants_df, "plant_species") \
    .filter(col("nonnative_bee") == 0)

# Count visits for each plant and get top 3 recommendations
top_recommendations = native_plant_native_bee \
    .groupBy("plant_species") \
    .agg(count("*").alias("native_bee_visits")) \
    .orderBy(desc("native_bee_visits")) \
    .limit(4)

print("Top 3 recommended native plants for supporting native bees:")
top_recommendations.show()

# Stop Spark session
spark.stop()