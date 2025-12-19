import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Plot settings
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (8, 5)
# Load Zomato dataset
df = pd.read_csv("zomato.csv", encoding="latin-1")

# Preview data
df.head()
print("Shape:", df.shape)
print("\nDataset Info:")
df.info()

print("\nStatistical Summary:")
df.describe()
# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Drop rows with missing ratings
df = df.dropna(subset=['Aggregate rating'])

# Remove duplicate rows
df = df.drop_duplicates()

# Convert Average Cost to numeric
df['Average Cost for two'] = pd.to_numeric(
    df['Average Cost for two'], errors='coerce'
)

# Fill remaining missing numeric values
df.fillna(df.median(numeric_only=True), inplace=True)

print("\nData Cleaning Completed")
plt.figure()
sns.histplot(df['Aggregate rating'], bins=20, kde=True)
plt.title("Distribution of Restaurant Ratings")
plt.xlabel("Rating")
plt.ylabel("Number of Restaurants")
plt.show()
delivery_counts = df['Has Online delivery'].value_counts()

plt.figure()
delivery_counts.plot(kind='bar')
plt.title("Online Delivery Availability")
plt.xlabel("Online Delivery")
plt.ylabel("Restaurant Count")
plt.show()
plt.figure()
sns.scatterplot(
    x='Average Cost for two',
    y='Aggregate rating',
    data=df,
    alpha=0.6
)
plt.title("Average Cost for Two vs Restaurant Rating")
plt.xlabel("Average Cost for Two")
plt.ylabel("Rating")
plt.show()
top_cities = df['City'].value_counts().head(10)

plt.figure()
sns.barplot(x=top_cities.values, y=top_cities.index)
plt.title("Top 10 Cities with Most Restaurants")
plt.xlabel("Number of Restaurants")
plt.ylabel("City")
plt.show()
top_cuisines = df['Cuisines'].value_counts().head(10)

plt.figure()
sns.barplot(x=top_cuisines.values, y=top_cuisines.index)
plt.title("Top 10 Cuisines")
plt.xlabel("Count")
plt.ylabel("Cuisine")
plt.show()
numeric_df = df.select_dtypes(include=[np.number])

plt.figure()
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
avg_rating = df.groupby('City')['Aggregate rating'].mean().sort_values(ascending=False).head(5)

print("\nTop 5 Cities by Average Rating:")
print(avg_rating)
df.to_csv("zomato_cleaned.csv", index=False)
print("Cleaned dataset saved successfully")
print("Zomato Data Analysis Completed Successfully")
