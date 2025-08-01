import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load Iris dataset
iris = sns.load_dataset('iris')

# Dataset info
print("Shape:", iris.shape)
print("Columns:", iris.columns.tolist())
print("Head:\n", iris.head())

# Scatter Plot
sns.scatterplot(data=iris, x='sepal_length', y='sepal_width', hue='species')
plt.title("Scatter Plot")
plt.show()

# Histogram
sns.histplot(data=iris, x='petal_length', kde=True)
plt.title("Histogram")
plt.show()

# Box Plot
sns.boxplot(data=iris.drop(columns='species'))
plt.title("Box Plot")
plt.show()