import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


df=pd.read_csv('Iris Dataset.csv')


sns.set(style='whitegrid')
plt.figure(figsize=(8,6))
sns.barplot(x='Species',y='SepalLengthCm',data=df)
plt.tight_layout();plt.show()
plt.figure(figsize=(6,4))


sns.countplot(x='Species',data=df)
plt.tight_layout();plt.show()
plt.figure(figsize=(8,6))


sns.boxplot(x='Species',y='SepalWidthCm',data=df)
plt.tight_layout();plt.show()
plt.figure(figsize=(8,6))


sns.swarmplot(x='Species',y='SepalWidthCm',data=df)
plt.tight_layout();plt.show()


sns.displot(df['SepalWidthCm'],kde=True)
plt.show()


sns.jointplot(x='SepalWidthCm',y='SepalLengthCm',data=df,kind='scatter',height=6)
plt.show()


sns.pairplot(df,hue='Species',vars=['SepalLengthCm','SepalWidthCm','PetalLengthCm','PetalWidthCm'])
plt.show()
