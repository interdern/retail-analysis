import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime

def num_list(df: pd.DataFrame) -> list: #Функция для получения списка числовых колонок из DataFrame
    num_list = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            num_list.append(col)
    return num_list[2:]

# Загрузка и первичный анализ данных
df = pd.read_csv("scanner_data.csv", index_col= 0)
print(df["Quantity"])
num_list = num_list(df)

# Преобразование даты и создание новых признаков

df["Date"] = pd.to_datetime(df["Date"],dayfirst=True)
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day

print(df.head())
print(df.info())

# Анализ продаж по месяцам

df_sales_month = df.groupby("Month").agg(
    avg_sales = ("Sales_Amount", "mean"),
    Quantity_sum = ("Quantity", "sum"),
).reset_index()
print(df_sales_month.head(12))



# Находим индексы максимальных значений
for i in range(len(df_sales_month["Quantity_sum"])):
    if df_sales_month["Quantity_sum"].max() == df_sales_month["Quantity_sum"][i]:
        index_quantity_sum = i
        break

for i in range(len(df_sales_month["avg_sales"])):
    if df_sales_month["avg_sales"].max() == df_sales_month["avg_sales"][i]:
        index_avg_sales = i
        break

# Визуализация продаж по месяцам с выделением максимумов
fig, axes = plt.subplots(2)

# Создаем цветовые схемы для выделения максимумов

colors1 = ["skyblue"] * len(df_sales_month)
colors2 = ["skyblue"] * len(df_sales_month)

colors1[index_quantity_sum] = "red"
colors2[index_avg_sales] = "red"


# Построение графиков
axes[0].bar(df_sales_month["Month"], df_sales_month["Quantity_sum"], color=colors1, edgecolor="black")
axes[0].set_title("Quantity in month")
axes[0].set_xlabel("Month")
axes[0].set_ylabel("Quantity")
axes[1].bar(df_sales_month["Month"], df_sales_month["avg_sales"],color=colors2, edgecolor="black")
axes[1].set_title("Average sales in month")
axes[1].set_xlabel("Month")
axes[1].set_ylabel("Average sales in month")
plt.tight_layout()
plt.show()

# Анализ уникальных значений
print(df["SKU_Category"].nunique())
print(df["Transaction_ID"].nunique())

# Детальный анализ по категориям товаров
category_detailed = df.groupby("SKU_Category").agg({
    'Sales_Amount': ['sum', 'mean', 'std', 'min', 'max'],
    'Quantity': ['sum', 'mean'],
    'Transaction_ID': 'nunique',
    'Customer_ID': 'nunique',
    'SKU': 'nunique'
}).round(2)

# Переименование колонок для удобства
category_detailed.columns = ['Sales_Total', 'Sales_Avg', 'Sales_Std', 'Sales_Min', 'Sales_Max',
                            'Quantity_Total', 'Quantity_Avg', 'Transaction_Count',
                            'Unique_Customers', 'Unique_SKUs']

print("Топ 5 категорий по продажам: ")
print(category_detailed.head())

# Анализ концентрации продаж
total_10_sales = category_detailed.head(10)["Sales_Total"].sum()
total_sales = category_detailed["Sales_Total"].sum()

print(f"Топ 10 категорий по продажам дают: {total_10_sales/total_sales*100}%")

# Анализ корзины покупок
basket_analysis = df.groupby("Transaction_ID").agg(
    Item_count=("SKU", "count"),
    Basket_value=("Sales_Amount", "sum"),
    Category_count=("SKU_Category", "nunique")
).reset_index()

basket_analysis.columns = ["Transaction_ID", "Item_counts", "Basket_value", "Category_counts"]

print("Анализ корзины")
print(f"Средняя цена в чеке {basket_analysis['Basket_value'].mean()}")
print(f"Среднее количество категорий в чеке {basket_analysis['Category_counts'].mean()}")
print(f"Среднее количество товаров в чеке {basket_analysis['Item_counts'].mean()}")

# Визуализация распределений корзины
plt.figure(figsize = (15,10))

plt.subplot(1, 3, 1)
plt.hist(basket_analysis["Basket_value"], bins = 70, color = "lightblue", edgecolor = "black")
plt.title("Распределение суммы чека")
plt.xlabel("Сумма человека")
plt.ylabel("Частота")

plt.subplot(1, 3, 2)
plt.hist(basket_analysis["Item_counts"], bins = 70, color = "lightblue", edgecolor = "black")
plt.title("Распределение количества товаров в чеке")
plt.xlabel("Количество товаров")
plt.ylabel("Частота")

plt.subplot(1, 3, 3)
plt.hist(basket_analysis["Category_counts"], bins = 70, color = "lightblue", edgecolor = "black")
plt.title("Распределение количества категорий в чеке")
plt.xlabel("Количество категорий товаров")
plt.ylabel("Частота")

plt.tight_layout()
plt.show()

# ABC-анализ товарных категорий

category_detailed.sort_values(by=["Sales_Total"], ascending=False, inplace=True)
category_detailed["Cumulative_sum"] = category_detailed["Sales_Total"].cumsum()
category_detailed["Cumulative_percent"] = category_detailed["Cumulative_sum"]/total_sales*100

def ABC(row):
    if row["Cumulative_percent"] <= 80:
        return "A"
    elif row["Cumulative_percent"] <= 95:
        return "B"
    else:
        return "C"

category_detailed["ABC_Class"] = category_detailed.apply(ABC, axis= 1)

print(f"Процент категории A: {category_detailed[category_detailed['ABC_Class'] == 'A']['ABC_Class'].value_counts() / category_detailed["ABC_Class"].value_counts().sum() * 100}")
print(f"Процент категории B: {category_detailed[category_detailed['ABC_Class'] == 'B']['ABC_Class'].value_counts() / category_detailed["ABC_Class"].value_counts().sum() * 100}")
print(f"Процент категории C: {category_detailed[category_detailed['ABC_Class'] == 'C']['ABC_Class'].value_counts() / category_detailed["ABC_Class"].value_counts().sum() * 100}")
# Визуализация ABC-анализа
colors = {"A": "red", "B": "orange", "C": "green"}
markers = {"A": "o", "B": "s", "C": "^"}
size = {"A": 100, "B": 70, "C": 50}

for abc_class in ["A", "B", "C"]:
    data = category_detailed[category_detailed["ABC_Class"] == abc_class]
    plt.scatter(
        data.index,
        data["Sales_Total"],
        color = colors[abc_class],
        marker = markers[abc_class],
        s = size[abc_class],
        label = f"Class: {abc_class}",
        alpha = 0.5,
        edgecolor = "black",
        linewidth = 0.5,

    )

# Добавление разделительных линий между классами
a_categories = category_detailed[category_detailed['ABC_Class'] == 'A']

b_categories = category_detailed[category_detailed['ABC_Class'] == 'B']

last_a_index = a_categories.index[-1]
a_position = list(a_categories.index).index(last_a_index)
plt.axvline(x=a_position, color="red", linestyle="--", linewidth=1.5, alpha = 0.7)

last_b_index = b_categories.index[-1]
b_position = list(category_detailed.index).index(last_b_index)
plt.axvline(x=b_position, color="orange", linestyle="--", linewidth=1.5, alpha = 0.7)



plt.title("ABC analyses of product categories")
plt.ylabel("Sales Volume(Log")
plt.xticks([])
plt.yscale("log")

plt.grid(linestyle = "--", linewidth = 0.5, color = "grey")


plt.tight_layout()
plt.show()

# RFM-анализ клиентов
current_date = datetime.today()

rfm = df.groupby("Customer_ID").agg({
    "Date": lambda x: (current_date - x.max()).days,
    "Transaction_ID": "nunique",
    "Sales_Amount": "sum",
}).reset_index()
rfm.columns = ["Customer_ID","Recency", "Frequency", "Monetary"]
print(rfm["Frequency"].nunique())

# Создание RFM-оценок
rfm["R_Score"] = pd.qcut(rfm["Recency"], q=5, labels=range(5, 0, -1))
rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method='first'), q=3, labels=range(1, 4))
rfm["M_Score"] = pd.qcut(rfm["Monetary"], q=5, labels=range(1, 6))

rfm["RFM_score"] = rfm["R_Score"].astype(str) + rfm["F_Score"].astype(str) + rfm["M_Score"].astype(str)

def rfm_segment(row):
    if row['R_Score'] >= 4 and row['F_Score'] >= 2 and row['M_Score'] >= 4:
        return 'Champions'
    elif row['R_Score'] >= 3 and row['F_Score'] >= 1:
        return 'Loyal Customers'
    elif row['R_Score'] >= 4:
        return 'New Customers'
    elif row['R_Score'] >= 2 and row['F_Score'] >= 1:
        return 'Potential Loyalists'
    else:
        return 'Need Attention'

rfm["Segment"] = rfm.apply(rfm_segment, axis = 1)

print(f"Процент категории Champions: {rfm[rfm['Segment'] == 'Champions']['Segment'].value_counts() / rfm["Segment"].value_counts().sum() * 100}")
print(f"Процент категории Loyal Customers: {rfm[rfm['Segment'] == 'Loyal Customers']['Segment'].value_counts() / rfm["Segment"].value_counts().sum() * 100}")
print(f"Процент категории New Customers: {rfm[rfm['Segment'] == 'New Customers']['Segment'].value_counts() / rfm["Segment"].value_counts().sum() * 100}")
print(f"Процент категории Potential Loyalists: {rfm[rfm['Segment'] == 'Champions']['Segment'].value_counts() / rfm["Segment"].value_counts().sum() * 100}")
print(f"Процент категории Need Attention: {rfm[rfm['Segment'] == 'Need Attention']['Segment'].value_counts() / rfm["Segment"].value_counts().sum() * 100}")


# Анализ сегментов клиентов
customer_segment = rfm.groupby("Segment").agg({
    "Customer_ID": "nunique",
    "Recency": "mean",
    "Frequency": "mean",
    "Monetary": "mean",

}).round(2)

print(customer_segment)

# Визуализация сегментов
colors = ["green", "yellow", "red"]
sns.histplot(rfm["Segment"], bins=50)

plt.title("Частотный анализ категорий покупателей")
plt.xlabel("Категории покупателей")
plt.ylabel("Частота")
 
plt.tight_layout()
plt.show()

km = df[["Sales_Amount", "Quantity"]]

# Кластеризация клиентов
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

customer_features = df.groupby('Customer_ID').agg({
    'Sales_Amount': ['sum', 'mean', 'count'],
    'Quantity': ['sum', 'mean'],
    'SKU_Category': 'nunique',
    'SKU': 'nunique',
    'Transaction_ID': 'nunique'
}).reset_index()

customer_features.columns = ['Customer_ID', 'Total_Spent', 'Avg_Transaction',
                            'Transaction_Count', 'Total_Quantity', 'Avg_Quantity',
                            'Unique_Categories', 'Unique_SKUs', 'Frequency']

# Масштабирование
scaler = StandardScaler()
scaled_features = scaler.fit_transform(customer_features.iloc[:, 1:])

# K-means кластеризация
kmeans = KMeans(n_clusters=4, random_state=42)
customer_features['Cluster'] = kmeans.fit_predict(scaled_features)

# Визуализация
plt.figure(figsize=(12, 6))
sns.scatterplot(data=customer_features, x='Total_Spent', y='Frequency',
                hue='Cluster', palette='viridis', s=100)

plt.title('Кластеризация клиентов')
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Подготовка данных для модели, модель предсказывает стоимость корзины покупок
X = customer_features[["Total_Quantity", "Unique_Categories", "Unique_SKUs", "Frequency"]]
y = customer_features["Total_Spent"]

# Разделение на train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

from sklearn.model_selection import GridSearchCV


# Подбор гиперпараметров с GridSearch
grid = {
    "min_samples_leaf": [1, 5, 10],
    "min_samples_split": [2, 5, 10],
    "n_estimators": [100, 200, 300],
    "max_leaf_nodes": [50, 100, 150, 200],
}
RF = GridSearchCV(RandomForestRegressor(), grid, cv=5, n_jobs=-1)
RF.fit(X_train, y_train)

# Предсказание и оценка модели
y_predict = RF.predict(X_test)

mse = mean_squared_error(y_test, y_predict)
mae = mean_absolute_error(y_test, y_predict)
r2 = r2_score(y_test, y_predict)
rmse = np.sqrt(mean_squared_error(y_test, y_predict))

print(f"MSE: {mse}")
print(f"MAE: {mae}")
print(f"R2: {r2}")
print(f"RMSE: {rmse}")

