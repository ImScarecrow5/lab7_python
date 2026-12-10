import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

df = pd.read_csv("Rest_Data.csv")

print("\n2) Первые 10 строк")
print(df.head(10).to_string())

print("\n3) Последние 7 строк")
print(df.tail(7).to_string())

print("\n4) Информация о датафрейме")
df.info()

print("\n5) Статистические характеристики")
print(df.describe().to_string())

print("\n6) Удаление строк с отрицательными значениями")
numeric_cols = df.select_dtypes(include="number").columns

negative_mask = (df[numeric_cols] < 0).any(axis=1)
removed_negative = df.loc[negative_mask].copy()

print("Строки с отрицательными значениями:")
print(removed_negative.to_string())

df = df.loc[~negative_mask].copy()

print("Удалено строк:", len(removed_negative))
print("Осталось строк:", len(df))

print("\n7) Гистограммы и диаграммы размаха")
outlier_mask = pd.Series(False, index=df.index)

for col in numeric_cols:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
    outlier_mask = outlier_mask | outliers

    print(f"\nСтолбец: {col}")
    print(f"Среднее значение: {df[col].mean():.2f}")
    print(f"Медиана: {df[col].median():.2f}")
    print(f"Первый квартиль: {q1:.2f}")
    print(f"Третий квартиль: {q3:.2f}")
    print(f"Нижняя граница: {lower_bound:.2f}")
    print(f"Верхняя граница: {upper_bound:.2f}")
    print(f"Найдено выбросов: {outliers.sum()}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(df[col].dropna(), bins=20, kde=True, ax=axes[0])
    axes[0].set_title(f"Гистограмма: {col}")
    sns.boxplot(y=df[col], ax=axes[1])
    axes[1].set_title(f"Диаграмма размаха: {col}")
    plt.tight_layout()
    plt.show()

print("\nСтроки с выбросами:")
print(df.loc[outlier_mask].to_string())

removed_outliers = outlier_mask.sum()
df = df.loc[~outlier_mask].copy()

print("Удалено строк с выбросами:", removed_outliers)
print("Размер таблицы после удаления:", df.shape)

print("\n8) Количество пропусков")
rows_with_missing = df.loc[df.isnull().any(axis=1)].copy()

print("\nСтроки с пропущенными значениями:")
print(rows_with_missing.to_string())

print("\n9) Замена пропущенных значений")
df = df.fillna(df.mean(numeric_only=True))
df["Number_of_Customers"] = df["Number_of_Customers"].round().astype(int)

print("Строки после заполнения пропусков:")
print(df.loc[rows_with_missing.index].to_string())

print("\nПроверка пропусков после замены:")
print(df.isnull().sum())

target_column = "Monthly_Revenue"

print("\n10) Корреляционная матрица")
correlation_matrix = df.corr(numeric_only=True)
print(correlation_matrix.to_string())

correlations = correlation_matrix[target_column].drop(target_column)
correlations = correlations.sort_values(
    key=lambda values: values.abs(),
    ascending=False
)

print("\nСвязь входных признаков с доходом:")
print(correlations.to_string())

print("\n11) Тепловая карта")
plt.figure(figsize=(10, 8))
sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    center=0,
    fmt=".2f",
    square=True,
    linewidths=0.5
)
plt.title("Матрица корреляции признаков")
plt.tight_layout()
plt.show()

print("\n12) Построение графиков regplot")
input_columns = [col for col in df.columns if col != target_column]

for col in input_columns:
    plt.figure(figsize=(7, 5))
    sns.regplot(data=df, x=col, y=target_column)
    plt.title(f"Зависимость {target_column} от {col}")
    plt.tight_layout()
    plt.show()

print("\n12) Построение PairGrid")
g = sns.PairGrid(df)
g.map_upper(sns.scatterplot)
g.map_diag(sns.histplot, kde=True)
g.map_lower(
    sns.regplot,
    scatter_kws={"s": 10},
    line_kws={"color": "red"},
    ci=None
)
g.fig.suptitle("Парные диаграммы рассеяния", y=1.02)
plt.show()

print("\n13) Анализ взаимосвязей между признаками")
for col, value in correlations.items():
    if abs(value) >= 0.7:
        strength = "сильная"
    elif abs(value) >= 0.3:
        strength = "умеренная"
    elif abs(value) >= 0.1:
        strength = "слабая"
    else:
        strength = "очень слабая"

    if value > 0:
        direction = "положительная"
    elif value < 0:
        direction = "отрицательная"
    else:
        direction = "отсутствует"

    print(
        f"{col}: {value:.3f} — "
        f"{strength} {direction} связь с доходом"
    )

print("\n14) Отбор нужных столбцов")

selected_columns = correlations.abs().nlargest(3).index.tolist()

removed_columns = [
    col for col in df.columns
    if col not in selected_columns and col != target_column
]

print("Удалённые столбцы:")
print(removed_columns)

df = df[selected_columns + [target_column]].copy()

print("\nОставшиеся столбцы:")
print(df.columns.tolist())

print("\n15) Сохранение данных в Excel")
df.to_excel("Rest_Data_processed.xlsx", index=False)
print("Файл Rest_Data_processed.xlsx сохранён.")