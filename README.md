# 🚗 Used Car Price Prediction Dataset – EDA, Data Cleaning & Feature Engineering

## 📌 Project Overview

This project focuses on performing **Exploratory Data Analysis (EDA)**, **Data Cleaning**, and **Feature Engineering** on a Used Car Price Prediction Dataset.

The goal of this project is to understand the structure and quality of real-world used-car data, identify patterns and relationships between vehicle characteristics and prices, handle data quality issues, and create meaningful features that can be used in future Machine Learning models.

This project does not focus on building a Machine Learning model yet. Instead, it prepares the dataset for future predictive modeling by performing the essential data preprocessing and feature engineering steps.

---

## 📂 Dataset Overview

The dataset contains information about used cars, including their brand, model, model year, mileage, fuel type, engine specifications, transmission type, exterior and interior colors, accident history, clean title information, and price.

### Dataset Source

**Dataset:** Used Car Price Prediction Dataset

**Source:** Kaggle — [taeefnajib/used-car-price-prediction-dataset](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset)

**Mirror:** Google Drive (provided as a backup source in case of Kaggle access issues)

The dataset is used to explore the factors that may influence the price of used vehicles.

---

## 📊 Dataset Information

The original dataset contains:

- **4,009 rows**
- **12 columns**

The final cleaned dataset contains:

- **4,009 rows**
- **18 columns**

Six new features were created during feature engineering.

### Original Features

| Feature | Description |
|---|---|
| `brand` | Brand or manufacturer of the vehicle |
| `model` | Model name of the vehicle |
| `model_year` | Manufacturing/model year of the vehicle |
| `milage` | Total mileage of the vehicle |
| `fuel_type` | Type of fuel used by the vehicle |
| `engine` | Engine specifications |
| `transmission` | Transmission type |
| `ext_col` | Exterior color |
| `int_col` | Interior color |
| `accident` | Accident or damage history |
| `clean_title` | Indicates whether the vehicle has a clean title |
| `price` | Price of the used vehicle |

---

# 🔍 Part 1: Exploratory Data Analysis

## 1. Dataset Structure

The dataset contains **4,009 records and 12 original features**, including both numerical and categorical variables.

### Numerical Features

- `model_year`
- `milage` (originally stored as text)
- `price` (originally stored as text)

### Categorical Features

- `brand`
- `model`
- `fuel_type`
- `engine`
- `transmission`
- `ext_col`
- `int_col`
- `accident`
- `clean_title`

The `milage` and `price` columns were initially stored as object/string data types because they contained units and currency symbols, for example `51,000 mi.` and `$10,300`. These columns were converted to numerical formats during the data cleaning stage.

---

## 2. Data Quality Issues Identified

### Missing Values

| Column | Missing Values |
|---|---:|
| `fuel_type` | 170 |
| `accident` | 113 |
| `clean_title` | 596 |

The remaining columns did not contain missing values.

### Duplicate Records

```text
Duplicate Rows: 0
```

No duplicate records were found in the original dataset.

### Incorrect Data Types

`milage` and `price` were stored as text (object) instead of numeric types, due to embedded units (`mi.`) and currency symbols (`$`, `,`).

### Potential Invalid Values

The dataset was checked for logically invalid values, including:

- Negative mileage
- Non-positive prices
- Unrealistic model years

---

## 3. Descriptive Statistical Analysis

Descriptive statistics were calculated for numerical features using Pandas, including count, mean, standard deviation, minimum, 25th percentile, median, 75th percentile, and maximum.

The `model_year` feature showed that the vehicles in the dataset span multiple model years, allowing the relationship between vehicle age and price to be explored. The price and mileage distributions were also analyzed to understand their spread and identify potential extreme values.

---

## 4. Categorical Feature Analysis

The unique values and frequency distributions of categorical features were analyzed, including brand distribution, fuel type distribution, accident history, clean title status, transmission type, exterior color, and interior color.

The `brand` column contains multiple vehicle manufacturers, while `fuel_type` includes categories such as Gasoline, Hybrid, Diesel, E85 Flex Fuel, Plug-In Hybrid, and other fuel types.

---

## 5. Numerical Feature Analysis

The price distribution was found to be right-skewed, indicating that most vehicles are concentrated in lower-to-medium price ranges, while a smaller number of vehicles have significantly higher prices.

Mileage also showed a skewed distribution, with most vehicles having lower or moderate mileage and a smaller number of vehicles having very high mileage.

---

## 6. Correlation Analysis

Correlation analysis and scatter plots were used to investigate relationships between numerical variables such as price, mileage, and model year, and how vehicle characteristics may be associated with used-car prices.

---

## 7. Outlier Analysis

Potential outliers were identified using histograms, boxplots, distribution plots, and IQR-based analysis, particularly in price, mileage, and vehicle age.

Extreme values were not automatically removed. In a used-car dataset, an extreme value may represent a genuine vehicle — a luxury vehicle, a high-performance vehicle, a rare vehicle, or a very high-mileage vehicle. Domain context was considered before deciding how to handle outliers.

Instead of blindly deleting all statistical outliers, only logically invalid values were considered for removal (e.g., negative mileage, non-positive prices, unrealistic model years). This approach preserves legitimate observations while preventing invalid data from affecting future Machine Learning models.

---

# 🛠️ Part 2: Data Cleaning & Feature Engineering

## Cleaning Techniques Applied

### 1. Converting Mileage to Numeric

The `milage` column contained values such as `51,000 mi.`. Commas and the `mi.` unit were removed, and the column was converted to a numerical data type (`float64`).

```text
51,000 mi. → 51000
34,742 mi. → 34742
```

### 2. Converting Price to Numeric

The `price` column contained values such as `$10,300`. The dollar sign and commas were removed, and the values were converted to numerical values (`float64`).

```text
$10,300 → 10300
$38,005 → 38005
```

### 3. Handling Missing Values

- **`fuel_type`** — filled with the most frequent category (mode), since it is a categorical feature.
- **`accident`** — filled with `"Unknown"` rather than assuming no accidents occurred.
- **`clean_title`** — filled with `"Unknown"` rather than assuming a clean or non-clean title.

After cleaning, the dataset contained **0 missing values** across all columns.

### 4. Handling Duplicate Records

The dataset was re-checked after preprocessing and confirmed to contain **0 duplicate rows**, so no duplicates needed to be removed.

### 5. Handling Invalid Values

The dataset was checked against logical constraints: model year within a realistic range, non-negative mileage, and positive price, ensuring future models are not affected by invalid records.

---

## Feature Engineering Performed

Six meaningful features were created to improve the dataset and provide additional information for future Machine Learning models.

### 1. `car_age`

```text
car_age = 2025 - model_year
```

Vehicle age is an important factor influencing used-car prices — older vehicles generally have lower resale values, though brand, mileage, and condition also matter.

### 2. `mileage_per_year`

```text
mileage_per_year = milage / car_age
```

(A denominator of 1 was used for vehicles with an age of 0 to avoid division-by-zero errors.) This captures usage intensity better than total mileage alone.

### 3. `is_accident_free`

```text
1 → No accident reported
0 → Accident reported or unknown
```

Converts textual accident history into a numerical indicator that affects resale value and buyer perception.

### 4. `has_clean_title`

```text
1 → Clean title
0 → Not confirmed as clean
```

Captures how title status may influence desirability and resale value.

### 5. `is_automatic`

```text
1 → Automatic transmission
0 → Other or not identified as automatic
```

Reflects transmission type, which can influence customer preference and price.

### 6. `is_luxury_brand`

Identifies vehicles from selected luxury brands (BMW, Mercedes-Benz, Audi, Lexus, Porsche, Jaguar, Land Rover, INFINITI).

```text
1 → Luxury brand
0 → Non-luxury brand
```

Brand positioning can have a significant relationship with used-car prices.

---

# 📊 Final Dataset Validation

| Check | Result |
|---|---|
| Final Shape | `(4009, 18)` |
| Missing Values | 0 |
| Duplicate Rows | 0 |

### Final Numerical Features

`model_year`, `milage`, `price`, `car_age`, `mileage_per_year`, `is_accident_free`, `has_clean_title`, `is_automatic`, `is_luxury_brand`

### Final Categorical Features

`brand`, `model`, `fuel_type`, `engine`, `transmission`, `ext_col`, `int_col`, `accident`, `clean_title`

---

# 💡 Five Key Insights

## 1. Vehicle Brand is Associated with Price Differences

Average prices vary considerably between manufacturers, suggesting brand reputation, market positioning, and customer demand play a role in used-car pricing.

**Business Implication:** Dealerships can use brand-level pricing patterns to improve vehicle valuation, optimize inventory, and build brand-specific pricing strategies.

## 2. Mileage is an Important Factor in Used-Car Pricing

Higher-mileage vehicles generally tend toward lower resale prices, though mileage alone doesn't determine price — brand, age, accident history, and condition also matter.

**Business Implication:** Mileage should be combined with other vehicle characteristics when estimating resale value.

## 3. Vehicle Age Influences Used-Car Value

Newer vehicles generally have higher prices, while older vehicles tend to be priced lower. The engineered `car_age` feature makes this relationship easier to analyze.

**Business Implication:** Vehicle age is a valuable input for price estimation, inventory management, and future prediction models.

## 4. Accident History and Clean Title Provide Valuable Condition Signals

Vehicles with no reported accidents and confirmed clean titles may be more attractive to buyers than those with accident history or unknown title status. The `is_accident_free` and `has_clean_title` features quantify this.

**Business Implication:** Vehicle history data can improve pricing decisions, inventory categorization, and buyer transparency.

## 5. Vehicle Characteristics Can Improve Future Price Prediction

Used-car prices depend on multiple interacting factors — brand, age, mileage, mileage per year, fuel type, transmission, accident history, title status, and luxury status — rather than any single variable.

**Business Implication:** A future regression model combining these features could support automated valuation, dynamic pricing, and inventory decisions.

---

# 🤖 Future Machine Learning Application

Although Machine Learning modeling is not part of this assignment, the cleaned dataset is ready for a future **regression** task.

**Possible Target Variable:** `price`

**Possible Features:** `brand`, `model`, `model_year`, `milage`, `fuel_type`, `engine`, `transmission`, `accident`, `clean_title`, `car_age`, `mileage_per_year`, `is_accident_free`, `has_clean_title`, `is_automatic`, `is_luxury_brand`

**Potential Models:** Linear Regression, Decision Tree Regression, Random Forest Regression, Gradient Boosting, XGBoost

---

# 🛠️ Technologies Used

* 🐍 Python
* 🐼 Pandas
* 🔢 NumPy
* 📊 Matplotlib
* 📈 Seaborn
* ☁️ Google Colab
* 📓 Jupyter Notebook

---

# 📁 Project Structure

```text
Epochs-26-Assignment-3/
│
├── 📓 task-3.ipynb
├── 📄 cleaned_used_cars.csv
└── 📝 README.md
```

## 📓 `task-3.ipynb`

Contains the complete workflow: dataset loading and exploration, data type inspection, descriptive statistics, missing value and duplicate analysis, categorical and numerical distributions, correlation analysis, outlier detection, data cleaning, feature engineering, final dataset validation, and saving the cleaned dataset.

## 📄 `cleaned_used_cars.csv`

The final cleaned and feature-engineered dataset:

```text
Rows: 4009
Columns: 18
Missing Values: 0
Duplicate Rows: 0
```

# 📌 Conclusion

This project demonstrates a complete real-world data preparation workflow using the Used Car Price Prediction Dataset.

The analysis began with Exploratory Data Analysis to understand the dataset structure, data types, missing values, categorical distributions, numerical distributions, relationships between variables, and potential outliers. Data cleaning was then performed to handle missing values, correct data types, and ensure the dataset contained valid, consistent information.

Feature engineering created six additional meaningful features: `car_age`, `mileage_per_year`, `is_accident_free`, `has_clean_title`, `is_automatic`, and `is_luxury_brand`.

After preprocessing, the final dataset contained **4,009 rows and 18 columns**, with **zero missing values and zero duplicate records** — a structured, ML-ready foundation for future used-car price prediction models supporting vehicle valuation, inventory management, pricing, and customer recommendations.

---
