# SmartCart Customer Segmentation

An exploratory machine learning project that uses customer demographics and purchasing behaviour to identify meaningful customer groups. The analysis applies **PCA, K-Means, and Agglomerative Clustering** to help understand different customer profiles and support more targeted marketing strategies.

---

## Project Overview

Understanding that customers have different needs, spending habits, and shopping preferences is important for any retail business. This project analyses customer data to discover groups of customers with similar characteristics.

The notebook covers the complete workflow, from data exploration and preprocessing to dimensionality reduction, clustering, and interpretation of the resulting segments.

**Project type:** Unsupervised Machine Learning  
**Main techniques:** Principal Component Analysis (PCA), K-Means Clustering, Agglomerative Clustering  
**Dataset size:** 2,240 customer records and 22 columns

> **Scope clarification:** The notebook is named `Smartcar_Customer_Churn.ipynb`, but the implemented analysis is customer segmentation. It does not currently build a customer-churn prediction model.

## Project Goals

- Analyse customer demographics, purchasing behaviour, and shopping preferences.
- Clean and prepare customer data for machine learning.
- Create additional features to provide a more useful view of customer behaviour.
- Reduce feature dimensionality using PCA.
- Apply clustering algorithms to identify groups of similar customers.
- Compare clustering results and interpret the customer segments.
- Explore how customer segments could inform marketing and customer-engagement strategies.

## Dataset

**File:** `smartcart_customers.csv`

The dataset contains customer information across demographic, purchase, channel, and campaign-related attributes.

| Data category | Examples |
|---|---|
| Customer demographics | Year of birth, education, marital status, income |
| Household information | Number of children and teenagers at home |
| Product spending | Wines, fruits, meat, fish, sweets, and gold products |
| Shopping behaviour | Web, catalogue, and store purchases; deal purchases |
| Customer activity | Enrollment date, recency, and monthly web visits |
| Campaign information | Campaign acceptance and complaint indicator |

The `Income` column contains missing values, which are handled during preprocessing.

## Technologies Used

- **Python** – Core programming language
- **Pandas and NumPy** – Data manipulation and numerical operations
- **Matplotlib and Seaborn** – Data visualization
- **Scikit-learn** – Preprocessing, PCA, and clustering
- **SciPy** – Hierarchical clustering and dendrogram
- **Kneed** – Elbow-point analysis
- **Jupyter Notebook** – Development and experimentation

## Methodology

### 1. Data Loading and Exploration
- Load the customer dataset using Pandas.
- Review the dataset dimensions, columns, data types, and sample records.
- Identify missing values and inspect the distribution of important numerical features.

### 2. Data Cleaning and Feature Engineering
- Handle missing income values using median imputation.
- Derive customer age from the year of birth.
- Convert the customer enrollment date into a datetime format and calculate customer tenure.
- Calculate total spending across the product categories.
- Combine the number of children and teenagers into a household-children feature.
- Simplify selected education and marital-status categories.
- Remove identifier and redundant columns before clustering.

### 3. Exploratory Data Analysis
- Examine numerical feature distributions and relationships.
- Inspect selected features for unusual values and outliers.
- Visualize correlations between numerical variables using a heatmap.
- Filter records using the age and income conditions implemented in the notebook.

### 4. Encoding and Feature Scaling
- Convert categorical variables into numerical form using One-Hot Encoding.
- Combine encoded categorical features with numerical features.
- Standardize the feature values using `StandardScaler` so that variables with larger numerical ranges do not dominate distance-based clustering.

### 5. Principal Component Analysis (PCA)
- Apply PCA to the standardized data.
- Reduce the feature space to three principal components.
- Review the explained variance ratio.
- Visualize customers in the reduced three-dimensional feature space.

### 6. Customer Clustering

The project explores two clustering algorithms:

**K-Means Clustering**
- Use the Elbow Method to examine within-cluster sum of squares (WCSS).
- Calculate Silhouette Scores for different cluster counts.
- Use the clustering analysis to select a four-cluster solution.

**Agglomerative Clustering**
- Apply hierarchical clustering using Ward linkage.
- Generate a dendrogram to examine how observations are grouped.
- Compare the hierarchical structure with the K-Means segmentation.

### 7. Cluster Analysis and Interpretation
- Assign customers to the identified clusters.
- Compare the number of customers in each cluster.
- Examine differences in income, spending, household characteristics, and shopping behaviour.
- Use these differences to describe customer profiles and explore possible marketing approaches.

## Customer Segments

The notebook interprets the four clusters using their observed customer characteristics. These descriptions are exploratory rather than fixed business labels.

| Segment | General interpretation |
|---|---|
| Cluster 0 | Family-oriented shoppers |
| Cluster 1 | Customers with potential for loyalty-focused engagement |
| Cluster 2 | Digital-oriented customers who may respond to targeted offers |
| Cluster 3 | Premium customers with comparatively higher-value purchasing behaviour |

The characteristics of each cluster should be checked against the notebook's cluster summaries before using these labels for business decisions.

## Project Structure

```text
SmartCart-Customer-Segmentation/
│
├── Smartcar_Customer_Churn.ipynb
├── smartcart_customers.csv
└── README.md
```

## Getting Started

### Prerequisites

Install Python and Jupyter Notebook or use JupyterLab.

### 1. Clone the repository

```bash
git clone <repository-url>
cd SmartCart-Customer-Segmentation
```

### 2. Install the required libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy kneed jupyter
```

### 3. Start Jupyter Notebook

```bash
jupyter notebook
```

### 4. Open and run the notebook

Open `Smartcar_Customer_Churn.ipynb` and execute the cells in sequence.

**Dataset path:** The notebook currently refers to `../Datasets/smartcart_customers.csv`. Update the path in the data-loading cell if your dataset is stored elsewhere. If you keep the CSV in the same directory as the notebook, use:

```python
df = pd.read_csv("smartcart_customers.csv")
```

## Results and Learning Outcomes

This project demonstrates how unsupervised machine learning can be used to explore customer behaviour and identify groups with similar purchasing patterns.

Through this project, the workflow includes:

- Preparing real-world tabular data for machine learning.
- Performing exploratory data analysis and feature engineering.
- Applying encoding and feature scaling.
- Using PCA for dimensionality reduction.
- Evaluating cluster counts with the Elbow Method and Silhouette Score.
- Applying K-Means and hierarchical clustering.
- Interpreting clusters in the context of customer behaviour.

## Future Enhancements

- Add a dedicated churn definition and supervised churn-prediction model if churn prediction is a project requirement.
- Compare additional clustering algorithms and validation metrics.
- Improve cluster profiling with detailed statistical summaries.
- Evaluate cluster stability across different preprocessing and feature-selection choices.
- Develop an interactive dashboard to explore customer segments.

---

**Disclaimer:** Customer segment descriptions are based on exploratory clustering results. They should be validated with further analysis before being used to make operational or marketing decisions.
