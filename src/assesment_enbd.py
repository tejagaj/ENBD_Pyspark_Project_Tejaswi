"""
ENBD NYC Jobs Data Engineering Assessment

This module performs the following operations using PySpark:
1. Reads NYC jobs dataset.
2. Cleans and standardizes column names.
3. Performs data preprocessing and feature engineering.
4. Computes business KPIs.
5. Performs skill-based salary analysis.
6. Generates visualizations.
7. Stores processed data in parquet format.

Author: Tejaswi
"""

import re
from functools import reduce
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    when, col, avg, desc, year, to_date, lower, lit, row_number, max as F_max
)
from pyspark.sql.window import Window

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


# -----------------------------------------------------------------------------
# Spark Session Initialization
# -----------------------------------------------------------------------------
spark = SparkSession.builder.appName("pyspark-assessment").getOrCreate()


def clean_column_names(dataframe):
    """
    Standardizes column names in the dataframe.

    This function replaces special characters, spaces, and invalid characters
    with underscores and converts column names to lowercase.

    Args:
        dataframe (DataFrame): Input PySpark DataFrame.

    Returns:
        DataFrame: DataFrame with cleaned column names.
    """
    return dataframe.toDF(*[
        re.sub(r'[ ,;{}\(\)\n\t=]', '_', c).lower()
        for c in dataframe.columns
    ])


# -----------------------------------------------------------------------------
# Skills List Used for Feature Engineering
# -----------------------------------------------------------------------------
skills_list = ["python", "sql", "aws", "java", "spark"]


# -----------------------------------------------------------------------------
# Read Dataset and Clean Column Names
# -----------------------------------------------------------------------------
df = clean_column_names(
    spark.read.csv("/dataset/nyc-jobs.csv", header=True, inferSchema=True)
)


# -----------------------------------------------------------------------------
# Data Processing and Feature Engineering
# -----------------------------------------------------------------------------
df_clean = (
    df
    # Convert salary columns to numeric
    .withColumn("Salary_Range_From", col("salary_range_from").cast("double"))
    .withColumn("Salary_Range_To", col("salary_range_to").cast("double"))

    # Remove records with invalid salary values
    .filter(
        col("Salary_Range_From").isNotNull() &
        col("Salary_Range_To").isNotNull()
    )

    # Create average salary feature
    .withColumn(
        "avg_salary",
        (col("Salary_Range_From") + col("Salary_Range_To")) / 2
    )

    # Extract posting year
    .withColumn(
        "posting_year",
        year(to_date(col("Posting_Date"), "MM/dd/yyyy"))
    )

    # Flag whether job requires degree
    .withColumn(
        "requires_degree",
        when(
            lower(col("Minimum_Qual_Requirements")).contains("degree"), 1
        ).otherwise(0)
    )
)


# -----------------------------------------------------------------------------
# Skill Feature Engineering
# -----------------------------------------------------------------------------
for skill in skills_list:
    df_clean = df_clean.withColumn(
        f"skill_{skill}",
        when(lower(col("Preferred_Skills")).contains(skill), 1).otherwise(0)
    )


# -----------------------------------------------------------------------------
# KPI Calculations
# -----------------------------------------------------------------------------

# KPI 1: Top 10 Job Categories by Posting Count
kpi1 = df_clean.groupBy("Job_Category").count().orderBy(desc("count")).limit(10)

# KPI 2: Average Salary Per Job Category
kpi2 = df_clean.groupBy("Job_Category").agg(avg("avg_salary").alias("avg_salary"))

# KPI 3: Correlation Between Degree Requirement and Salary
correlation = df_clean.stat.corr("requires_degree", "avg_salary")

# KPI 4: Highest Salary Job Per Agency
window_agency = Window.partitionBy("Agency").orderBy(desc("avg_salary"))
kpi4 = df_clean.withColumn("rank", row_number().over(window_agency)) \
               .filter(col("rank") == 1)

# KPI 5: Average Salary Per Agency for Last 2 Years
latest_year = df_clean.select(F_max("posting_year")).first()[0]

if latest_year:
    kpi5 = (
        df_clean
        .filter(col("posting_year") >= (latest_year - 2))
        .groupBy("Agency")
        .agg(avg("avg_salary").alias("avg_salary"))
    )


# -----------------------------------------------------------------------------
# KPI 6: Highest Paid Skills Analysis
# -----------------------------------------------------------------------------
skill_dfs = [
    df_clean.filter(col(f"skill_{skill}") == 1)
    .agg(avg("avg_salary").alias("salary"))
    .withColumn("skill", lit(skill))
    for skill in skills_list
]

kpi6 = reduce(lambda x, y: x.union(y), skill_dfs).orderBy(desc("salary"))


# -----------------------------------------------------------------------------
# Visualization Section
# -----------------------------------------------------------------------------
if plt:
    # Visualization for Top Job Categories
    pdf = kpi1.toPandas()
    plt.figure(figsize=(10, 6))
    plt.bar(pdf["Job_Category"], pdf["count"])
    plt.xticks(rotation=45)
    plt.title("Top Job Categories")

    # Visualization for Highest Paid Skills
    skill_pdf = kpi6.toPandas()
    plt.figure(figsize=(8, 5))
    plt.bar(skill_pdf["skill"], skill_pdf["salary"])
    plt.title("Highest Paid Skills")


# -----------------------------------------------------------------------------
# Save Processed Data
# -----------------------------------------------------------------------------
(
    df_clean
    .drop("Recruitment_Contact", "Additional_Information")
    .write.mode("overwrite")
    .parquet("/CleanedData/")
)
