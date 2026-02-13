"""Test case to calculate average salary"""

from pyspark.sql.functions import col
def test_avg_salary(spark):
    test_df = spark.createDataFrame(
        [(10000,20000)],
        ["Salary_Range_From","Salary_Range_To"]
    )

    test_df = test_df.withColumn(
        "avg_salary",
        (col("Salary_Range_From")+col("Salary_Range_To"))/2
    )

    assert test_df.collect()[0]["avg_salary"] == 15000
