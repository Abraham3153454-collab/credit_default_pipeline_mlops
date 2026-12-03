from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, lit, substring, asc,
    when, concat, date_format, avg, monotonically_increasing_id,
    coalesce, sum, trim, count, regexp_replace,
    desc, date_sub, rank, upper, translate,
    to_date, to_timestamp, length, expr, concat_ws,row_number,lpad,min, max, abs
)
from pyspark.sql.window import Window
import os
import urllib.request
import pandas as pd
import xlrd

def ingesta():
    print("Iniciando carga de Datos...")
    spark = SparkSession.builder \
             .appName("CustomerCreditDefault")\
             .master("local[*]")\
             .getOrCreate()
    path = '/opt/airflow/data/customer_credit_default.csv'
    if not os.path.exists(path):
        print("Data Download...")
        original_url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00350/default%20of%20credit%20card%20clients.xls'
        xls_path = '/opt/airflow/data/customer_credit_default.xls'
        urllib.request.urlretrieve(original_url,xls_path)
        print("Conversión de archivo xls a CSV..,")
        df_csv = pd.read_excel(xls_path)
        df_csv.to_csv(path, index = False)
    df = spark.read.option("header", True).csv(path)
    col_name = [str(col) for col in df.first()]
    df1 = df.toDF(*col_name)
    dfc1 = (df1.withColumn('id_temp', monotonically_increasing_id())
             .filter(col('id_temp') > 0)
             .drop('id_temp')
    )
    col_change = [col.replace(' ','_').lower() for col in dfc1.columns]
    dfc = dfc1.toDF(*col_change)
    dfc.coalesce(1) \
       .write \
       .mode("overwrite") \
       .option("header", True) \
       .option("quote", '"') \
       .option("escape", '"') \
       .option("multiLine", True) \
       .csv("/opt/airflow/data/t_customer_default")

    print(f"Carga de datos existosa, se han cargado: {df.count()} registros.")
    print("Ingesta de datos finalizada...")
    spark.stop()
if __name__ == "__main__":
    ingesta()
