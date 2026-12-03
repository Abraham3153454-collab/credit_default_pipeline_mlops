from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, lit, substring, asc,
    when, concat, date_format, avg, monotonically_increasing_id,
    coalesce, sum, trim, count, regexp_replace, conv,
    desc, date_sub, rank, upper, translate,
    to_date, to_timestamp, length, expr, concat_ws,row_number,lpad,min, max, abs, pmod
)
from pyspark.sql.types import(
    StructType, StructField, StringType, IntegerType, ArrayType, DoubleType, BooleanType, LongType
)
from pyspark.sql.window import Window

def processing():
    print("Iniciando limpieza de data....")

    spark = SparkSession.builder \
                 .appName("CustomerCreditDefault")\
                 .master("local[*]")\
                 .getOrCreate()
    
    path = '/opt/airflow/data/t_customer_default'
    df = spark.read.option('header', True).csv(path)
    #creamos un id_unico para el cliente con el nombre customer_id
    new_schema_id = StructType(df.schema.fields + [StructField('_idx', LongType(), False)])
    df_idx = df.rdd.zipWithIndex().map(lambda x: (*x[0], x[1])).toDF(new_schema_id)
    module = 36**6
    multiplier = 1664525
    displacement = 1013904223
    df_processed = (
        df_idx.withColumn("_perm",
                          pmod(
                              col("_idx") * lit(multiplier) + lit(displacement),
                              lit(module),
                          ),
                          )
                          .withColumn('new_id', concat(
                              lit('AD'), upper(lpad(conv(col('_perm'),10,36),6,"0")),
                          ),
                              
                          )
                          .drop('_idx', '_perm', 'id')
                          .withColumnRenamed('new_id', 'customer_id')
                          .select('customer_id', *[a for a in df.columns if a != 'id'])
    )
    #Cambiamos el tipo de dato a exepción de la columna customer_id
    for c in df_processed.columns:
        if c != 'customer_id':
            df_processed = df_processed.withColumn(c, col(c).cast('int'))

    df_processed.coalesce(1) \
                .write \
                .mode("overwrite") \
                .option("header", True) \
                .option("quote", '"') \
                .option("escape", '"') \
                .option("multiLine", True) \
                .csv("/opt/airflow/data/t_customer_credit_default")
    print("Proceso finalizado y guardado.")
    spark.stop

if __name__ == "__main__":
    processing()

            
        
    


