from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator


with DAG(
    dag_id ='credit_default_customer',
    start_date = datetime(2026,12,1),
    schedule_interval = None,
    catchup = False 
) as dag:
    credit_ingesta = BashOperator(
        task_id = 'credit_ingesta',
        bash_command = 'cd /opt/airflow/src && python ingesta.py'
    )

    credit_processing = BashOperator(
        task_id = 'credit_processing',
        bash_command = 'cd /opt/airflow/src && python procesamiento.py'
    )

    credit_training = BashOperator(
        task_id = 'credit_training',
        bash_command = 'cd /opt/airflow/src && python entrenamiento.py'
    )

    credit_ingesta >> credit_processing >> credit_training
