from datetime import datetime
from airflow import DAG
from airflow.providers.apache.spark.operators.spark_submit import SparkSubmitOperator

EVENTS_PATH = "/user/master/data/geo/events"
GEO_CSV_PATH = "/user/s90ec7dee765c41e4bd65486cg1/data/geo/geo.csv"
ANALYTICS_BASE = "/user/s90ec7dee765c41e4bd65486cg1/data/analytics"
PY_FILES = "/lessons/scripts/geo_utils.py"

END_DATE = "2022-02-15"
DEPTH_DAYS = "30"
SAMPLE_FRACTION = "0.2"

default_args = {
    "owner": "s90ec7dee765c41e4bd65486cg1",
    "start_date": datetime(2022, 1, 1),
    "retries": 1,
}

with DAG(
    dag_id="geo_analytics_marts",
    default_args=default_args,
    schedule_interval="@daily",
    catchup=False,
    tags=["datalake", "geo", "spark"],
) as dag:

    build_users_mart = SparkSubmitOperator(
        task_id="build_users_mart",
        application="/lessons/scripts/users_mart.py",
        conn_id="yarn_spark",
        deploy_mode="cluster",
        spark_binary="spark-submit",
        py_files=PY_FILES,
        application_args=[
            END_DATE,
            DEPTH_DAYS,
            EVENTS_PATH,
            GEO_CSV_PATH,
            f"{ANALYTICS_BASE}/users_mart",
            SAMPLE_FRACTION,
        ],
        conf={"spark.driver.maxResultSize": "2g"},
        executor_cores=1,
        executor_memory="2g",
    )

    build_zones_mart = SparkSubmitOperator(
        task_id="build_zones_mart",
        application="/lessons/scripts/zones_mart.py",
        conn_id="yarn_spark",
        deploy_mode="cluster",
        spark_binary="spark-submit",
        py_files=PY_FILES,
        application_args=[
            END_DATE,
            DEPTH_DAYS,
            EVENTS_PATH,
            GEO_CSV_PATH,
            f"{ANALYTICS_BASE}/zones_mart",
            SAMPLE_FRACTION,
        ],
        conf={"spark.driver.maxResultSize": "2g"},
        executor_cores=1,
        executor_memory="2g",
    )

    build_friends_recommendations = SparkSubmitOperator(
        task_id="build_friends_recommendations",
        application="/lessons/scripts/friends_recommendations.py",
        conn_id="yarn_spark",
        deploy_mode="cluster",
        spark_binary="spark-submit",
        py_files=PY_FILES,
        application_args=[
            END_DATE,
            DEPTH_DAYS,
            EVENTS_PATH,
            GEO_CSV_PATH,
            f"{ANALYTICS_BASE}/friends_recommendations",
            SAMPLE_FRACTION,
        ],
        conf={"spark.driver.maxResultSize": "2g"},
        executor_cores=1,
        executor_memory="2g",
    )

    [build_users_mart, build_zones_mart, build_friends_recommendations]
