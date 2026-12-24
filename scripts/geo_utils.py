import logging
from datetime import datetime, timedelta
from typing import List, Optional

from pyspark.sql import DataFrame, SparkSession, Window
import pyspark.sql.functions as F
from pyspark.sql.column import Column

logger = logging.getLogger(__name__)


class GeoAnalyticsBase:
    """Базовый класс с общими методами геоаналитики для витрин Data Lake."""

    EARTH_RADIUS_KM = 6371.0

    CITY_TIMEZONES = {
        "Sydney": "Australia/Sydney",
        "Newcastle": "Australia/Sydney",
        "Wollongong": "Australia/Sydney",
        "Maitland": "Australia/Sydney",
        "Canberra": "Australia/Canberra",
        "Melbourne": "Australia/Melbourne",
        "Cranbourne": "Australia/Melbourne",
        "Geelong": "Australia/Melbourne",
        "Ballarat": "Australia/Melbourne",
        "Bendigo": "Australia/Melbourne",
        "Brisbane": "Australia/Brisbane",
        "Gold Coast": "Australia/Brisbane",
        "Townsville": "Australia/Brisbane",
        "Ipswich": "Australia/Brisbane",
        "Cairns": "Australia/Brisbane",
        "Toowoomba": "Australia/Brisbane",
        "Mackay": "Australia/Brisbane",
        "Rockhampton": "Australia/Brisbane",
        "Perth": "Australia/Perth",
        "Bunbury": "Australia/Perth",
        "Adelaide": "Australia/Adelaide",
        "Hobart": "Australia/Hobart",
        "Launceston": "Australia/Hobart",
        "Darwin": "Australia/Darwin",
    }

    def __init__(self, spark: SparkSession, events_base_path: str, geo_csv_path: str):
        self.spark = spark
        self.events_base_path = events_base_path
        self.geo_csv_path = geo_csv_path

    def get_timezone_map_expr(self) -> Column:
        return F.create_map([F.lit(x) for pair in self.CITY_TIMEZONES.items() for x in pair])

    def load_cities(self) -> DataFrame:
        logger.info("Loading cities directory from %s", self.geo_csv_path)
        tz_expr = self.get_timezone_map_expr()
        return (
            self.spark.read
            .option("header", "true")
            .option("sep", ";")
            .csv(self.geo_csv_path)
            .select(
                F.col("id").cast("int").alias("zone_id"),
                F.col("city"),
                F.radians(F.regexp_replace("lat", ",", ".").cast("double")).alias("city_lat_rad"),
                F.radians(F.regexp_replace("lng", ",", ".").cast("double")).alias("city_lon_rad"),
            )
            .withColumn("timezone", tz_expr[F.col("city")])
        )

    @classmethod
    def haversine_distance(
        cls,
        lat1_rad: Column,
        lon1_rad: Column,
        lat2_rad: Column,
        lon2_rad: Column,
    ) -> Column:
        return F.lit(2.0 * cls.EARTH_RADIUS_KM) * F.asin(
            F.sqrt(
                F.pow(F.sin((lat2_rad - lat1_rad) / 2.0), 2)
                + F.cos(lat1_rad)
                * F.cos(lat2_rad)
                * F.pow(F.sin((lon2_rad - lon1_rad) / 2.0), 2)
            )
        )

    def build_partition_paths(self, end_date_str: str, depth_days: int) -> List[str]:
        end_dt = datetime.strptime(end_date_str, "%Y-%m-%d")
        return [
            f"{self.events_base_path}/date={(end_dt - timedelta(days=i)).strftime('%Y-%m-%d')}"
            for i in range(depth_days)
        ]

    def load_events(
        self,
        end_date_str: str,
        depth_days: int = 30,
        sample_fraction: Optional[float] = None,
    ) -> DataFrame:
        paths = self.build_partition_paths(end_date_str, depth_days)
        logger.info("Reading %d partitions ending at %s", len(paths), end_date_str)
        df = (
            self.spark.read
            .option("basePath", self.events_base_path)
            .parquet(*paths)
        )
        if sample_fraction is not None and 0.0 < sample_fraction < 1.0:
            logger.info("Applying sample fraction: %s", sample_fraction)
            df = df.sample(withReplacement=False, fraction=sample_fraction, seed=42)
        return df

    def attach_nearest_city(
        self,
        df: DataFrame,
        cities_df: DataFrame,
        unique_row_col: str,
        lat_col: str = "lat",
        lon_col: str = "lon",
    ) -> DataFrame:
        df_rad = df.withColumn("_lat_rad", F.radians(F.col(lat_col))).withColumn(
            "_lon_rad", F.radians(F.col(lon_col))
        )
        w_dist = Window.partitionBy(unique_row_col).orderBy(F.col("_distance_km").asc())

        return (
            df_rad
            .crossJoin(F.broadcast(cities_df))
            .withColumn(
                "_distance_km",
                self.haversine_distance(
                    F.col("_lat_rad"),
                    F.col("_lon_rad"),
                    F.col("city_lat_rad"),
                    F.col("city_lon_rad"),
                ),
            )
            .withColumn("_rn", F.row_number().over(w_dist))
            .where(F.col("_rn") == 1)
            .drop("_lat_rad", "_lon_rad", "city_lat_rad", "city_lon_rad", "_distance_km", "_rn")
        )
