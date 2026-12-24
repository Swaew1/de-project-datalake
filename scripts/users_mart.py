import logging
import sys
from typing import Optional

from pyspark.sql import DataFrame, SparkSession, Window
import pyspark.sql.functions as F

from geo_utils import GeoAnalyticsBase

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("users_mart")


class UsersMartBuilder(GeoAnalyticsBase):
    """Построение аналитической витрины в разрезе пользователей."""

    def build(self, events_df: DataFrame) -> DataFrame:
        cities_df = self.load_cities()

        msgs = (
            events_df
            .where((F.col("event_type") == "message") & F.col("lat").isNotNull() & F.col("lon").isNotNull())
            .select(
                F.col("event.message_from").cast("long").alias("user_id"),
                F.col("event.message_id").alias("message_id"),
                F.coalesce(F.col("event.message_ts"), F.col("event.datetime")).cast("timestamp").alias("event_ts"),
                F.col("lat"),
                F.col("lon"),
            )
            .where(F.col("user_id").isNotNull() & F.col("event_ts").isNotNull())
        )

        msgs_city = self.attach_nearest_city(msgs, cities_df, unique_row_col="message_id").cache()

        w_last_msg = Window.partitionBy("user_id").orderBy(F.col("event_ts").desc())
        act_city_df = (
            msgs_city
            .withColumn("rn", F.row_number().over(w_last_msg))
            .where(F.col("rn") == 1)
            .select("user_id", F.col("city").alias("act_city"), "timezone")
        )

        all_user_events = (
            events_df
            .select(
                F.coalesce(
                    F.col("event.message_from"),
                    F.col("event.reaction_from"),
                    F.col("event.subscription_user"),
                    F.col("event.user"),
                ).cast("long").alias("user_id"),
                F.coalesce(F.col("event.message_ts"), F.col("event.datetime")).cast("timestamp").alias("event_ts"),
            )
            .where(F.col("user_id").isNotNull() & F.col("event_ts").isNotNull())
        )

        last_event_ts_df = all_user_events.groupBy("user_id").agg(F.max("event_ts").alias("last_event_ts"))

        w_asc = Window.partitionBy("user_id").orderBy(F.col("event_ts").asc())
        travels_df = (
            msgs_city
            .withColumn("prev_city", F.lag("city").over(w_asc))
            .where(F.col("prev_city").isNull() | (F.col("city") != F.col("prev_city")))
            .groupBy("user_id")
            .agg(F.collect_list("city").alias("travel_array"))
            .withColumn("travel_count", F.size("travel_array"))
        )

        daily_cities = (
            msgs_city
            .withColumn("event_date", F.to_date("event_ts"))
            .select("user_id", "city", "event_date")
            .distinct()
        )
        w_user_days = Window.partitionBy("user_id").orderBy("event_date")
        w_city_days = Window.partitionBy("user_id", "city").orderBy(F.col("event_date"))
        w_home_last = Window.partitionBy("user_id").orderBy(F.col("max_date").desc())

        home_city_df = (
            daily_cities
            .withColumn("island_id", F.row_number().over(w_user_days) - F.row_number().over(w_city_days))
            .groupBy("user_id", "city", "island_id")
            .agg(F.min("event_date").alias("min_date"), F.max("event_date").alias("max_date"))
            .withColumn("days_diff", F.datediff("max_date", "min_date"))
            .where(F.col("days_diff") >= 27)
            .withColumn("rn", F.row_number().over(w_home_last))
            .where(F.col("rn") == 1)
            .select("user_id", F.col("city").alias("home_city"))
        )

        return (
            act_city_df
            .join(home_city_df, on="user_id", how="left")
            .join(travels_df, on="user_id", how="left")
            .join(last_event_ts_df, on="user_id", how="left")
            .withColumn("local_time", F.from_utc_timestamp(F.col("last_event_ts"), F.col("timezone")))
            .select("user_id", "act_city", "home_city", "travel_count", "travel_array", "local_time")
        )


def main(
    end_date: str,
    depth_days: int,
    events_path: str,
    geo_path: str,
    output_path: str,
    sample_fraction: Optional[float] = None,
) -> None:
    spark = SparkSession.builder.appName(f"UsersMart_{end_date}").getOrCreate()
    builder = UsersMartBuilder(spark, events_path, geo_path)
    events_df = builder.load_events(end_date, depth_days, sample_fraction)
    mart_df = builder.build(events_df)

    target_dir = f"{output_path}/date={end_date}"
    logger.info("Writing users_mart to %s", target_dir)
    mart_df.write.mode("overwrite").parquet(target_dir)
    logger.info("users_mart successfully built")


if __name__ == "__main__":
    end_date_arg = sys.argv[1]
    depth_arg = int(sys.argv[2])
    events_arg = sys.argv[3]
    geo_arg = sys.argv[4]
    output_arg = sys.argv[5]
    sample_arg = float(sys.argv[6]) if len(sys.argv) > 6 else None
    main(end_date_arg, depth_arg, events_arg, geo_arg, output_arg, sample_arg)
