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
logger = logging.getLogger("friends_recommendations")


class FriendsRecommendationsBuilder(GeoAnalyticsBase):
    """Построение витрины рекомендаций друзей."""

    MAX_DISTANCE_KM = 1.0

    def build(self, events_df: DataFrame) -> DataFrame:
        cities_df = self.load_cities()

        msgs_coords = (
            events_df
            .where((F.col("event_type") == "message") & F.col("lat").isNotNull() & F.col("lon").isNotNull())
            .select(
                F.col("event.message_from").cast("long").alias("user_id"),
                F.coalesce(F.col("event.message_ts"), F.col("event.datetime")).cast("timestamp").alias("event_ts"),
                F.col("lat"),
                F.col("lon"),
            )
            .where(F.col("user_id").isNotNull() & F.col("event_ts").isNotNull())
        )

        w_last_pos = Window.partitionBy("user_id").orderBy(F.col("event_ts").desc())
        latest_msgs = (
            msgs_coords
            .withColumn("rn", F.row_number().over(w_last_pos))
            .where(F.col("rn") == 1)
            .drop("rn")
        )

        user_latest_pos = (
            self.attach_nearest_city(latest_msgs, cities_df, unique_row_col="user_id")
            .select(
                "user_id",
                F.radians(F.col("lat")).alias("lat_rad"),
                F.radians(F.col("lon")).alias("lon_rad"),
                "zone_id",
                "timezone",
            )
            .cache()
        )

        subs = (
            events_df
            .where(F.col("event_type") == "subscription")
            .select(
                F.coalesce(F.col("event.subscription_user"), F.col("event.user")).cast("long").alias("user_id"),
                F.col("event.subscription_channel").cast("long").alias("channel_id"),
            )
            .where(F.col("user_id").isNotNull() & F.col("channel_id").isNotNull())
            .distinct()
        )

        candidates = (
            subs.alias("s1")
            .join(
                subs.alias("s2"),
                (F.col("s1.channel_id") == F.col("s2.channel_id")) & (F.col("s1.user_id") < F.col("s2.user_id")),
                how="inner",
            )
            .select(
                F.col("s1.user_id").alias("user_left"),
                F.col("s2.user_id").alias("user_right"),
            )
            .distinct()
        )

        existing_chats = (
            events_df
            .where((F.col("event_type") == "message") & F.col("event.message_to").isNotNull())
            .select(
                F.least(F.col("event.message_from").cast("long"), F.col("event.message_to").cast("long")).alias("user_left"),
                F.greatest(F.col("event.message_from").cast("long"), F.col("event.message_to").cast("long")).alias("user_right"),
            )
            .where(F.col("user_left").isNotNull() & F.col("user_right").isNotNull())
            .distinct()
        )

        new_candidates = candidates.join(existing_chats, on=["user_left", "user_right"], how="left_anti")

        return (
            new_candidates
            .join(
                user_latest_pos.select(
                    F.col("user_id").alias("user_left"),
                    F.col("lat_rad").alias("lat_left"),
                    F.col("lon_rad").alias("lon_left"),
                    F.col("zone_id"),
                    F.col("timezone"),
                ),
                on="user_left",
                how="inner",
            )
            .join(
                user_latest_pos.select(
                    F.col("user_id").alias("user_right"),
                    F.col("lat_rad").alias("lat_right"),
                    F.col("lon_rad").alias("lon_right"),
                ),
                on="user_right",
                how="inner",
            )
            .withColumn(
                "users_distance_km",
                self.haversine_distance(
                    F.col("lat_left"),
                    F.col("lon_left"),
                    F.col("lat_right"),
                    F.col("lon_right"),
                ),
            )
            .where(F.col("users_distance_km") <= self.MAX_DISTANCE_KM)
            .withColumn("processed_dttm", F.current_timestamp())
            .withColumn("local_time", F.from_utc_timestamp(F.col("processed_dttm"), F.col("timezone")))
            .select("user_left", "user_right", "processed_dttm", "zone_id", "local_time")
        )


def main(
    end_date: str,
    depth_days: int,
    events_path: str,
    geo_path: str,
    output_path: str,
    sample_fraction: Optional[float] = None,
) -> None:
    spark = SparkSession.builder.appName(f"FriendsRecommendations_{end_date}").getOrCreate()
    builder = FriendsRecommendationsBuilder(spark, events_path, geo_path)
    events_df = builder.load_events(end_date, depth_days, sample_fraction)
    mart_df = builder.build(events_df)

    target_dir = f"{output_path}/date={end_date}"
    logger.info("Writing friends_recommendations to %s", target_dir)
    mart_df.write.mode("overwrite").parquet(target_dir)
    logger.info("friends_recommendations successfully built")


if __name__ == "__main__":
    end_date_arg = sys.argv[1]
    depth_arg = int(sys.argv[2])
    events_arg = sys.argv[3]
    geo_arg = sys.argv[4]
    output_arg = sys.argv[5]
    sample_arg = float(sys.argv[6]) if len(sys.argv) > 6 else None
    main(end_date_arg, depth_arg, events_arg, geo_arg, output_arg, sample_arg)
