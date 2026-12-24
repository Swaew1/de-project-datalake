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
logger = logging.getLogger("zones_mart")


class ZonesMartBuilder(GeoAnalyticsBase):
    """Построение аналитической витрины в разрезе географических зон."""

    def build(self, events_df: DataFrame) -> DataFrame:
        cities_df = self.load_cities()

        msgs_raw = (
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

        msgs_zoned = (
            self.attach_nearest_city(msgs_raw, cities_df, unique_row_col="message_id")
            .select("user_id", "zone_id", "event_ts")
            .cache()
        )

        w_last_msg = Window.partitionBy("user_id").orderBy(F.col("event_ts").desc())
        user_last_zone = (
            msgs_zoned
            .withColumn("rn", F.row_number().over(w_last_msg))
            .where(F.col("rn") == 1)
            .select("user_id", "zone_id")
        )

        ev_messages = msgs_zoned.select("zone_id", "event_ts", F.lit("message").alias("ev_type"))

        w_first_msg = Window.partitionBy("user_id").orderBy(F.col("event_ts").asc())
        ev_registrations = (
            msgs_zoned
            .withColumn("rn", F.row_number().over(w_first_msg))
            .where(F.col("rn") == 1)
            .select("zone_id", "event_ts", F.lit("user").alias("ev_type"))
        )

        ev_reactions = (
            events_df
            .where(F.col("event_type") == "reaction")
            .select(
                F.col("event.reaction_from").cast("long").alias("user_id"),
                F.col("event.datetime").cast("timestamp").alias("event_ts"),
            )
            .where(F.col("user_id").isNotNull() & F.col("event_ts").isNotNull())
            .join(user_last_zone, on="user_id", how="inner")
            .select("zone_id", "event_ts", F.lit("reaction").alias("ev_type"))
        )

        ev_subscriptions = (
            events_df
            .where(F.col("event_type") == "subscription")
            .select(
                F.coalesce(F.col("event.subscription_user"), F.col("event.user")).cast("long").alias("user_id"),
                F.col("event.datetime").cast("timestamp").alias("event_ts"),
            )
            .where(F.col("user_id").isNotNull() & F.col("event_ts").isNotNull())
            .join(user_last_zone, on="user_id", how="inner")
            .select("zone_id", "event_ts", F.lit("subscription").alias("ev_type"))
        )

        all_events = (
            ev_messages
            .unionByName(ev_registrations)
            .unionByName(ev_reactions)
            .unionByName(ev_subscriptions)
            .withColumn("month", F.trunc("event_ts", "month"))
            .withColumn("week", F.trunc("event_ts", "week"))
        )

        w_month_zone = Window.partitionBy("month", "zone_id")

        return (
            all_events
            .groupBy("month", "week", "zone_id")
            .agg(
                F.sum(F.when(F.col("ev_type") == "message", 1).otherwise(0)).alias("week_message"),
                F.sum(F.when(F.col("ev_type") == "reaction", 1).otherwise(0)).alias("week_reaction"),
                F.sum(F.when(F.col("ev_type") == "subscription", 1).otherwise(0)).alias("week_subscription"),
                F.sum(F.when(F.col("ev_type") == "user", 1).otherwise(0)).alias("week_user"),
            )
            .withColumn("month_message", F.sum("week_message").over(w_month_zone))
            .withColumn("month_reaction", F.sum("week_reaction").over(w_month_zone))
            .withColumn("month_subscription", F.sum("week_subscription").over(w_month_zone))
            .withColumn("month_user", F.sum("week_user").over(w_month_zone))
        )


def main(
    end_date: str,
    depth_days: int,
    events_path: str,
    geo_path: str,
    output_path: str,
    sample_fraction: Optional[float] = None,
) -> None:
    spark = SparkSession.builder.appName(f"ZonesMart_{end_date}").getOrCreate()
    builder = ZonesMartBuilder(spark, events_path, geo_path)
    events_df = builder.load_events(end_date, depth_days, sample_fraction)
    mart_df = builder.build(events_df)

    target_dir = f"{output_path}/date={end_date}"
    logger.info("Writing zones_mart to %s", target_dir)
    mart_df.write.mode("overwrite").parquet(target_dir)
    logger.info("zones_mart successfully built")


if __name__ == "__main__":
    end_date_arg = sys.argv[1]
    depth_arg = int(sys.argv[2])
    events_arg = sys.argv[3]
    geo_arg = sys.argv[4]
    output_arg = sys.argv[5]
    sample_arg = float(sys.argv[6]) if len(sys.argv) > 6 else None
    main(end_date_arg, depth_arg, events_arg, geo_arg, output_arg, sample_arg)
