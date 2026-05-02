import os
import polars as pl
from deltalake import write_deltalake, DeltaTable
from config import RAW_DATA_PATH, PREPROCESSED_PATH
from logger import get_logger

logger = get_logger("silver", "silver.log")

def transform():
    logger.info("Starting Silver stage...")
    lf = pl.scan_delta(RAW_DATA_PATH)

    lf = lf.rename({c: c.strip() for c in lf.collect_schema().names()})

    logger.info("Applying filters and feature engineering")
    
    lf = lf.filter(pl.col("Cancelled") == 0)
    lf = lf.filter(pl.col("ArrDelay").is_not_null())

    lf = lf.with_columns(
        pl.col("FlightDate")
        .str.strptime(pl.Date, "%Y-%m-%d")
        .alias("FlightDate")
    )

    lf = lf.with_columns([
        pl.col("ArrDelay").clip(-60, 300),
        pl.col("DepDelay").clip(-60, 300),

        (pl.col("CRSDepTime") // 100).alias("hour"),

        pl.col("FlightDate").dt.weekday().alias("day_of_week"),

        pl.when(pl.col("Month").is_in([12, 1, 2]))
        .then(pl.lit("winter"))
        .when(pl.col("Month").is_in([3, 4, 5]))
        .then(pl.lit("spring"))
        .when(pl.col("Month").is_in([6, 7, 8]))
        .then(pl.lit("summer"))
        .otherwise(pl.lit("autumn"))
        .alias("season"),

        (pl.col("Origin") + "-" + pl.col("Dest")).alias("route")
    ])

    lf = lf.select([
        "FlightDate", "Year", "Month",
        "Origin", "Dest",
        "Operating_Airline",
        "ArrDelay", "DepDelay",
        "hour", "day_of_week", "season", "route"
    ])

    logger.info("\n=== QUERY PLAN ===")
    logger.info(lf.explain(optimized=True))

    logger.info("Collecting lazy frame")
    result = lf.collect(streaming=True)

    logger.info(f"Rows after processing: {len(result)}")

    if not os.path.exists(PREPROCESSED_PATH):
        os.makedirs(PREPROCESSED_PATH, exist_ok=True)

        logger.info("Creating new Delta table...")
        write_deltalake(
            PREPROCESSED_PATH,
            result.to_arrow(),
            mode="overwrite",
            partition_by=["Year", "Month"]
        )
    else:
        logger.info("Running MERGE...")
        dt = DeltaTable(PREPROCESSED_PATH)
        (
            dt.merge(
                source=result.to_arrow(),
                predicate="""
                    target.FlightDate = source.FlightDate AND
                    target.Origin = source.Origin AND
                    target.Dest = source.Dest AND
                    target.Operating_Airline = source.Operating_Airline
                """,
                source_alias="source",
                target_alias="target"
            )
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute()
        )

if __name__ == "__main__":
    transform()