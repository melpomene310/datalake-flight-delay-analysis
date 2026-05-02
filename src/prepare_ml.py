import os
import polars as pl
from deltalake import write_deltalake
from config import PREPROCESSED_PATH, ML_PATH
from logger import get_logger

logger = get_logger("gold", "gold.log")

def prepare_ml():
    lf = pl.scan_delta(PREPROCESSED_PATH)

    logger.info("Create aggregations...")
    agg = (
        lf
        .group_by(["Origin", "Operating_Airline", "hour", "season"])
        .agg([
            pl.mean("ArrDelay").alias("avg_delay"),
            pl.count().alias("num_flights")
        ])
    ).collect()

    os.makedirs(ML_PATH, exist_ok=True)

    write_deltalake(
        f"{ML_PATH}/aggregates",
        agg.to_pandas(),
        mode="overwrite"
    )

    logger.info("Create feature table...")
    features = (
        lf
        .with_columns([
            (pl.col("ArrDelay") > 15).alias("is_delayed")
        ])
    ).collect()

    write_deltalake(
        f"{ML_PATH}/features",
        features.to_pandas(),
        mode="overwrite"
    )

if __name__ == "__main__":
    prepare_ml()