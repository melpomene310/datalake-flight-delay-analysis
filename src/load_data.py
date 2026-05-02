import os
import polars as pl
from deltalake import write_deltalake
from config import RAW_DATA_PATH
from logger import get_logger

logger = get_logger("bronze", "bronze.log")

def load_data():
    logger.info("Starting Bronze layer...")
    df = pl.read_csv("data/flight_data_2018_2024.csv")

    logger.info(f"Total rows loaded: {len(df)}")

    df = df.fill_null(0)

    years = df["Year"].unique().to_list()

    for year in sorted(years):
        logger.info(f"Processing year: {year}")

        batch = df.filter(pl.col("Year") == year)

        if batch.height == 0:
            logger.info(f"Skipping empty year {year}")
            continue
        
        os.makedirs(RAW_DATA_PATH, exist_ok=True)
        write_deltalake(
            RAW_DATA_PATH,
            batch.to_arrow(),
            mode="append"
        )


if __name__ == "__main__":
    load_data()