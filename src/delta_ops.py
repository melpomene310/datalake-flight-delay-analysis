from deltalake import DeltaTable
from config import PREPROCESSED_PATH


def optimize_table():
    dt = DeltaTable(PREPROCESSED_PATH)
    dt.optimize.compact()


def zorder_table():
    dt = DeltaTable(PREPROCESSED_PATH)
    dt.optimize.z_order(["Origin", "Dest", "Operating_Airline"])


def time_travel():
    print("Reading historical version...")
    dt = DeltaTable(PREPROCESSED_PATH, version=0)
    df = dt.to_pandas()
    print(df.head())


if __name__ == "__main__":
    optimize_table()
    zorder_table()
    time_travel()