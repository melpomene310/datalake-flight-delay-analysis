# Flight Delay Lakehouse

## How to Run

Build and run the full pipeline:

```bash
docker-compose up --build
```

This will sequentially execute:

- Bronze (data loading)
- Silver (preprocessing)
- Gold (aggregations + feature table)
- ML (model training + MLflow logging)

## Maintenance & Delta Optimizations

To run Delta Lake optimizations:
```bash
docker-compose run lakehouse_maintenance
```

## Logs

Logs for each pipeline stage are stored in:

```
logs/
  bronze.log
  silver.log
  ml.log
```

## MLflow UI

After running the pipeline, open:

`http://localhost:5000`

There you can find:
- experiments
- metrics
- models
- artifacts (plots)

## .explain()
Output:
```
2026-05-02 19:40:36,063 [INFO] silver - simple π 12/12 ["FlightDate", "Year", "Month", ... 9 other columns]
  simple π 13/13 ["Year", "Month", "FlightDate", ... 10 other columns]
     WITH_COLUMNS:
     [col("FlightDate").dt.weekday().alias("day_of_week")] 
       WITH_COLUMNS:
       [col("FlightDate").str.strptime(["raise"]), col("ArrDelay").clip([dyn int: -60, dyn int: 300]), col("DepDelay").clip([dyn int: -60, dyn int: 300]), [(col("CRSDepTime")) // (100)].alias("hour"), when(col("Month").is_in([[12, 1, 2]])).then("winter").otherwise(when(col("Month").is_in([[3, 4, 5]])).then("spring").otherwise(when(col("Month").is_in([[6, 7, 8]])).then("summer").otherwise("autumn"))).alias("season"), col("Origin").str.concat_horizontal(["-", col("Dest")]).alias("route")] 
        SELECT [col("Year"), col("Month"), col("FlightDate"), col("Operating_Airline ").alias("Operating_Airline"), col("Origin"), col("Dest"), col("CRSDepTime"), col("DepDelay"), col("ArrDelay")]
          simple π 9/9 ["Year", "Month", "FlightDate", ... 6 other columns]
            Parquet SCAN [/app/lakehouse/raw/part-00000-af92497f-09b6-4de0-9497-2696f908fb64-c000.snappy.parquet]
            PROJECT 10/120 COLUMNS
            SELECTION: [(col("ArrDelay").is_not_null()) & ([(col("Cancelled")) == (0.0)])]
```