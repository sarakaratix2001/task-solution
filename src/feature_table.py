"""Builds the feature table and the split table from the gold table.
The notebooks sales_features and train_test_split call these functions. The model notebooks use get_split and get_features: they build
a table only if it does not exist or if there is new data."""
from pyspark.sql import Window
from pyspark.sql import functions as F

from settings import table_name
from utils import add_fourier, fill_oil, lag_days, last_write, load_table, required_param, spark, split_by_date


def add_calendar_and_oil(df, oil):
    df = df.withColumn("month", F.month("date"))
    df = df.withColumn("day_of_month", F.dayofmonth("date"))
    df = df.withColumn("days_since_start", F.datediff("date", F.lit("2013-01-01")))

    # seasons as sin and cos waves, for the base model
    df = add_fourier(df, "week", "weekday(date) / 7", pairs=3)
    df = add_fourier(df, "month", "day(date) / day(last_day(date))", pairs=2)
    df = add_fourier(df, "year", "days_since_start / 365.25", pairs=2)
    df = df.withColumn("is_new_year", (F.dayofyear("date") == 1).cast("int"))         # all stores closed

    # true/false -> 1/0
    flags = ["is_weekend", "is_payday", "is_national_holiday", "is_regional_holiday", "is_local_holiday",
             "is_event", "is_earthquake", "is_work_day"]
    for flag in flags:
        df = df.withColumn(flag, F.col(flag).cast("int"))

    # oil has no price on weekends: fill the gaps first, then shift by 16 days
    oil = fill_oil(oil).select("date", "dcoilwtico")
    oil = lag_days(oil, "dcoilwtico", "oil_lag_16", days=16)
    df = df.drop("oil_lag_16").join(oil, "date", "left")
    return df


def add_past_sales(df):
    """All features from past sales are at least 16 days old, because the forecast is 16 days long.
    The windows count days, not rows, because 25 December is missing in the data."""
    series = Window.partitionBy("store_nbr", "family").orderBy("days_since_start")
    last_7 = series.rangeBetween(-22, -16)
    last_28 = series.rangeBetween(-43, -16)
    last_91 = series.rangeBetween(-106, -16)

    # same weekday, 3 to 6 weeks ago
    for lag in [21, 28, 35, 42]:
        df = df.withColumn(f"sales_lag_{lag}", F.first("sales").over(series.rangeBetween(-lag, -lag)))

    df = df.withColumn("sales_avg_7", F.avg("sales").over(last_7))
    df = df.withColumn("sales_avg_28", F.avg("sales").over(last_28))
    df = df.withColumn("sales_avg_91", F.avg("sales").over(last_91))
    df = df.withColumn("sales_std_28", F.stddev("sales").over(last_28))
    df = df.withColumn("zero_share_28", F.avg(F.when(F.col("sales") == 0, 1).otherwise(0)).over(last_28))
    df = df.withColumn("onpromotion_avg_28", F.avg("onpromotion").over(last_28))

    # average of the 4 lags above
    weekday = Window.partitionBy("store_nbr", "family", "day_of_week").orderBy("days_since_start")
    df = df.withColumn("sales_weekday_avg", F.avg("sales").over(weekday.rangeBetween(-42, -21)))
    return df


def create_features():
    """Build and save the feature table. The primary key makes it a feature table in the Feature Store of Unity Catalog."""
    gold_table, oil_table = table_name("gold_table"), required_param("oil_table")
    df = spark.table(gold_table)
    oil = spark.table(oil_table)
    df = add_past_sales(add_calendar_and_oil(df, oil))
    df = df.drop("id", "sales", "split")
    return load_table(df, [gold_table, oil_table], table_name("feature_table"), primary_key="store_nbr, family, date TIMESERIES")


def create_split():
    """Build the fixed Kaggle-aligned 16-day holdout split and always save it."""
    gold_table = table_name("gold_table")
    df = spark.table(gold_table).select("store_nbr", "family", "date", "sales")
    source_check = df.agg(
        F.min("date").alias("start"),
        F.sum(F.when(F.col("sales").isNull() | (F.col("sales") < 0), 1).otherwise(0)).alias("invalid_sales"),
    ).first()
    source_start = source_check["start"]
    if str(source_start)[:10] != "2013-01-01":
        raise ValueError("the source history must start on 2013-01-01")
    # the EDA checks this too, but it is a separate job. So the training does not depend on it
    if source_check["invalid_sales"] > 0:
        raise ValueError("the gold table has empty or negative sales")
    duplicate_key = (df.groupBy("store_nbr", "family", "date").count()
                     .filter(F.col("count") > 1).limit(1).count())
    if duplicate_key > 0:
        raise ValueError("the gold table has more than one row per store, family and day")
    train_start = required_param("train_start")
    train_end = required_param("train_end")
    if (train_start, train_end) != ("2013-01-01", "2017-07-30"):
        raise ValueError("this experiment requires train_start=2013-01-01 and train_end=2017-07-30")
    print("training until", train_end)
    df = split_by_date(df, train_start, train_end)
    test_dates = (df.filter(F.col("split") == "test")
                  .agg(F.min("date").alias("start"), F.max("date").alias("end"),
                       F.countDistinct("date").alias("days"))
                  .first())
    if (str(test_dates["start"])[:10], str(test_dates["end"])[:10], test_dates["days"]) != ("2017-07-31", "2017-08-15", 16):
        raise ValueError("the holdout must be exactly 2017-07-31 through 2017-08-15 (16 days)")
    expected_series = df.select("store_nbr", "family").distinct().count()
    daily_coverage = (df.filter(F.col("split") == "test").groupBy("date")
                     .agg(F.countDistinct(F.struct("store_nbr", "family")).alias("series"))
                     .collect())
    if len(daily_coverage) != 16 or any(row["series"] != expected_series for row in daily_coverage):
        raise ValueError("every holdout date must contain every store-family series")
    return load_table(df, [gold_table], table_name("split_table"), always=True)


def table_or_create(table, sources, create):
    """Use the table if it exists and is up to date. Build it if it does not exist or if a source has newer data.
    table: job parameter with the table name. sources: names of the tables it is built from. create: function that builds it"""
    name = table_name(table)
    written = last_write(name)
    if written is None:
        print(name, "does not exist: it is built now")
        create()
    elif any(last_write(source) > written for source in sources):
        print(name, "is older than its sources: it is built again with the new data")
        create()
    else:
        print(name, "is up to date: it is used as it is")
    return spark.table(name)


def get_split():
    return table_or_create("split_table", [table_name("gold_table")], create_split)


def get_features():
    return table_or_create("feature_table", [table_name("gold_table"), required_param("oil_table")], create_features)
