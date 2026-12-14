"""Builds the feature table and the split table from the gold table.
The notebooks sales_features and train_test_split call these functions. The model notebooks use get_split and get_features: they build
a table only if it does not exist or if there is new data."""
from pyspark.sql import Window
from pyspark.sql import functions as F

from settings import gold_name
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
    gold_table, oil_table = gold_name("gold_table"), required_param("oil_table")
    df = spark.table(gold_table)
    oil = spark.table(oil_table)
    df = add_past_sales(add_calendar_and_oil(df, oil))
    df = df.drop("id", "sales", "split")
    return load_table(df, [gold_table, oil_table], gold_name("feature_table"), primary_key="store_nbr, family, date TIMESERIES")


def create_split():
    """Build and save the split table. Always written, because train_start and train_end can change without new data.
    train_end = "latest": the last 16 days of the data are the test period, so the dates move with new data."""
    gold_table = gold_name("gold_table")
    df = spark.table(gold_table).select("store_nbr", "family", "date", "sales")
    train_end = required_param("train_end")
    if train_end == "latest":
        train_end = str(df.selectExpr("date_sub(max(date), 16)").first()[0])
    print("training until", train_end)
    df = split_by_date(df, required_param("train_start"), train_end)
    return load_table(df, [gold_table], gold_name("split_table"), always=True)


def table_or_create(table, sources, create):
    """Use the table if it exists and is up to date. Build it if it does not exist or if a source has newer data.
    table: job parameter with the table name. sources: names of the tables it is built from. create: function that builds it"""
    name = gold_name(table)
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
    return table_or_create("split_table", [gold_name("gold_table")], create_split)


def get_features():
    return table_or_create("feature_table", [gold_name("gold_table"), required_param("oil_table")], create_features)
