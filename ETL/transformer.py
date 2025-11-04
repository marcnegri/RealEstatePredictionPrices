import polars as pl



def csv_to_parquet():
    try:
        # Read the CSV file
        df = pl.read_csv('../resources/mutations.csv')

        df.write_parquet(
            '../resources/mutations.parquet',
            compression='snappy',  # or 'gzip', 'lzo', 'brotli', etc.
            use_pyarrow=True      # recommended for best performance
        )
    except () as e:
        print(f"Error loading table : {e}")

if __name__ == '__main__':
    csv_to_parquet()