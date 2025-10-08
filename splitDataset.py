# split_large_dataset.py
import pandas as pd
from sklearn.model_selection import train_test_split

INPUT_FILE = r"C:\Users\nisar\OneDrive\Desktop\Major Dataset\cicids2019_cleaned.csv"
TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"
CHUNK_SIZE = 500_000   # adjust depending on RAM

def main():
    # Open files once in append mode
    train_writer = open(TRAIN_FILE, "w", encoding="utf-8", newline="")
    test_writer = open(TEST_FILE, "w", encoding="utf-8", newline="")

    reader = pd.read_csv(INPUT_FILE, chunksize=CHUNK_SIZE, low_memory=False)

    for i, chunk in enumerate(reader, 1):
        print(f"Processing chunk {i} ...")

        # Drop rows with NaN (cleaning step)
        chunk = chunk.dropna()

        if chunk.empty:
            print(f"⚠️ Skipping chunk {i}, all rows empty after NaN removal")
            continue

        # Detect label column
        label_col = "Label" if "Label" in chunk.columns else chunk.columns[-1]

        try:
            train_chunk, test_chunk = train_test_split(
                chunk, test_size=0.3, random_state=42, stratify=chunk[label_col]
            )
        except ValueError:
            # Fallback if stratify fails (e.g., only 1 class left in chunk)
            print(f"⚠️ Stratify failed on chunk {i}, falling back to random split")
            train_chunk, test_chunk = train_test_split(
                chunk, test_size=0.3, random_state=42
            )

        # Write header only for the first chunk
        header = (i == 1)
        train_chunk.to_csv(train_writer, header=header, index=False)
        test_chunk.to_csv(test_writer, header=header, index=False)

    train_writer.close()
    test_writer.close()

    print(f"✅ Done! Training set -> {TRAIN_FILE}")
    print(f"✅ Done! Testing set -> {TEST_FILE}")

if __name__ == "__main__":
    main()
