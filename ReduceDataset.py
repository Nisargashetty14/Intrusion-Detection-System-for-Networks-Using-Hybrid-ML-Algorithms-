import os
import pandas as pd

# Input file
input_file = r"C:\Users\nisar\OneDrive\Desktop\Major Dataset\cicids2019_cleaned.csv"

# Output folder
output_folder = r"C:\Users\nisar\Desktop\Cleaned_Datasets"
os.makedirs(output_folder, exist_ok=True)

# Output file path
output_file = os.path.join(output_folder, "cicids2019_new_cleaned.csv")
print("Full path for output file will be:", output_file)

# Remove old file if exists
if os.path.exists(output_file):
    os.remove(output_file)
    print("Old file removed:", output_file)

print(f"Processing {input_file} ...")

chunk_iter = pd.read_csv(
    input_file,
    low_memory=False,
    chunksize=50000,
    encoding="latin1",
    on_bad_lines="skip"
)

first_chunk = True
written_chunks = 0

for i, chunk in enumerate(chunk_iter, start=1):
    # Standardize column names (strip spaces, lowercase)
    chunk.columns = chunk.columns.str.strip()
    
    # Detect 'Label' column ignoring case
    label_cols = [col for col in chunk.columns if col.lower() == "label"]
    if not label_cols:
        print(f"❌ Chunk {i} skipped: 'Label' column missing")
        continue
    label_col = label_cols[0]

    # Drop rows with missing Label
    chunk = chunk.dropna(subset=[label_col])
    
    # Keep only numeric columns + Label
    numeric_cols = chunk.select_dtypes(include=['number']).columns.tolist()
    cols_to_keep = numeric_cols + [label_col]
    chunk = chunk[cols_to_keep]

    # Write chunk to CSV
    if first_chunk:
        chunk.to_csv(output_file, mode="w", index=False)
        first_chunk = False
    else:
        chunk.to_csv(output_file, mode="a", index=False, header=False)

    written_chunks += 1
    print(f"✅ Chunk {i} processed, rows kept: {len(chunk)}")

if written_chunks > 0:
    print("✅ Final cleaned dataset saved as:", output_file)
else:
    print("❌ No chunks were written. Check if 'Label' column exists in your CSV.")
