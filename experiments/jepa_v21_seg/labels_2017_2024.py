"""Reader for the 2017-2024 video-level report labels (2026-12-21).
The file 2b_CathReport_HEMO_MHI_MERGED_2017-2024_VIDEO_LEVEL_with_status_and_split.parquet was deleted on 2026-12-21. Its 656,588 rows are kept in the
merged 2017-2025 V2 parquet, tagged status_source == "2017-2024_with_status_and_split". read() returns those rows, in file order."""
import pandas as pd, pyarrow.parquet as pq
DELETED = "/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2024_VIDEO_LEVEL_with_status_and_split.parquet"
MERGED = "/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2025_VIDEO_LEVEL_VASOVISION_with_split_status_DEEPCORO_JEPA_V2.parquet"
SOURCE, ROWS = "2017-2024_with_status_and_split", 656_588
def names(): return pq.ParquetFile(MERGED).schema_arrow.names
def read(columns):
    d = pd.read_parquet(MERGED, columns=list(columns), filters=[("status_source", "==", SOURCE)])
    if len(d) != ROWS: raise ValueError(f"{len(d)} rows with status_source == {SOURCE}, expected {ROWS}")
    return d.reset_index(drop=True)
