import pandas as pd


def prepare_capetown_grid(grid_path: str, ct_path: str, ward_id_len: int = 3):
    """
    Load and merge grid + CT data, compute grid indices (x_idx, y_idx).
    Returns:
        mesh_df: DataFrame with columns including 'x_idx' and 'y_idx'.
        width:   Grid width (max x_idx + 1).
        height:  Grid height (max y_idx + 1).
    """
    # 1) Load data
    grid_df = pd.read_csv(grid_path)
    ct_df = pd.read_csv(ct_path)

    # 2) Derive ward_id and filter
    grid_df['ward_id'] = grid_df['WARD_ID'].astype(str).str[-ward_id_len:].astype(int)
    # ◀ only keep wards 57 & 79
    grid_df = grid_df[grid_df['ward_id'].isin([57, 79])]
    ct_df = ct_df[ct_df['ward_id'].isin([57, 79])]
    filtered = grid_df.merge(ct_df[['ward_id']], on='ward_id', how='inner')

    # 3) Merge CT attributes
    merged = filtered.merge(ct_df, on='ward_id', how='left', validate='many_to_one')
    merged = merged.drop(columns=['WARD_ID'])

    # 4) Compute grid indices (ensure 'X' and 'Y' columns exist)
    if 'X' not in merged.columns or 'Y' not in merged.columns:
        raise ValueError("Input CSV must contain 'X' and 'Y' columns for coordinates.")

    # Normalize coordinates to start at 0
    merged['x_idx'] = merged['X'] - merged['X'].min()
    merged['y_idx'] = merged['Y'] - merged['Y'].min()

    # Calculate grid dimensions
    width = int(merged['x_idx'].max() + 1)
    height = int(merged['y_idx'].max() + 1)

    return merged, width, height
