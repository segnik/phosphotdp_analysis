# ================================================
# Batch Segment Nuclei & Measure ptdp-43 Nuclear Intensity for Multiple Images
# Analyzes both N/C ratio AND nuclear intensity separately
# Updated for ND2 files (multichannel, multi-Z)
# ================================================

from stardist.models import StarDist2D
from tensorflow.keras import backend as K
import numpy as np
from skimage import io, filters, morphology, measure, exposure
import pandas as pd
import matplotlib.pyplot as plt
import os, glob
from scipy.stats import ttest_ind, mannwhitneyu
import seaborn as sns
import nd2
import math

# --- SETTINGS ---
MIN_AREA = 80
CYTO_DILATION = 5
PROB_THRESH = 0.4
NMS_THRESH = 0.3
TILE_SIZE = (2, 2)
DEAD_CELL_PERCENTILE = 90
CYTO_MIN_PIXELS = 100

SAVE_QC_OVERLAYS = True
QC_DIR = "qc_overlays"
os.makedirs(QC_DIR, exist_ok=True)
OUTPUT_SUMMARY_NC = "summary_mean_n_over_c_per_image.csv"
OUTPUT_SUMMARY_INTENSITY = "summary_mean_nuclear_intensity_per_image.csv"

# Clear session
K.clear_session()

# Define the folder path
folder_path = r"D:\Segni files\ptdp"

# Get all ND2 files
nd2_files = sorted(glob.glob(os.path.join(folder_path, "*.nd2")))

# Determine conditions based on filenames
conditions = []
for f in nd2_files:
    filename = os.path.basename(f)
    if "C9_PTDP" in filename or "C9" in filename:
        conditions.append("C9")
    elif "Iso_PTDP" in filename or "Isogenic" in filename or "Iso" in filename:
        conditions.append("Isogenic")
    else:
        raise ValueError(f"Cannot determine condition for: {filename}")

print(f"Found {len(nd2_files)} ND2 files: {conditions}")

all_results = []

print("Loading StarDist model...")
model = StarDist2D.from_pretrained('2D_versatile_fluo')

for i, (nd2_path, condition) in enumerate(zip(nd2_files, conditions)):
    print(f"\n--- Processing {i + 1}/{len(nd2_files)}: {os.path.basename(nd2_path)} ({condition}) ---")

    # Load ND2 file
    try:
        # Read ND2 file
        img = nd2.imread(nd2_path)

        # Handle different ND2 file structures
        if img.ndim == 4:  # Typical: (Z, C, Y, X)
            print(f"  Shape (Z,C,Y,X): {img.shape}")
            # Assuming channel 0 = DAPI, channel 1 = ptdp-43
            dapi_3d = img[:, 0, :, :]
            ptdp_3d = img[:, 1, :, :]
        elif img.ndim == 5:  # Sometimes: (T, Z, C, Y, X)
            print(f"  Shape (T,Z,C,Y,X): {img.shape}")
            # Take first time point
            dapi_3d = img[0, :, 0, :, :]
            ptdp_3d = img[0, :, 1, :, :]
        elif img.ndim == 3:  # Single channel or already projected?
            print(f"  Warning: 3D shape {img.shape}, assuming single channel")
            # Try to infer structure
            if img.shape[0] > img.shape[1]:  # Likely (Z, Y, X)
                dapi_3d = img
                ptdp_3d = img  # This might need adjustment
                print("  Assuming single channel DAPI only")
            else:
                raise ValueError(f"Unexpected 3D shape: {img.shape}")
        else:
            raise ValueError(f"Unsupported array shape: {img.shape}")

    except Exception as e:
        print(f"  Error reading ND2 file: {e}")
        continue

    # Create max projections
    dapi = np.max(dapi_3d, axis=0).astype(np.float32)
    ptdp = np.max(ptdp_3d, axis=0).astype(np.float32)

    print(f"  Projected DAPI shape: {dapi.shape}")
    print(f"  Projected ptdp shape: {ptdp.shape}")

    # Normalize each channel
    dapi = exposure.rescale_intensity(dapi, in_range='image', out_range=(0, 1))
    ptdp = exposure.rescale_intensity(ptdp, in_range='image', out_range=(0, 1))

    # Smooth DAPI for better segmentation
    dapi_smooth = filters.gaussian(dapi, sigma=1.0)

    # --- Nuclei segmentation (StarDist) ---
    labels, _ = model.predict_instances(
        dapi_smooth,
        prob_thresh=PROB_THRESH,
        nms_thresh=NMS_THRESH,
        n_tiles=TILE_SIZE
    )

    # Filter by area
    props = measure.regionprops_table(labels, properties=('label', 'area'))
    props_df = pd.DataFrame(props)
    small_labels = props_df.loc[props_df['area'] < MIN_AREA, 'label'].tolist()
    for lab in small_labels:
        labels[labels == lab] = 0
    labels = measure.label(labels > 0)

    # Remove dead/dying cells (high DAPI intensity)
    rp_dapi = measure.regionprops(labels, intensity_image=dapi)
    dapi_means = [r.mean_intensity for r in rp_dapi]
    if len(dapi_means) == 0:
        print("  No nuclei found.")
        continue

    dead_thresh = np.percentile(dapi_means, DEAD_CELL_PERCENTILE)
    dead_labels = {r.label for r in rp_dapi if r.mean_intensity > dead_thresh}
    clean_labels = labels.copy()
    clean_labels[np.isin(clean_labels, list(dead_labels))] = 0
    clean_labels = measure.label(clean_labels > 0)

    print(f"  Nuclei after filtering: {len(np.unique(clean_labels)) - 1}")

    # --- Measurement loop ---
    rp_clean = measure.regionprops(clean_labels, intensity_image=ptdp)
    rows = []

    for r in rp_clean:
        nuc_mask = clean_labels == r.label
        mean_nuc = float(r.mean_intensity)
        yx = r.centroid

        # Approximate cytoplasm by dilation
        dil = morphology.binary_dilation(nuc_mask, morphology.disk(CYTO_DILATION))
        cyt_mask = dil & (~nuc_mask)
        cyt_mask = cyt_mask & (clean_labels == 0)  # Exclude overlapping nuclei

        mean_cyt = np.nan
        if cyt_mask.sum() >= CYTO_MIN_PIXELS:
            mean_cyt = ptdp[cyt_mask].mean()

        # Compute N/C ratio
        n_over_c = mean_nuc / (mean_cyt + 1e-9) if not np.isnan(mean_cyt) else np.nan

        rows.append({
            'label': r.label,
            'centroid_y': yx[0],
            'centroid_x': yx[1],
            'mean_nuclear_ptdp': mean_nuc,
            'mean_cyt_ptdp': mean_cyt,
            'n_over_c': n_over_c,
            'line': condition,  # Use the determined condition
            'image_id': os.path.basename(nd2_path).replace('.nd2', '')
        })

    # Save per-image measurements
    df_img = pd.DataFrame(rows)
    output_csv = f"{os.path.basename(nd2_path).replace('.nd2', '')}_measurements.csv"
    df_img.to_csv(output_csv, index=False)
    print(f"  Saved measurements to: {output_csv}")

    # --- QC overlay ---
    if SAVE_QC_OVERLAYS and len(rows) > 0:
        plt.figure(figsize=(8, 8))
        plt.imshow(ptdp, cmap='gray')
        plt.contour(clean_labels > 0, colors='lime', linewidths=0.5)

        # Create a combined cytoplasm mask for visualization
        combined_cyt_mask = np.zeros_like(clean_labels, dtype=bool)
        for r in rp_clean:
            nuc_mask = clean_labels == r.label
            dil = morphology.binary_dilation(nuc_mask, morphology.disk(CYTO_DILATION))
            cyt_mask = dil & (~nuc_mask) & (clean_labels == 0)
            combined_cyt_mask = combined_cyt_mask | cyt_mask

        plt.contour(combined_cyt_mask, colors='orange', linewidths=0.3, alpha=0.5)
        plt.axis('off')
        plt.title(f"{os.path.basename(nd2_path)}\n{condition} - {len(rows)} cells")
        qc_filename = os.path.join(QC_DIR, os.path.basename(nd2_path).replace('.nd2', '_qc.png'))
        plt.savefig(qc_filename, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"  Saved QC overlay to: {qc_filename}")

    all_results.append(df_img)

# --- Combine and summarize ---
if not all_results:
    raise RuntimeError("No results collected. Check input files and segmentation.")

df_all = pd.concat(all_results, ignore_index=True)

# Filter valid, positive, non-outlier values
# For N/C ratio
df_all_nc = df_all.dropna(subset=['n_over_c']).copy()
df_all_nc = df_all_nc[df_all_nc['n_over_c'] > 0.5]   # Minimum reasonable ratio
df_all_nc = df_all_nc[df_all_nc['n_over_c'] < 50]    # Remove extreme outliers

# For nuclear intensity
df_all_int = df_all.dropna(subset=['mean_nuclear_ptdp']).copy()
# Remove outliers for intensity (outside 1-99th percentile for each group)
def remove_intensity_outliers(df, group_col='line', value_col='mean_nuclear_ptdp'):
    clean_dfs = []
    for group in df[group_col].unique():
        group_df = df[df[group_col] == group]
        lower = group_df[value_col].quantile(0.01)
        upper = group_df[value_col].quantile(0.99)
        clean_group = group_df[(group_df[value_col] >= lower) & (group_df[value_col] <= upper)]
        clean_dfs.append(clean_group)
    return pd.concat(clean_dfs, ignore_index=True)

df_all_int = remove_intensity_outliers(df_all_int)

print(f"\nTotal cells analyzed:")
print(f"  N/C ratio analysis: {len(df_all_nc)} cells")
print(f"  Nuclear intensity analysis: {len(df_all_int)} cells")

# Save per-image means for N/C ratio
df_img_mean_nc = df_all_nc.groupby(['image_id', 'line'])['n_over_c'].mean().reset_index()
df_img_mean_nc.rename(columns={'n_over_c': 'mean_n_over_c'}, inplace=True)
df_img_mean_nc.to_csv(OUTPUT_SUMMARY_NC, index=False)
print(f"Saved N/C ratio summary to: {OUTPUT_SUMMARY_NC}")

# Save per-image means for nuclear intensity
df_img_mean_int = df_all_int.groupby(['image_id', 'line'])['mean_nuclear_ptdp'].mean().reset_index()
df_img_mean_int.rename(columns={'mean_nuclear_ptdp': 'mean_nuclear_intensity'}, inplace=True)
df_img_mean_int.to_csv(OUTPUT_SUMMARY_INTENSITY, index=False)
print(f"Saved nuclear intensity summary to: {OUTPUT_SUMMARY_INTENSITY}")

# =====================================================================
# ANALYSIS 1: N/C RATIO COMPARISON
# =====================================================================
print("\n" + "="*60)
print("ANALYSIS 1: NUCLEAR/CYTOPLASMIC RATIO")
print("="*60)

c9_vals_nc = df_img_mean_nc[df_img_mean_nc['line'] == 'C9']['mean_n_over_c']
iso_vals_nc = df_img_mean_nc[df_img_mean_nc['line'] == 'Isogenic']['mean_n_over_c']

t_stat_nc, p_val_nc = (np.nan, np.nan)
if len(c9_vals_nc) > 1 and len(iso_vals_nc) > 1:
    t_stat_nc, p_val_nc = ttest_ind(c9_vals_nc, iso_vals_nc, equal_var=False)
    u_stat_nc, p_val_mw_nc = mannwhitneyu(c9_vals_nc, iso_vals_nc)

print(f"T-test: t = {t_stat_nc:.3f}, p = {p_val_nc:.4g}")
print(f"Mann-Whitney U: p = {p_val_mw_nc:.4g}")

# --- Determine significance stars for N/C ---
if p_val_nc < 0.0001:
    sig_stars_nc = "****"
elif p_val_nc < 0.001:
    sig_stars_nc = "***"
elif p_val_nc < 0.01:
    sig_stars_nc = "**"
elif p_val_nc < 0.05:
    sig_stars_nc = "*"
else:
    sig_stars_nc = ""

# --- Plot 1: N/C Ratio Bar Plot ---
fig1, (ax1_nc, ax2_nc) = plt.subplots(1, 2, figsize=(12, 5))

# Calculate statistics for N/C
c9_mean_nc = df_img_mean_nc[df_img_mean_nc['line'] == 'C9']['mean_n_over_c'].mean()
c9_std_nc = df_img_mean_nc[df_img_mean_nc['line'] == 'C9']['mean_n_over_c'].std()
iso_mean_nc = df_img_mean_nc[df_img_mean_nc['line'] == 'Isogenic']['mean_n_over_c'].mean()
iso_std_nc = df_img_mean_nc[df_img_mean_nc['line'] == 'Isogenic']['mean_n_over_c'].std()

# Bar plot for N/C
x_nc = [0, 1]
heights_nc = [c9_mean_nc, iso_mean_nc]
yerr_nc = [c9_std_nc, iso_std_nc]

bars_nc = ax1_nc.bar(x_nc, heights_nc, yerr=yerr_nc,
                     color=['lightblue', 'lightcoral'],
                     edgecolor='black', capsize=5, width=0.5)

# Add individual data points for N/C
for i, line in enumerate(['C9', 'Isogenic']):
    group_data = df_img_mean_nc[df_img_mean_nc['line'] == line]['mean_n_over_c']
    jittered_x = np.random.normal(x_nc[i], 0.05, size=len(group_data))
    ax1_nc.scatter(jittered_x, group_data, color=['darkblue', 'darkred'][i],
                   s=50, edgecolor='black', zorder=3)

ax1_nc.set_xticks(x_nc)
ax1_nc.set_xticklabels(['C9', 'Isogenic'])
ax1_nc.set_ylabel("Mean Nuclear/Cytoplasmic ptdp-43 Ratio")
ax1_nc.set_title("A) N/C Ratio Comparison")
ax1_nc.set_yscale('log')
ax1_nc.grid(True, linestyle='--', alpha=0.5)

# Add significance annotation for N/C
if not np.isnan(p_val_nc):
    p_text_nc = f"p = {p_val_nc:.4f}" if p_val_nc >= 0.0001 else "p < 0.0001"
    y_max_nc = max(heights_nc)
    ax1_nc.plot([0, 1], [y_max_nc * 1.1, y_max_nc * 1.1], 'k-', lw=1.5)
    ax1_nc.text(0.5, y_max_nc * 1.12, f"{sig_stars_nc}\n{p_text_nc}",
               ha='center', va='bottom', fontsize=10, fontweight='bold', linespacing=1.5)

# N/C summary table
summary_nc = pd.DataFrame({
    'Group': ['C9', 'Isogenic'],
    'Mean N/C Ratio': [f"{c9_mean_nc:.3f}", f"{iso_mean_nc:.3f}"],
    'SD': [f"{c9_std_nc:.3f}", f"{iso_std_nc:.3f}"],
    'n (images)': [len(c9_vals_nc), len(iso_vals_nc)],
    'n (cells)': [len(df_all_nc[df_all_nc['line']=='C9']),
                  len(df_all_nc[df_all_nc['line']=='Isogenic'])]
})

# Create a table for N/C
ax2_nc.axis('tight')
ax2_nc.axis('off')
table_nc = ax2_nc.table(cellText=summary_nc.values,
                       colLabels=summary_nc.columns,
                       cellLoc='center',
                       loc='center',
                       bbox=[0.1, 0.1, 0.9, 0.8])
table_nc.auto_set_font_size(False)
table_nc.set_fontsize(9)
table_nc.scale(1.2, 1.5)
ax2_nc.set_title("B) N/C Ratio Statistics")

plt.tight_layout()
plt.savefig("nc_ratio_analysis.png", dpi=300, bbox_inches='tight')
plt.show()

# =====================================================================
# ANALYSIS 2: NUCLEAR INTENSITY COMPARISON
# =====================================================================
print("\n" + "="*60)
print("ANALYSIS 2: NUCLEAR INTENSITY")
print("="*60)

c9_vals_int = df_img_mean_int[df_img_mean_int['line'] == 'C9']['mean_nuclear_intensity']
iso_vals_int = df_img_mean_int[df_img_mean_int['line'] == 'Isogenic']['mean_nuclear_intensity']

t_stat_int, p_val_int = (np.nan, np.nan)
if len(c9_vals_int) > 1 and len(iso_vals_int) > 1:
    t_stat_int, p_val_int = ttest_ind(c9_vals_int, iso_vals_int, equal_var=False)
    u_stat_int, p_val_mw_int = mannwhitneyu(c9_vals_int, iso_vals_int)

print(f"T-test: t = {t_stat_int:.3f}, p = {p_val_int:.4g}")
print(f"Mann-Whitney U: p = {p_val_mw_int:.4g}")

# --- Determine significance stars for intensity ---
if p_val_int < 0.0001:
    sig_stars_int = "****"
elif p_val_int < 0.001:
    sig_stars_int = "***"
elif p_val_int < 0.01:
    sig_stars_int = "**"
elif p_val_int < 0.05:
    sig_stars_int = "*"
else:
    sig_stars_int = ""

# --- Plot 2: Nuclear Intensity Bar Plot ---
fig2, (ax1_int, ax2_int) = plt.subplots(1, 2, figsize=(12, 5))

# Calculate statistics for intensity
c9_mean_int = df_img_mean_int[df_img_mean_int['line'] == 'C9']['mean_nuclear_intensity'].mean()
c9_std_int = df_img_mean_int[df_img_mean_int['line'] == 'C9']['mean_nuclear_intensity'].std()
iso_mean_int = df_img_mean_int[df_img_mean_int['line'] == 'Isogenic']['mean_nuclear_intensity'].mean()
iso_std_int = df_img_mean_int[df_img_mean_int['line'] == 'Isogenic']['mean_nuclear_intensity'].std()

# Bar plot for intensity
x_int = [0, 1]
heights_int = [c9_mean_int, iso_mean_int]
yerr_int = [c9_std_int, iso_std_int]

bars_int = ax1_int.bar(x_int, heights_int, yerr=yerr_int,
                       color=['lightblue', 'lightcoral'],
                       edgecolor='black', capsize=5, width=0.5)

# Add individual data points for intensity
for i, line in enumerate(['C9', 'Isogenic']):
    group_data = df_img_mean_int[df_img_mean_int['line'] == line]['mean_nuclear_intensity']
    jittered_x = np.random.normal(x_int[i], 0.05, size=len(group_data))
    ax1_int.scatter(jittered_x, group_data, color=['darkblue', 'darkred'][i],
                    s=50, edgecolor='black', zorder=3)

ax1_int.set_xticks(x_int)
ax1_int.set_xticklabels(['C9', 'Isogenic'])
ax1_int.set_ylabel("Mean Nuclear ptdp-43 Intensity (AU)")
ax1_int.set_title("A) Nuclear Intensity Comparison")
ax1_int.grid(True, linestyle='--', alpha=0.5)

# Add significance annotation for intensity
if not np.isnan(p_val_int):
    p_text_int = f"p = {p_val_int:.4f}" if p_val_int >= 0.0001 else "p < 0.0001"
    y_max_int = max(heights_int)
    ax1_int.plot([0, 1], [y_max_int * 1.1, y_max_int * 1.1], 'k-', lw=1.5)
    ax1_int.text(0.5, y_max_int * 1.12, f"{sig_stars_int}\n{p_text_int}",
                ha='center', va='bottom', fontsize=10, fontweight='bold', linespacing=1.5)

# Intensity summary table
summary_int = pd.DataFrame({
    'Group': ['C9', 'Isogenic'],
    'Mean Intensity': [f"{c9_mean_int:.3f}", f"{iso_mean_int:.3f}"],
    'SD': [f"{c9_std_int:.3f}", f"{iso_std_int:.3f}"],
    'n (images)': [len(c9_vals_int), len(iso_vals_int)],
    'n (cells)': [len(df_all_int[df_all_int['line']=='C9']),
                  len(df_all_int[df_all_int['line']=='Isogenic'])]
})

# Create a table for intensity
ax2_int.axis('tight')
ax2_int.axis('off')
table_int = ax2_int.table(cellText=summary_int.values,
                         colLabels=summary_int.columns,
                         cellLoc='center',
                         loc='center',
                         bbox=[0.1, 0.1, 0.9, 0.8])
table_int.auto_set_font_size(False)
table_int.set_fontsize(9)
table_int.scale(1.2, 1.5)
ax2_int.set_title("B) Nuclear Intensity Statistics")

plt.tight_layout()
plt.savefig("nuclear_intensity_analysis.png", dpi=300, bbox_inches='tight')
plt.show()

# =====================================================================
# COMBINED FIGURE
# =====================================================================
print("\n" + "="*60)
print("COMBINED ANALYSIS")
print("="*60)

fig_combined, axes = plt.subplots(2, 2, figsize=(12, 10))

# Row 1: N/C Ratio
# Bar plot
bars_nc_comb = axes[0, 0].bar(x_nc, heights_nc, yerr=yerr_nc,
                              color=['lightblue', 'lightcoral'],
                              edgecolor='black', capsize=5, width=0.5)
for i, line in enumerate(['C9', 'Isogenic']):
    group_data = df_img_mean_nc[df_img_mean_nc['line'] == line]['mean_n_over_c']
    jittered_x = np.random.normal(x_nc[i], 0.05, size=len(group_data))
    axes[0, 0].scatter(jittered_x, group_data, color=['darkblue', 'darkred'][i],
                       s=40, edgecolor='black', zorder=3, alpha=0.7)
axes[0, 0].set_xticks(x_nc)
axes[0, 0].set_xticklabels(['C9', 'Isogenic'])
axes[0, 0].set_ylabel("N/C Ratio")
axes[0, 0].set_title("A) N/C Ratio")
axes[0, 0].set_yscale('log')
axes[0, 0].grid(True, linestyle='--', alpha=0.3)

# Add significance for N/C
if not np.isnan(p_val_nc):
    y_max_nc_comb = max(heights_nc)
    axes[0, 0].plot([0, 1], [y_max_nc_comb * 1.15, y_max_nc_comb * 1.15], 'k-', lw=1)
    axes[0, 0].text(0.5, y_max_nc_comb * 1.18, sig_stars_nc,
                   ha='center', va='bottom', fontsize=12, fontweight='bold')

# Violin plot for N/C
sns.violinplot(data=df_all_nc, x='line', y='n_over_c',
               inner='quartile', palette=['lightblue', 'lightcoral'],
               ax=axes[0, 1])
sns.stripplot(data=df_all_nc, x='line', y='n_over_c',
              color='black', size=2, jitter=True, alpha=0.5, ax=axes[0, 1])
axes[0, 1].set_ylabel("N/C Ratio (all cells)")
axes[0, 1].set_title("B) N/C Distribution")
axes[0, 1].set_yscale('log')
axes[0, 1].grid(True, linestyle='--', alpha=0.3)

# Row 2: Nuclear Intensity
# Bar plot
bars_int_comb = axes[1, 0].bar(x_int, heights_int, yerr=yerr_int,
                               color=['lightblue', 'lightcoral'],
                               edgecolor='black', capsize=5, width=0.5)
for i, line in enumerate(['C9', 'Isogenic']):
    group_data = df_img_mean_int[df_img_mean_int['line'] == line]['mean_nuclear_intensity']
    jittered_x = np.random.normal(x_int[i], 0.05, size=len(group_data))
    axes[1, 0].scatter(jittered_x, group_data, color=['darkblue', 'darkred'][i],
                       s=40, edgecolor='black', zorder=3, alpha=0.7)
axes[1, 0].set_xticks(x_int)
axes[1, 0].set_xticklabels(['C9', 'Isogenic'])
axes[1, 0].set_ylabel("Nuclear Intensity (AU)")
axes[1, 0].set_title("C) Nuclear Intensity")
axes[1, 0].grid(True, linestyle='--', alpha=0.3)

# Add significance for intensity
if not np.isnan(p_val_int):
    y_max_int_comb = max(heights_int)
    axes[1, 0].plot([0, 1], [y_max_int_comb * 1.15, y_max_int_comb * 1.15], 'k-', lw=1)
    axes[1, 0].text(0.5, y_max_int_comb * 1.18, sig_stars_int,
                   ha='center', va='bottom', fontsize=12, fontweight='bold')

# Violin plot for intensity
sns.violinplot(data=df_all_int, x='line', y='mean_nuclear_ptdp',
               inner='quartile', palette=['lightblue', 'lightcoral'],
               ax=axes[1, 1])
sns.stripplot(data=df_all_int, x='line', y='mean_nuclear_ptdp',
              color='black', size=2, jitter=True, alpha=0.5, ax=axes[1, 1])
axes[1, 1].set_ylabel("Nuclear Intensity (all cells)")
axes[1, 1].set_title("D) Intensity Distribution")
axes[1, 1].grid(True, linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig("combined_analysis.png", dpi=300, bbox_inches='tight')
plt.show()

# =====================================================================
# EFFECT SIZE CALCULATIONS
# =====================================================================
print("\n" + "="*60)
print("EFFECT SIZE ANALYSIS")
print("="*60)

# Cohen's d for N/C ratio
s_pooled_nc = math.sqrt(((len(c9_vals_nc) - 1) * c9_std_nc**2 +
                        (len(iso_vals_nc) - 1) * iso_std_nc**2) /
                        (len(c9_vals_nc) + len(iso_vals_nc) - 2))
cohen_d_nc = (iso_mean_nc - c9_mean_nc) / s_pooled_nc

print("N/C RATIO:")
print(f"  Pooled SD: {s_pooled_nc:.3f}")
print(f"  Cohen's d: {cohen_d_nc:.3f}")
print(f"  Interpretation: {'Small' if abs(cohen_d_nc) < 0.5 else 'Medium' if abs(cohen_d_nc) < 0.8 else 'Large'} effect size")

# Cohen's d for nuclear intensity
s_pooled_int = math.sqrt(((len(c9_vals_int) - 1) * c9_std_int**2 +
                         (len(iso_vals_int) - 1) * iso_std_int**2) /
                         (len(c9_vals_int) + len(iso_vals_int) - 2))
cohen_d_int = (iso_mean_int - c9_mean_int) / s_pooled_int

print("\nNUCLEAR INTENSITY:")
print(f"  Pooled SD: {s_pooled_int:.3f}")
print(f"  Cohen's d: {cohen_d_int:.3f}")
print(f"  Interpretation: {'Small' if abs(cohen_d_int) < 0.5 else 'Medium' if abs(cohen_d_int) < 0.8 else 'Large'} effect size")

# Save effect size summary
effect_size_df = pd.DataFrame({
    'Metric': ['N/C Ratio', 'Nuclear Intensity'],
    'Cohen_d': [cohen_d_nc, cohen_d_int],
    'Pooled_SD': [s_pooled_nc, s_pooled_int],
    'C9_Mean': [c9_mean_nc, c9_mean_int],
    'Isogenic_Mean': [iso_mean_nc, iso_mean_int],
    'p_value': [p_val_nc, p_val_int]
})
effect_size_df.to_csv("effect_size_summary.csv", index=False)
print(f"\nSaved effect size summary to: effect_size_summary.csv")

# --- Save full datasets ---
df_all.to_csv("all_cells_measurements.csv", index=False)
print(f"\nSaved all cell measurements to: all_cells_measurements.csv")

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)
print(f"Generated outputs:")
print(f"  1. nc_ratio_analysis.png - N/C ratio bar plot with statistics")
print(f"  2. nuclear_intensity_analysis.png - Intensity bar plot with statistics")
print(f"  3. combined_analysis.png - Combined 2x2 panel figure")
print(f"  4. summary_mean_n_over_c_per_image.csv - N/C ratio per image")
print(f"  5. summary_mean_nuclear_intensity_per_image.csv - Intensity per image")
print(f"  6. effect_size_summary.csv - Effect size calculations")
print(f"  7. all_cells_measurements.csv - Complete cell-level data")
print(f"  8. qc_overlays/ - Quality control images for each file")