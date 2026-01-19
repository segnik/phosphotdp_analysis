# ================================================
# Batch Segment Nuclei & Measure ptdp-43 Intensity
# Analyzes N/C ratio, Nuclear intensity, AND Cytoplasmic intensity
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
OUTPUT_SUMMARY_NUC_INTENSITY = "summary_mean_nuclear_intensity_per_image.csv"
OUTPUT_SUMMARY_CYT_INTENSITY = "summary_mean_cytoplasmic_intensity_per_image.csv"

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
df_all_nuc = df_all.dropna(subset=['mean_nuclear_ptdp']).copy()

# For cytoplasmic intensity - only keep cells with valid cytoplasmic measurements
df_all_cyt = df_all.dropna(subset=['mean_cyt_ptdp']).copy()

# Remove outliers for each intensity measure (outside 1-99th percentile for each group)
def remove_intensity_outliers(df, group_col='line', value_col='mean_nuclear_ptdp'):
    clean_dfs = []
    for group in df[group_col].unique():
        group_df = df[df[group_col] == group]
        lower = group_df[value_col].quantile(0.01)
        upper = group_df[value_col].quantile(0.99)
        clean_group = group_df[(group_df[value_col] >= lower) & (group_df[value_col] <= upper)]
        clean_dfs.append(clean_group)
    return pd.concat(clean_dfs, ignore_index=True)

df_all_nuc = remove_intensity_outliers(df_all_nuc, value_col='mean_nuclear_ptdp')
df_all_cyt = remove_intensity_outliers(df_all_cyt, value_col='mean_cyt_ptdp')

print(f"\nTotal cells analyzed:")
print(f"  N/C ratio analysis: {len(df_all_nc)} cells")
print(f"  Nuclear intensity analysis: {len(df_all_nuc)} cells")
print(f"  Cytoplasmic intensity analysis: {len(df_all_cyt)} cells")

# Save per-image means for N/C ratio
df_img_mean_nc = df_all_nc.groupby(['image_id', 'line'])['n_over_c'].mean().reset_index()
df_img_mean_nc.rename(columns={'n_over_c': 'mean_n_over_c'}, inplace=True)
df_img_mean_nc.to_csv(OUTPUT_SUMMARY_NC, index=False)
print(f"Saved N/C ratio summary to: {OUTPUT_SUMMARY_NC}")

# Save per-image means for nuclear intensity
df_img_mean_nuc = df_all_nuc.groupby(['image_id', 'line'])['mean_nuclear_ptdp'].mean().reset_index()
df_img_mean_nuc.rename(columns={'mean_nuclear_ptdp': 'mean_nuclear_intensity'}, inplace=True)
df_img_mean_nuc.to_csv(OUTPUT_SUMMARY_NUC_INTENSITY, index=False)
print(f"Saved nuclear intensity summary to: {OUTPUT_SUMMARY_NUC_INTENSITY}")

# Save per-image means for cytoplasmic intensity
df_img_mean_cyt = df_all_cyt.groupby(['image_id', 'line'])['mean_cyt_ptdp'].mean().reset_index()
df_img_mean_cyt.rename(columns={'mean_cyt_ptdp': 'mean_cytoplasmic_intensity'}, inplace=True)
df_img_mean_cyt.to_csv(OUTPUT_SUMMARY_CYT_INTENSITY, index=False)
print(f"Saved cytoplasmic intensity summary to: {OUTPUT_SUMMARY_CYT_INTENSITY}")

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

# =====================================================================
# ANALYSIS 2: NUCLEAR INTENSITY COMPARISON
# =====================================================================
print("\n" + "="*60)
print("ANALYSIS 2: NUCLEAR INTENSITY")
print("="*60)

c9_vals_nuc = df_img_mean_nuc[df_img_mean_nuc['line'] == 'C9']['mean_nuclear_intensity']
iso_vals_nuc = df_img_mean_nuc[df_img_mean_nuc['line'] == 'Isogenic']['mean_nuclear_intensity']

t_stat_nuc, p_val_nuc = (np.nan, np.nan)
if len(c9_vals_nuc) > 1 and len(iso_vals_nuc) > 1:
    t_stat_nuc, p_val_nuc = ttest_ind(c9_vals_nuc, iso_vals_nuc, equal_var=False)
    u_stat_nuc, p_val_mw_nuc = mannwhitneyu(c9_vals_nuc, iso_vals_nuc)

print(f"T-test: t = {t_stat_nuc:.3f}, p = {p_val_nuc:.4g}")
print(f"Mann-Whitney U: p = {p_val_mw_nuc:.4g}")

# --- Determine significance stars for nuclear intensity ---
if p_val_nuc < 0.0001:
    sig_stars_nuc = "****"
elif p_val_nuc < 0.001:
    sig_stars_nuc = "***"
elif p_val_nuc < 0.01:
    sig_stars_nuc = "**"
elif p_val_nuc < 0.05:
    sig_stars_nuc = "*"
else:
    sig_stars_nuc = ""

# =====================================================================
# ANALYSIS 3: CYTOPLASMIC INTENSITY COMPARISON
# =====================================================================
print("\n" + "="*60)
print("ANALYSIS 3: CYTOPLASMIC INTENSITY")
print("="*60)

c9_vals_cyt = df_img_mean_cyt[df_img_mean_cyt['line'] == 'C9']['mean_cytoplasmic_intensity']
iso_vals_cyt = df_img_mean_cyt[df_img_mean_cyt['line'] == 'Isogenic']['mean_cytoplasmic_intensity']

t_stat_cyt, p_val_cyt = (np.nan, np.nan)
if len(c9_vals_cyt) > 1 and len(iso_vals_cyt) > 1:
    t_stat_cyt, p_val_cyt = ttest_ind(c9_vals_cyt, iso_vals_cyt, equal_var=False)
    u_stat_cyt, p_val_mw_cyt = mannwhitneyu(c9_vals_cyt, iso_vals_cyt)

print(f"T-test: t = {t_stat_cyt:.3f}, p = {p_val_cyt:.4g}")
print(f"Mann-Whitney U: p = {p_val_mw_cyt:.4g}")

# --- Determine significance stars for cytoplasmic intensity ---
if p_val_cyt < 0.0001:
    sig_stars_cyt = "****"
elif p_val_cyt < 0.001:
    sig_stars_cyt = "***"
elif p_val_cyt < 0.01:
    sig_stars_cyt = "**"
elif p_val_cyt < 0.05:
    sig_stars_cyt = "*"
else:
    sig_stars_cyt = ""

# =====================================================================
# PLOT 1: TRIPLE COMPARISON BAR PLOTS
# =====================================================================
print("\n" + "="*60)
print("TRIPLE COMPARISON PLOTS")
print("="*60)

fig1, axes1 = plt.subplots(1, 3, figsize=(15, 5))

# Calculate statistics for all three metrics
c9_mean_nc = df_img_mean_nc[df_img_mean_nc['line'] == 'C9']['mean_n_over_c'].mean()
c9_std_nc = df_img_mean_nc[df_img_mean_nc['line'] == 'C9']['mean_n_over_c'].std()
iso_mean_nc = df_img_mean_nc[df_img_mean_nc['line'] == 'Isogenic']['mean_n_over_c'].mean()
iso_std_nc = df_img_mean_nc[df_img_mean_nc['line'] == 'Isogenic']['mean_n_over_c'].std()

c9_mean_nuc = df_img_mean_nuc[df_img_mean_nuc['line'] == 'C9']['mean_nuclear_intensity'].mean()
c9_std_nuc = df_img_mean_nuc[df_img_mean_nuc['line'] == 'C9']['mean_nuclear_intensity'].std()
iso_mean_nuc = df_img_mean_nuc[df_img_mean_nuc['line'] == 'Isogenic']['mean_nuclear_intensity'].mean()
iso_std_nuc = df_img_mean_nuc[df_img_mean_nuc['line'] == 'Isogenic']['mean_nuclear_intensity'].std()

c9_mean_cyt = df_img_mean_cyt[df_img_mean_cyt['line'] == 'C9']['mean_cytoplasmic_intensity'].mean()
c9_std_cyt = df_img_mean_cyt[df_img_mean_cyt['line'] == 'C9']['mean_cytoplasmic_intensity'].std()
iso_mean_cyt = df_img_mean_cyt[df_img_mean_cyt['line'] == 'Isogenic']['mean_cytoplasmic_intensity'].mean()
iso_std_cyt = df_img_mean_cyt[df_img_mean_cyt['line'] == 'Isogenic']['mean_cytoplasmic_intensity'].std()

# Colors for different metrics
bar_colors = ['lightblue', 'lightcoral']
dot_colors = ['darkblue', 'darkred']

# Plot 1: N/C Ratio
x = [0, 1]
heights_nc = [c9_mean_nc, iso_mean_nc]
yerr_nc = [c9_std_nc, iso_std_nc]

bars_nc = axes1[0].bar(x, heights_nc, yerr=yerr_nc,
                       color=bar_colors, edgecolor='black', capsize=5, width=0.5)

for i, line in enumerate(['C9', 'Isogenic']):
    group_data = df_img_mean_nc[df_img_mean_nc['line'] == line]['mean_n_over_c']
    jittered_x = np.random.normal(x[i], 0.05, size=len(group_data))
    axes1[0].scatter(jittered_x, group_data, color=dot_colors[i],
                     s=50, edgecolor='black', zorder=3)

axes1[0].set_xticks(x)
axes1[0].set_xticklabels(['C9', 'Isogenic'])
axes1[0].set_ylabel("N/C Ratio")
axes1[0].set_title("A) N/C Ratio")
axes1[0].set_yscale('log')
axes1[0].grid(True, linestyle='--', alpha=0.5)

# Add significance for N/C
if not np.isnan(p_val_nc):
    y_max_nc = max(heights_nc)
    axes1[0].plot([0, 1], [y_max_nc * 1.15, y_max_nc * 1.15], 'k-', lw=1)
    axes1[0].text(0.5, y_max_nc * 1.18, sig_stars_nc,
                 ha='center', va='bottom', fontsize=12, fontweight='bold')

# Plot 2: Nuclear Intensity
heights_nuc = [c9_mean_nuc, iso_mean_nuc]
yerr_nuc = [c9_std_nuc, iso_std_nuc]

bars_nuc = axes1[1].bar(x, heights_nuc, yerr=yerr_nuc,
                        color=bar_colors, edgecolor='black', capsize=5, width=0.5)

for i, line in enumerate(['C9', 'Isogenic']):
    group_data = df_img_mean_nuc[df_img_mean_nuc['line'] == line]['mean_nuclear_intensity']
    jittered_x = np.random.normal(x[i], 0.05, size=len(group_data))
    axes1[1].scatter(jittered_x, group_data, color=dot_colors[i],
                     s=50, edgecolor='black', zorder=3)

axes1[1].set_xticks(x)
axes1[1].set_xticklabels(['C9', 'Isogenic'])
axes1[1].set_ylabel("Nuclear Intensity (AU)")
axes1[1].set_title("B) Nuclear Intensity")
axes1[1].grid(True, linestyle='--', alpha=0.5)

# Add significance for nuclear intensity
if not np.isnan(p_val_nuc):
    y_max_nuc = max(heights_nuc)
    axes1[1].plot([0, 1], [y_max_nuc * 1.15, y_max_nuc * 1.15], 'k-', lw=1)
    axes1[1].text(0.5, y_max_nuc * 1.18, sig_stars_nuc,
                 ha='center', va='bottom', fontsize=12, fontweight='bold')

# Plot 3: Cytoplasmic Intensity
heights_cyt = [c9_mean_cyt, iso_mean_cyt]
yerr_cyt = [c9_std_cyt, iso_std_cyt]

bars_cyt = axes1[2].bar(x, heights_cyt, yerr=yerr_cyt,
                        color=bar_colors, edgecolor='black', capsize=5, width=0.5)

for i, line in enumerate(['C9', 'Isogenic']):
    group_data = df_img_mean_cyt[df_img_mean_cyt['line'] == line]['mean_cytoplasmic_intensity']
    jittered_x = np.random.normal(x[i], 0.05, size=len(group_data))
    axes1[2].scatter(jittered_x, group_data, color=dot_colors[i],
                     s=50, edgecolor='black', zorder=3)

axes1[2].set_xticks(x)
axes1[2].set_xticklabels(['C9', 'Isogenic'])
axes1[2].set_ylabel("Cytoplasmic Intensity (AU)")
axes1[2].set_title("C) Cytoplasmic Intensity")
axes1[2].grid(True, linestyle='--', alpha=0.5)

# Add significance for cytoplasmic intensity
if not np.isnan(p_val_cyt):
    y_max_cyt = max(heights_cyt)
    axes1[2].plot([0, 1], [y_max_cyt * 1.15, y_max_cyt * 1.15], 'k-', lw=1)
    axes1[2].text(0.5, y_max_cyt * 1.18, sig_stars_cyt,
                 ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig("triple_comparison_bar_plots.png", dpi=300, bbox_inches='tight')
plt.show()

# =====================================================================
# PLOT 2: DISTRIBUTION PLOTS
# =====================================================================
fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))

# N/C Ratio Distribution
sns.violinplot(data=df_all_nc, x='line', y='n_over_c',
               inner='quartile', palette=bar_colors, ax=axes2[0])
sns.stripplot(data=df_all_nc, x='line', y='n_over_c',
              color='black', size=2, jitter=True, alpha=0.5, ax=axes2[0])
axes2[0].set_ylabel("N/C Ratio")
axes2[0].set_title("A) N/C Ratio Distribution")
axes2[0].set_yscale('log')
axes2[0].grid(True, linestyle='--', alpha=0.3)

# Nuclear Intensity Distribution
sns.violinplot(data=df_all_nuc, x='line', y='mean_nuclear_ptdp',
               inner='quartile', palette=bar_colors, ax=axes2[1])
sns.stripplot(data=df_all_nuc, x='line', y='mean_nuclear_ptdp',
              color='black', size=2, jitter=True, alpha=0.5, ax=axes2[1])
axes2[1].set_ylabel("Nuclear Intensity (AU)")
axes2[1].set_title("B) Nuclear Intensity Distribution")
axes2[1].grid(True, linestyle='--', alpha=0.3)

# Cytoplasmic Intensity Distribution
sns.violinplot(data=df_all_cyt, x='line', y='mean_cyt_ptdp',
               inner='quartile', palette=bar_colors, ax=axes2[2])
sns.stripplot(data=df_all_cyt, x='line', y='mean_cyt_ptdp',
              color='black', size=2, jitter=True, alpha=0.5, ax=axes2[2])
axes2[2].set_ylabel("Cytoplasmic Intensity (AU)")
axes2[2].set_title("C) Cytoplasmic Intensity Distribution")
axes2[2].grid(True, linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig("triple_distribution_plots.png", dpi=300, bbox_inches='tight')
plt.show()

# =====================================================================
# EFFECT SIZE CALCULATIONS FOR ALL THREE METRICS
# =====================================================================
print("\n" + "="*60)
print("EFFECT SIZE ANALYSIS FOR ALL METRICS")
print("="*60)

# Cohen's d for N/C ratio
s_pooled_nc = math.sqrt(((len(c9_vals_nc) - 1) * c9_std_nc**2 +
                        (len(iso_vals_nc) - 1) * iso_std_nc**2) /
                        (len(c9_vals_nc) + len(iso_vals_nc) - 2))
cohen_d_nc = (iso_mean_nc - c9_mean_nc) / s_pooled_nc
cohen_d_nc = abs(cohen_d_nc)

# Cohen's d for nuclear intensity
s_pooled_nuc = math.sqrt(((len(c9_vals_nuc) - 1) * c9_std_nuc**2 +
                         (len(iso_vals_nuc) - 1) * iso_std_nuc**2) /
                         (len(c9_vals_nuc) + len(iso_vals_nuc) - 2))
cohen_d_nuc = (iso_mean_nuc - c9_mean_nuc) / s_pooled_nuc
cohen_d_nuc = abs(cohen_d_nuc)
# Cohen's d for cytoplasmic intensity
s_pooled_cyt = math.sqrt(((len(c9_vals_cyt) - 1) * c9_std_cyt**2 +
                         (len(iso_vals_cyt) - 1) * iso_std_cyt**2) /
                         (len(c9_vals_cyt) + len(iso_vals_cyt) - 2))
cohen_d_cyt = (iso_mean_cyt - c9_mean_cyt) / s_pooled_cyt
cohen_d_cyt = abs(cohen_d_cyt)

print("N/C RATIO:")
print(f"  Cohen's d: {cohen_d_nc:.3f}")
print(f"  Interpretation: {'Small' if abs(cohen_d_nc) < 0.5 else 'Medium' if abs(cohen_d_nuc) < 0.8 else 'Large'} effect size")

print("\nNUCLEAR INTENSITY:")
print(f"  Cohen's d: {cohen_d_nuc:.3f}")
print(f"  Interpretation: {'Small' if abs(cohen_d_nuc) < 0.5 else 'Medium' if abs(cohen_d_nuc) < 0.8 else 'Large'} effect size")

print("\nCYTOPLASMIC INTENSITY:")
print(f"  Cohen's d: {cohen_d_cyt:.3f}")
print(f"  Interpretation: {'Small' if abs(cohen_d_cyt) < 0.5 else 'Medium' if abs(cohen_d_cyt) < 0.8 else 'Large'} effect size")

# Save comprehensive effect size summary
effect_size_df = pd.DataFrame({
    'Metric': ['N/C Ratio', 'Nuclear Intensity', 'Cytoplasmic Intensity'],
    'Cohen_d': [cohen_d_nc, cohen_d_nuc, cohen_d_cyt],
    'Pooled_SD': [s_pooled_nc, s_pooled_nuc, s_pooled_cyt],
    'C9_Mean': [c9_mean_nc, c9_mean_nuc, c9_mean_cyt],
    'Isogenic_Mean': [iso_mean_nc, iso_mean_nuc, iso_mean_cyt],
    'p_value': [p_val_nc, p_val_nuc, p_val_cyt],
    'n_images_C9': [len(c9_vals_nc), len(c9_vals_nuc), len(c9_vals_cyt)],
    'n_images_Isogenic': [len(iso_vals_nc), len(iso_vals_nuc), len(iso_vals_cyt)],
    'n_cells_C9': [len(df_all_nc[df_all_nc['line']=='C9']),
                   len(df_all_nuc[df_all_nuc['line']=='C9']),
                   len(df_all_cyt[df_all_cyt['line']=='C9'])],
    'n_cells_Isogenic': [len(df_all_nc[df_all_nc['line']=='Isogenic']),
                         len(df_all_nuc[df_all_nuc['line']=='Isogenic']),
                         len(df_all_cyt[df_all_cyt['line']=='Isogenic'])]
})
effect_size_df.to_csv("comprehensive_effect_size_summary.csv", index=False)
print(f"\nSaved comprehensive effect size summary to: comprehensive_effect_size_summary.csv")

# --- Print comprehensive summary table ---
print("\n" + "="*60)
print("COMPREHENSIVE SUMMARY TABLE")
print("="*60)

summary_table = pd.DataFrame({
    'Metric': ['N/C Ratio', 'Nuclear Intensity', 'Cytoplasmic Intensity'],
    'C9 Mean ± SD': [f"{c9_mean_nc:.3f} ± {c9_std_nc:.3f}",
                     f"{c9_mean_nuc:.3f} ± {c9_std_nuc:.3f}",
                     f"{c9_mean_cyt:.3f} ± {c9_std_cyt:.3f}"],
    'Isogenic Mean ± SD': [f"{iso_mean_nc:.3f} ± {iso_std_nc:.3f}",
                           f"{iso_mean_nuc:.3f} ± {iso_std_nuc:.3f}",
                           f"{iso_mean_cyt:.3f} ± {iso_std_cyt:.3f}"],
    'p-value': [f"{p_val_nc:.4g}", f"{p_val_nuc:.4g}", f"{p_val_cyt:.4g}"],
    'Cohen\'s d': [f"{cohen_d_nc:.3f}", f"{cohen_d_nuc:.3f}", f"{cohen_d_cyt:.3f}"]
})

print(summary_table.to_string(index=False))

# --- Save full datasets ---
df_all.to_csv("all_cells_measurements.csv", index=False)
print(f"\nSaved all cell measurements to: all_cells_measurements.csv")

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)
print(f"Generated outputs:")
print(f"  1. triple_comparison_bar_plots.png - Bar plots for all three metrics")
print(f"  2. triple_distribution_plots.png - Distribution plots for all three metrics")
print(f"  3. summary_mean_n_over_c_per_image.csv - N/C ratio per image")
print(f"  4. summary_mean_nuclear_intensity_per_image.csv - Nuclear intensity per image")
print(f"  5. summary_mean_cytoplasmic_intensity_per_image.csv - Cytoplasmic intensity per image")
print(f"  6. comprehensive_effect_size_summary.csv - Complete effect size analysis")
print(f"  7. all_cells_measurements.csv - Complete cell-level data")
print(f"  8. qc_overlays/ - Quality control images for each file")