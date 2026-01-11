import os
import glob
import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
from radiomics import featureextractor
import six

# ct_filenames = glob.glob("Dataset/Dataset1/subset0/subset0/*.mhd")
# ann_filenames = glob.glob("Dataset/Dataset1/seg-lungs-LUNA16/seg-lungs-LUNA16/*.mhd")
#
# ct_filenames_base = {os.path.basename(fn).replace('.mhd', '') for fn in ct_filenames}
# ann_filenames_base = {os.path.basename(fn).replace('.mhd', '') for fn in ann_filenames}
# common_filenames = ct_filenames_base.intersection(ann_filenames_base)
#
# if not common_filenames:
#     print("No matching filenames found between CT images and annotations.")
# else:
#     common_filenames = list(common_filenames)[:5]
#     extractor = featureextractor.RadiomicsFeatureExtractor()
#     extractor.enableAllFeatures()
#
#     for idx, common_filename in enumerate(common_filenames):
#         ct_file = next(fn for fn in ct_filenames if common_filename in fn)
#         ann_file = next(fn for fn in ann_filenames if common_filename in fn)
#
#         print("\n====================================")
#         print(f"Processing {idx + 1}/5: CT={os.path.basename(ct_file)}, Mask={os.path.basename(ann_file)}")
#
#         image = sitk.ReadImage(ct_file)
#         mask = sitk.ReadImage(ann_file)  # Lung parenchyma mask
#
#         # Inspect mask labels
#         mask_arr = sitk.GetArrayFromImage(mask).flatten()
#         unique_labels = np.unique(mask_arr[mask_arr > 0])
#         print(f"Mask labels: {unique_labels}")
#
#         label = int(unique_labels[0])
#
#         result = extractor.execute(image, mask, voxelBased=True, label=label)
#
#         image_arr = sitk.GetArrayFromImage(image)
#         mask_arr = sitk.GetArrayFromImage(mask)
#         mid_slice = image_arr.shape[0] // 2
#
#         fig, axs = plt.subplots(2, 4, figsize=(20, 10))
#         axs[0, 0].imshow(image_arr[mid_slice], cmap='gray')
#         axs[0, 0].set_title('Original CT')
#         axs[0, 1].imshow(mask_arr[mid_slice], cmap='gray')
#         axs[0, 1].set_title('Lung Mask')
#         axs[0, 2].imshow(image_arr[mid_slice], cmap='gray', alpha=0.5)
#         axs[0, 2].imshow(mask_arr[mid_slice] > 0, cmap='Reds', alpha=0.6)
#         axs[0, 2].set_title('Overlay')
#
#         feat_keys = list(k for k, v in six.iteritems(result) if isinstance(v, sitk.Image))
#         for j, key in enumerate(feat_keys[:5]):
#             feat_img = sitk.GetArrayFromImage(result[key])[mid_slice]
#             feat_img = np.nan_to_num(feat_img)
#             im = axs[1, j].imshow(feat_img, cmap='viridis')
#             axs[1, j].set_title(key[:20] + '...')
#             plt.colorbar(im, ax=axs[1, j])
#
#         plt.suptitle(f'{common_filename} - Radiomics Maps')
#         plt.tight_layout()
#         plt.savefig(f'{common_filename}_vis.png', dpi=150, bbox_inches='tight')
#         plt.close()


# mask_path = "Dataset/Dataset1/seg-lungs-LUNA16/seg-lungs-LUNA16/1.3.6.1.4.1.14519.5.2.1.6279.6001.100684836163890911914061745866.mhd"
#
# img_path = "Dataset/Dataset1/subset1/subset1/1.3.6.1.4.1.14519.5.2.1.6279.6001.100684836163890911914061745866.mhd"
#
# img = sitk.ReadImage(img_path)
# arr = sitk.GetArrayFromImage(img).astype(np.float32)
#
# new_img = sitk.ReadImage(mask_path)
# new_img1 = sitk.GetArrayFromImage(new_img).astype(np.float32)
#
# sitk_ct = sitk.GetImageFromArray(arr.astype(np.float32))
# sitk_mask = sitk.GetImageFromArray(new_img1.astype(np.uint8))
#
# spacing = (1, 1, 1)
# sitk_ct.SetSpacing(spacing)
# sitk_mask.SetSpacing(spacing)
#
# extractor = featureextractor.RadiomicsFeatureExtractor(label=3)
# extractor.enableAllFeatures()
#
# results = extractor.execute(sitk_ct, sitk_mask)
#
# features = []
# feature_names = []
# for key, value in results.items():
#
#     if isinstance(value, str):
#         continue
#
#     if isinstance(value, (int, float, np.integer, np.floating)):
#         features.append(float(value))
#         feature_names.append(key)
#
#     elif isinstance(value, (tuple, list, np.ndarray)):
#         arr = np.array(value).flatten()
#         for i, v in enumerate(arr):
#             if isinstance(v, (int, float, np.integer, np.floating)):
#                 features.append(float(v))
#                 feature_names.append(f"{key}_{i}")

import os
import numpy as np
import SimpleITK as sitk
import cv2
import matplotlib.pyplot as plt
from radiomics import featureextractor

# 1. Setup paths
mask_path = "Dataset/Dataset1/seg-lungs-LUNA16/seg-lungs-LUNA16/1.3.6.1.4.1.14519.5.2.1.6279.6001.105756658031515062000744821260.mhd"
img_path = "Dataset/Dataset1/subset0/subset0/1.3.6.1.4.1.14519.5.2.1.6279.6001.105756658031515062000744821260.mhd"

# Define output directories
seg_output_dir = "Image_Results/DB1/Segmented_area_from_radiomics/"
bbox_output_dir = "Image_Results/DB1/bounding_box/"

os.makedirs(seg_output_dir, exist_ok=True)
os.makedirs(bbox_output_dir, exist_ok=True)

# 2. Load Images
img = sitk.ReadImage(img_path)
arr = sitk.GetArrayFromImage(img).astype(np.float32)

mask_img = sitk.ReadImage(mask_path)
mask_arr = sitk.GetArrayFromImage(mask_img).astype(np.uint8)

# --- YOUR MODIFICATION GOES HERE ---
# Replace labels 4 and 5 with label 3 to combine them
print(f"Original unique labels found: {np.unique(mask_arr[mask_arr != 0])}")
mask_arr[mask_arr == 4] = 3
mask_arr[mask_arr == 5] = 3
print(f"Labels after combination: {np.unique(mask_arr[mask_arr != 0])}")
# ----------------------------------

# 3. Radiomics Feature Extraction
sitk_ct = sitk.GetImageFromArray(arr)
sitk_mask = sitk.GetImageFromArray(mask_arr) # Use the modified array here

# Ensure spacing is consistent for radiomics calculation
spacing = (1, 1, 1)
sitk_ct.SetSpacing(spacing)
sitk_mask.SetSpacing(spacing)

# The extractor will now find all combined regions under label 3
extractor = featureextractor.RadiomicsFeatureExtractor(label=3)
extractor.enableAllFeatures()
results = extractor.execute(sitk_ct, sitk_mask)

# 4. Get Bounding Box from Results (will now encompass all combined regions)
# Format: (x_start, y_start, z_start, x_size, y_size, z_size)
bbox = results['diagnostics_Mask-original_BoundingBox']
x, y, z, w, h, d = bbox

# 5. Process and Save Each Slice
for i in range(arr.shape[0]):
    # Normalize slice for visualization (0-255)
    slice_img = arr[i, :, :]
    slice_norm = cv2.normalize(slice_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    slice_rgb = cv2.cvtColor(slice_norm, cv2.COLOR_GRAY2RGB)

    # Create Mask Overlay (Label 3 now includes original 4 and 5)
    mask_slice = mask_arr[i, :, :]
    seg_overlay = slice_rgb.copy()
    seg_overlay[mask_slice == 3] = [255, 0, 0]  # Mark combined Label 3 in Red

    # Save Segmented Area Slice
    cv2.imwrite(os.path.join(seg_output_dir, f"slice_{i:03d}.png"), seg_overlay)

    # Check if slice is within 3D bounding box range
    if z <= i < (z + d):
        bbox_slice = slice_rgb.copy()
        # Draw 2D Rectangle (x, y, width, height)
        cv2.rectangle(bbox_slice, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Green box
        cv2.imwrite(os.path.join(bbox_output_dir, f"slice_{i:03d}.png"), bbox_slice)
    else:
        # Save original slice for slices outside the bounding box range
        cv2.imwrite(os.path.join(bbox_output_dir, f"slice_{i:03d}.png"), slice_rgb)

print(f"Slices saved successfully in {seg_output_dir} and {bbox_output_dir}")
