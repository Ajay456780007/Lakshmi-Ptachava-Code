# import SimpleITK as sitk
# import numpy as np
# import cv2
# import os
# from pathlib import Path
#
# def extract_roi_contour_mhd(mhd_path, base_output_dir, hu_min=-1000, hu_max=400):
#     """
#     Read MHD file, save normalized original slices (same look as ROI) + extract ROI using contours.
#     """
#     print(f"Loading {mhd_path}...")
#     image = sitk.ReadImage(str(mhd_path))
#     ct_vol = sitk.GetArrayFromImage(image)  # Shape: (Z, H, W)
#
#     print(f"CT volume shape: {ct_vol.shape}")
#     print(f"HU range: {ct_vol.min():.1f} to {ct_vol.max():.1f}")
#
#     # Create output directories
#     original_dir = Path(base_output_dir) / "Original"
#     roi_dir = Path(base_output_dir) / "Roi_Extraction"
#     original_dir.mkdir(parents=True, exist_ok=True)
#     roi_dir.mkdir(parents=True, exist_ok=True)
#
#     processed_count = 0
#
#     for z in range(ct_vol.shape[0]):
#         ct_slice = ct_vol[z].astype(np.float32)
#
#         # === SAVE ORIGINAL FULL SLICE (SAME NORMALIZATION AS ROI) ===
#         # Normalize FULL original slice using SAME HU window as ROI
#         original_normalized = np.clip((ct_slice - hu_min) / (hu_max - hu_min) * 255, 0, 255).astype(np.uint8)
#         original_path = original_dir / f"slice{z + 1:03d}.jpg"
#         cv2.imwrite(str(original_path), original_normalized)
#
#         # === ROI EXTRACTION ===
#         # Create binary mask for contour detection
#         binary_slice = np.clip((ct_slice - hu_min) / (hu_max - hu_min), 0, 1)
#         binary_slice = (binary_slice > 0.1).astype(np.uint8) * 255
#
#         # Morphological operations to clean noise
#         kernel = np.ones((5, 5), np.uint8)
#         binary_slice = cv2.morphologyEx(binary_slice, cv2.MORPH_CLOSE, kernel)
#         binary_slice = cv2.morphologyEx(binary_slice, cv2.MORPH_OPEN, kernel)
#
#         # Find contours
#         contours, _ = cv2.findContours(binary_slice, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#
#         if not contours:
#             continue
#
#         # Get largest contour (main ROI)
#         largest_contour = max(contours, key=cv2.contourArea)
#         area = cv2.contourArea(largest_contour)
#
#         if area < 100:  # Skip very small regions
#             continue
#
#         # Get bounding box from contour
#         x, y, w, h = cv2.boundingRect(largest_contour)
#
#         # Extract ONLY ROI region from original CT slice
#         roi_ct = ct_slice[y:y + h, x:x + w]
#
#         # Normalize ROI using SAME method as original
#         roi_normalized = np.clip((roi_ct - hu_min) / (hu_max - hu_min) * 255, 0, 255).astype(np.uint8)
#
#         # Save ROI slice
#         roi_path = roi_dir / f"slice{z + 1:03d}.jpg"
#         cv2.imwrite(str(roi_path), roi_normalized)
#
#         processed_count += 1
#         if (z + 1) % 50 == 0:
#             print(f"Processed {z + 1}/{ct_vol.shape[0]} slices")
#
#     print(f"\nCompleted!")
#     print(f"✓ Saved {ct_vol.shape[0]} ORIGINAL slices (8-bit JPG, same look) to: {original_dir}")
#     print(f"✓ Saved {processed_count} ROI slices (cropped, same look) to: {roi_dir}")
#
# # Usage
# if __name__ == "__main__":
#     mhd_path = "Dataset/Dataset1/subset1/subset1/1.3.6.1.4.1.14519.5.2.1.6279.6001.100684836163890911914061745866.mhd"
#     base_output_dir = "ImageResults/Dataset1"
#
#     extract_roi_contour_mhd(mhd_path, base_output_dir, hu_min=-1000, hu_max=400)
import cv2
from matplotlib import pyplot as plt
from transformers import ViTFeatureExtractor


def Pretrained_transformer_resnet_feature(image, disease,index):
    from PIL import Image
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype('uint8'))

    # image = np.repeat(np.asarray(image)[:, :, None], 3, axis=2)

    vit_feature_extractor = ViTFeatureExtractor.from_pretrained("google/vit-base-patch16-224-in21k")

    vit_inputs = vit_feature_extractor(images=image, return_tensors="pt")

    tensor_image1 = vit_inputs.data['pixel_values']
    numpy_image1 = tensor_image1.permute(2, 3, 1, 0).numpy()

    new_i = tensor_image1.permute(2, 3, 1, 0).numpy()

    out11 = np.squeeze(new_i)
    # plt.subplot(1, 2, 1)
    # plt.imshow(out)
    # plt.subplot(1, 2, 2)
    # plt.imshow(image)
    # plt.show()
    output_path2 = os.path.join(f"Image_Results/DB2/{disease}/Transformer_Features/", f"img_{index:04d}_tf.png")
    # cv2.imwrite(output_path2, out11)
    # Normalize to [0,1] range for plt.imsave
    if out11.max() > 1.0:
        out11_norm = (out11 - out11.min()) / (out11.max() - out11.min())
    else:
        out11_norm = out11

    # Ensure correct data type and range
    out11_norm = out11_norm.astype(np.float32)
    out11_norm = np.clip(out11_norm, 0, 1)
    os.makedirs(f"Image_Results/DB3/{disease}/Transformer_Features/", exist_ok=True)
    # plt.imsave(output_path2, out11_norm)

    vit_feat = numpy_image1.reshape(numpy_image1.shape[0], numpy_image1.shape[1],
                                    numpy_image1.shape[2] * numpy_image1.shape[3])

    return out11_norm


import numpy as np
import pandas as pd
import os

disease = "Highly_Malignant"
path = f"Image_Results/DB3/{disease}/ROI"

images = os.listdir(path)

for i in range(len(images)):
    full_path = os.path.join(path, images[i])
    img = cv2.imread(full_path)
    out=Pretrained_transformer_resnet_feature(img,disease,i)
    os.makedirs(f"Image_Results/DB3/{disease}/Transformer_Features/", exist_ok=True)
    plt.imsave(f"Image_Results/DB3/{disease}/Transformer_Features/img_{i:04d}_tf.png", out,cmap="gray")
    print("Completed:",i)

# full_path =[for i in range(len(images))os.path.join(path,images[i] ]
