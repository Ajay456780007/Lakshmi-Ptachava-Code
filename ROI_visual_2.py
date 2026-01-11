import SimpleITK as sitk
import pydicom
import numpy as np
import cv2
import os
from pathlib import Path
import glob


def extract_roi_contour_dicom_folder(dicom_folder, base_output_dir, hu_min=-1000, hu_max=400):
    """
    Process all DICOM files in folder, save normalized original + ROI slices.
    Each DICOM = 1 slice.
    """
    dicom_folder = Path(dicom_folder)
    print(f"Processing DICOM folder: {dicom_folder}")

    # Find all DICOM files
    dcm_files = list(dicom_folder.glob("*.dcm")) + list(dicom_folder.glob("*.DCM"))

    if not dcm_files:
        print(f"No DICOM files found in {dicom_folder}")
        return

    print(f"Found {len(dcm_files)} DICOM files")

    # Create output directories
    original_dir = Path(base_output_dir) / "Original"
    roi_dir = Path(base_output_dir) / "Roi_Extraction"
    original_dir.mkdir(parents=True, exist_ok=True)
    roi_dir.mkdir(parents=True, exist_ok=True)

    processed_count = 0

    for i, dcm_path in enumerate(sorted(dcm_files)):
        # Read DICOM file
        try:
            ds = pydicom.dcmread(str(dcm_path))
            ct_slice = ds.pixel_array.astype(np.float32)

            # Apply rescale slope/intercept if present
            if 'RescaleSlope' in ds and 'RescaleIntercept' in ds:
                ct_slice = ct_slice * ds.RescaleSlope + ds.RescaleIntercept

            print(f"Processing slice {i + 1}/{len(dcm_files)}: {dcm_path.name}")

        except Exception as e:
            print(f"Error reading {dcm_path}: {e}")
            continue

        # === SAVE ORIGINAL FULL SLICE ===
        original_normalized = np.clip((ct_slice - hu_min) / (hu_max - hu_min) * 255, 0, 255).astype(np.uint8)
        original_path = original_dir / f"slice{i + 1:03d}.jpg"
        cv2.imwrite(str(original_path), original_normalized)

        # === ROI EXTRACTION ===
        binary_slice = np.clip((ct_slice - hu_min) / (hu_max - hu_min), 0, 1)
        binary_slice = (binary_slice > 0.1).astype(np.uint8) * 255

        # Morphological operations
        kernel = np.ones((5, 5), np.uint8)
        binary_slice = cv2.morphologyEx(binary_slice, cv2.MORPH_CLOSE, kernel)
        binary_slice = cv2.morphologyEx(binary_slice, cv2.MORPH_OPEN, kernel)

        # Find contours
        contours, _ = cv2.findContours(binary_slice, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            continue

        # Get largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)

        if area < 100:
            continue

        # Extract ROI
        x, y, w, h = cv2.boundingRect(largest_contour)
        roi_ct = ct_slice[y:y + h, x:x + w]
        roi_normalized = np.clip((roi_ct - hu_min) / (hu_max - hu_min) * 255, 0, 255).astype(np.uint8)

        # Save ROI
        roi_path = roi_dir / f"slice{i + 1:03d}.jpg"
        cv2.imwrite(str(roi_path), roi_normalized)

        processed_count += 1
        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{len(dcm_files)} slices")

    print(f"\nCompleted!")
    print(f"✓ Saved {len(dcm_files)} ORIGINAL slices to: {original_dir}")
    print(f"✓ Saved {processed_count} ROI slices to: {roi_dir}")


# Usage
if __name__ == "__main__":
    dicom_folder = "C:\Dataset3\LIDC-IDRI-0001-0200\LIDC-IDRI-0001\01-01-2000-NA-NA-30178\3000566.000000-NA-03192"
    base_output_dir = "ImageResults/Dataset3"

    extract_roi_contour_dicom_folder(dicom_folder, base_output_dir, hu_min=-900, hu_max=400)
