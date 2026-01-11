import numpy as np
import mahotas
import os
from pathlib import Path
import nibabel as nib
import SimpleITK as sitk


def tamura_coarseness(img):
    """Compute Tamura coarseness for a single image slice."""
    img = img.astype(np.float32)
    w, h = img.shape
    kmax = 5
    E = np.zeros((kmax, w, h))

    for k in range(kmax):
        size = 2 ** k
        kernel = np.ones((size, size))
        S = mahotas.convolve(img, kernel) / (size * size)
        E[k] = S

    Sbest = np.zeros((w, h))
    for k in range(1, kmax):
        diff = np.abs(E[k] - E[k - 1])
        Sbest = np.maximum(Sbest, diff * (2 ** k))

    return Sbest


def tamura_contrast(img):
    """Compute Tamura contrast for a single image slice."""
    img = img.astype(np.float32)
    mean = img.mean()
    std = img.std()
    if std == 0:
        return 0.0
    kurt = np.mean((img - mean) ** 4) / (std ** 4 + 1e-6)
    return std / (kurt ** 0.25)


def tamura_directionality(img):
    """Compute Tamura directionality for a single image slice."""
    img = img.astype(np.float32)

    gx = mahotas.sobel(img)
    gy = mahotas.sobel(img.T).T

    theta = np.arctan2(gy, gx)
    hist, _ = np.histogram(theta, bins=16, range=(-np.pi, np.pi))

    hist = hist.astype(np.float32)
    hist = hist / (hist.sum() + 1e-6)

    return np.std(hist)


def extract_tamura_features_3x3(slice_img):
    """
    Extract Tamura features from 3x3 patches across the entire slice.
    Returns mean coarseness, contrast, directionality maps.
    """
    h, w = slice_img.shape

    # Extract 3x3 patches (stride=1 for dense sampling)
    patches = []
    for i in range(h - 2):
        for j in range(w - 2):
            patch = slice_img[i:i + 3, j:j + 3]
            if patch.size > 0 and np.max(patch) > np.min(patch):
                patches.append(patch)

    if len(patches) == 0:
        return np.zeros((h, w)), 0.0, 0.0

    # Compute Tamura features for each patch
    coarseness_vals = []
    contrast_vals = []
    directionality_vals = []

    for patch in patches:
        norm_patch = patch - patch.min()
        if norm_patch.max() > 0:
            norm_patch = (norm_patch / norm_patch.max()) * 255
        norm_patch = norm_patch.astype(np.uint8)

        C = tamura_coarseness(norm_patch).mean()
        K = tamura_contrast(norm_patch)
        D = tamura_directionality(norm_patch)

        coarseness_vals.append(C)
        contrast_vals.append(K)
        directionality_vals.append(D)

    # Create feature maps
    coarseness_map = np.full((h, w), np.mean(coarseness_vals))
    contrast_map = np.full((h, w), np.mean(contrast_vals))
    directionality_map = np.full((h, w), np.mean(directionality_vals))

    return coarseness_map, contrast_map, directionality_map


def load_mhd_file(mhd_path):
    """
    Load MHD/MHA file using SimpleITK with correct syntax.
    """
    try:
        # Method 1: SimpleITK direct read
        image = sitk.ReadImage(str(mhd_path))
        data = sitk.GetArrayFromImage(image)
        print(f"Loaded with SimpleITK: shape={data.shape}, dtype={data.dtype}")
        return data
    except Exception as e1:
        print(f"SimpleITK failed: {e1}")

        try:
            # Method 2: Nibabel fallback
            img = nib.load(str(mhd_path))
            data = img.get_fdata()
            print(f"Loaded with Nibabel: shape={data.shape}, dtype={data.dtype}")
            return data
        except Exception as e2:
            print(f"Nibabel also failed: {e2}")
            raise Exception(f"Could not load {mhd_path} with any method")


def process_mhd_file(mhd_path, output_dir):
    """
    Process MHD file and save Tamura feature maps for each slice.
    """
    # Load image data
    roi_ct = load_mhd_file(mhd_path)
    print(f"Final image shape: {roi_ct.shape}")

    # Create output directory
    base_filename = Path(mhd_path).stem
    slice_output_dir = os.path.join(output_dir, base_filename)
    os.makedirs(slice_output_dir, exist_ok=True)

    feature_maps = []

    # Process each slice
    for z in range(roi_ct.shape[0]):
        slice_img = roi_ct[z]

        if np.max(slice_img) == np.min(slice_img):
            print(f"  Slice {z}: Skipped (blank)")
            continue

        # Normalize slice to 0-255
        norm_slice = slice_img - slice_img.min()
        if norm_slice.max() > 0:
            norm_slice = (norm_slice / norm_slice.max()) * 255
        norm_slice = norm_slice.astype(np.uint8)

        # Extract 3x3 Tamura features
        coarseness_map, contrast_map, directionality_map = extract_tamura_features_3x3(norm_slice)

        # Stack feature maps (H, W, 3)
        slice_features = np.stack([coarseness_map, contrast_map, directionality_map], axis=-1)
        feature_maps.append(slice_features)

        # Save individual slice
        slice_filename = f"slice_{z:03d}_tamura_features.npy"
        slice_path = os.path.join(slice_output_dir, slice_filename)
        np.save(slice_path, slice_features)

        print(f"  Slice {z}: Saved shape {slice_features.shape}")

    if len(feature_maps) > 0:
        all_slices_features = np.stack(feature_maps, axis=0)
        all_slices_path = os.path.join(output_dir, f"{base_filename}_all_slices_tamura.npy")
        np.save(all_slices_path, all_slices_features)
        print(f"Saved all slices: {all_slices_path} (shape: {all_slices_features.shape})")

    return feature_maps


# Main execution
if __name__ == "__main__":
    mhd_path = "Dataset/Dataset1/subset0/subset0/1.3.6.1.4.1.14519.5.2.1.6279.6001.105756658031515062000744821260.mhd"
    output_dir = "imageResults/DB1/Tamura_Features"

    os.makedirs(output_dir, exist_ok=True)

    try:
        feature_maps = process_mhd_file(mhd_path, output_dir)
        print(f"\n✅ Processing complete!")
        print(f"📁 Features saved to: {output_dir}")
        print(f"📊 Total slices processed: {len(feature_maps)}")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\n🔧 Troubleshooting:")
        print("1. Check if file exists: ", os.path.exists(mhd_path))
        print("2. Install dependencies: pip install SimpleITK nibabel mahotas numpy")
        print("3. Verify MHD file is not corrupted")
