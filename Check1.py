import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt


def load_mhd(path):
    img_itk = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img_itk)  # shape: (Z, H, W)
    return img_itk, arr


def show_slice_with_two_rois(ct_vol, mask_vol, th_mask_vol, slice_idx=None):
    if slice_idx is None:
        slice_idx = ct_vol.shape[0] // 2  # middle slice

    ct_slice = ct_vol[slice_idx]
    mask_slice = mask_vol[slice_idx] > 0
    th_slice = th_mask_vol[slice_idx] > 0

    # normalize CT for display
    ct_norm = ct_slice.astype(np.float32)
    ct_norm = (ct_norm - ct_norm.min()) / (ct_norm.ptp() + 1e-8)

    # grayscale -> RGB
    rgb_mask = np.stack([ct_norm, ct_norm, ct_norm], axis=-1)
    rgb_th = rgb_mask.copy()

    # overlay annotation mask as red
    rgb_mask[mask_slice, 0] = 1.0
    rgb_mask[mask_slice, 1] = 0.0
    rgb_mask[mask_slice, 2] = 0.0

    # overlay threshold mask as red
    rgb_th[th_slice, 0] = 1.0
    rgb_th[th_slice, 1] = 0.0
    rgb_th[th_slice, 2] = 0.0

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    axs[0].imshow(ct_norm, cmap='gray')
    axs[0].set_title(f"CT slice {slice_idx}")
    axs[0].axis('off')

    axs[1].imshow(rgb_mask)
    axs[1].set_title("ROI from MASK (red)")
    axs[1].axis('off')

    axs[2].imshow(rgb_th)
    axs[2].set_title("ROI from THRESHOLD (red)")
    axs[2].axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # ==== MANUALLY SET PATHS HERE ====
    ct_path = "Dataset/Dataset1/subset0/subset0/1.3.6.1.4.1.14519.5.2.1.6279.6001.105756658031515062000744821260.mhd"
    mask_path = r"Dataset/Dataset1/seg-lungs-LUNA16/seg-lungs-LUNA16/1.3.6.1.4.1.14519.5.2.1.6279.6001.105756658031515062000744821260.mhd"

    # 1) Load CT & MASK
    itk_ct, ct_arr = load_mhd(ct_path)
    _, mask_arr = load_mhd(mask_path)
    mask_arr = (mask_arr > 0).astype(np.uint8)

    # 2) OPTIONAL: preprocessing (use your own function if needed)
    # For now, use ct_arr directly as filtered_ct_arr
    filtered_ct_arr = ct_arr

    # 3) Build threshold-based mask from CT
    # Example HU range for lung; adjust as needed
    lower_th = -950
    upper_th = -300

    th_mask_arr = np.logical_and(filtered_ct_arr >= lower_th,
                                 filtered_ct_arr <= upper_th).astype(np.uint8)

    # 4) Visual check
    show_slice_with_two_rois(filtered_ct_arr, mask_arr, th_mask_arr, slice_idx=None)
