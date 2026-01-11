import os
import cv2
import csv
import pydicom
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from transformers import ViTFeatureExtractor

# =====================================================
# CONFIG
# =====================================================
DB_NAME = "DB3"

CSV_PATH = "LIDC_DICOM_labels.csv"  # <-- your generated CSV

LABEL_TO_CLASS = {
    1: "Highly_Non_Malignant",
    2: "Moderately_Non_Malignant",
    3: "Indeterminate",
    4: "Malignant",
    5: "Highly_Malignant"
}


# =====================================================
# UTIL FUNCTIONS
# =====================================================
def window_ct_image(ct_slice, wl=40, ww=400):
    low = wl - ww // 2
    high = wl + ww // 2
    ct = np.clip(ct_slice, low, high)
    ct = (ct - low) / (high - low)
    return (ct * 255).astype(np.uint8)


def extract_roi_slice(ct_slice, thr_low=450, thr_high=1200, min_area=50):
    mask = np.logical_and(
        ct_slice >= thr_low,
        ct_slice <= thr_high
    ).astype(np.uint8) * 255

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, False

    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < min_area:
        return None, False

    roi_mask = np.zeros_like(ct_slice, dtype=np.uint8)
    cv2.drawContours(roi_mask, [cnt], -1, 1, -1)

    roi = np.zeros_like(ct_slice)
    roi[roi_mask == 1] = ct_slice[roi_mask == 1]
    return roi, True


def Pretrained_transformer_resnet_feature(image, save_path):
    # Convert raw HU to displayable if needed
    if image.dtype == np.float32 and image.max() > 1000:
        image = window_ct_image(image).astype(np.uint8)
    elif isinstance(image, np.ndarray):
        image = image.astype('uint8')

    image = Image.fromarray(image)
    image = np.repeat(np.asarray(image)[:, :, None], 3, axis=2)

    vit_feature_extractor = ViTFeatureExtractor.from_pretrained("google/vit-base-patch16-224-in21k")
    vit_inputs = vit_feature_extractor(images=image, return_tensors="pt")
    tensor_image1 = vit_inputs['pixel_values']
    new_i = tensor_image1.permute(2, 3, 1, 0).numpy()
    out11 = np.squeeze(new_i)

    # Normalize for saving
    if out11.max() > 1.0:
        out11_norm = (out11 - out11.min()) / (out11.max() - out11.min())
    else:
        out11_norm = out11
    out11_norm = np.clip(out11_norm.astype(np.float32), 0, 1)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.imsave(save_path, out11_norm)

    # Features (unused in save, but return for completeness)
    vit_feat = new_i.reshape(new_i.shape[0], new_i.shape[1], -1)
    return vit_feat


# =====================================================
# MAIN (CSV-BASED)
# =====================================================
print("Loading CSV labels...")

with open(CSV_PATH, "r") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

print("Total labeled DICOMs:", len(rows))

for row in rows:
    dcm_path = row["dcm_path"]
    label = int(row["label"])

    if label not in LABEL_TO_CLASS:
        continue

    if not os.path.exists(dcm_path):
        continue

    class_name = LABEL_TO_CLASS[label]

    base_dir = f"Image_Results/{DB_NAME}/{class_name}"
    SAVE_ORG = f"{base_dir}/Original"
    SAVE_ROI = f"{base_dir}/ROI"
    SAVE_TF = f"{base_dir}/Transformer_Features"
    SAVE_OUT = f"{base_dir}/Output"

    for d in [SAVE_ORG, SAVE_ROI, SAVE_TF, SAVE_OUT]:
        os.makedirs(d, exist_ok=True)

    try:
        ds = pydicom.dcmread(dcm_path)
        ct_img = ds.pixel_array.astype(np.float32)
        sop_uid = ds.SOPInstanceUID
    except:
        continue

    img_id = sop_uid[-6:]

    original_img = window_ct_image(ct_img)
    cv2.imwrite(f"{SAVE_ORG}/img_{img_id}.png", original_img)

    roi, found = extract_roi_slice(ct_img)
    if not found:
        continue

    roi_img = window_ct_image(roi)
    plt.imsave(f"{SAVE_ROI}/img_{img_id}.png", roi_img,cmap="gray")

    # Pretrained_transformer_resnet_feature(
    #     roi_img,
    #     f"{SAVE_TF}/img_{img_id}_tf.png"
    # )

    label_text = class_name.replace("_", " ")
    out_img = original_img.copy()

    cv2.putText(out_img, label_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out_img, label_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imwrite(f"{SAVE_OUT}/img_{img_id}_out.png", out_img)

print("\n✅ CSV-based DB3 processing complete.")
