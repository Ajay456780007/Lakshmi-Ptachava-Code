import SimpleITK as sitk
import numpy as np
import cv2
import os

import cv2
import numpy as np
from keras.layers import GlobalMaxPooling1D
from tensorflow.keras.applications import ResNet101
from tensorflow.keras.applications.resnet import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras import layers
import tensorflow as tf
import matplotlib.pyplot as plt
from transformers import ViTFeatureExtractor

# from transformers import ViTImageProcessor as ViTFeatureExtractor


from Feature_Extraction.Radiomics.trans import PositionalEmbedding, Encoder, MultiheadAttention
import pydicom
import SimpleITK as sitk


# -------------------------------
# LOAD MHD
# -------------------------------
def load_mhd(path):
    img_itk = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img_itk)  # (Z, H, W)
    return arr


# -------------------------------
# ROI EXTRACTION (MASK-BASED)
# -------------------------------
def extract_roi_slice(ct_slice, thr_low=-600, thr_high=200, min_area=50):
    """
    Returns:
        roi_img (uint8) : black background + ROI
        original_img (uint8)
        found (bool)
    """

    # Normalize slice to 0–255
    ct_norm = ct_slice.astype(np.float32)
    ct_norm = (ct_norm - ct_norm.min()) / (ct_norm.ptp() + 1e-8)
    ct_uint8 = (ct_norm * 255).astype(np.uint8)

    # Threshold in HU
    mask = np.logical_and(ct_slice >= thr_low,
                          ct_slice <= thr_high).astype(np.uint8) * 255

    # Morphological cleaning
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None, ct_uint8, False

    # Largest contour
    areas = [cv2.contourArea(c) for c in contours]
    max_idx = int(np.argmax(areas))
    if areas[max_idx] < min_area:
        return None, ct_uint8, False

    cnt = contours[max_idx]

    # Create ROI mask
    roi_mask = np.zeros_like(ct_uint8)
    cv2.drawContours(roi_mask, [cnt], -1, 255, thickness=-1)

    # Apply mask → everything else black
    roi_img = np.zeros_like(ct_uint8)
    roi_img[roi_mask == 255] = ct_uint8[roi_mask == 255]

    return roi_img, ct_uint8, True


# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":

    # ct_path = r"Dataset/Dataset1/subset0/subset0/1.3.6.1.4.1.14519.5.2.1.6279.6001.105756658031515062000744821260.mhd"
    # mask_path = "Dataset/Dataset1/seg-lungs-LUNA16/seg-lungs-LUNA16/1.3.6.1.4.1.14519.5.2.1.6279.6001.105756658031515062000744821260.mhd"

    ct_path = r"Dataset/Dataset1/subset0/subset0/1.3.6.1.4.1.14519.5.2.1.6279.6001.128023902651233986592378348912.mhd"
    mask_path = "Dataset/Dataset1/seg-lungs-LUNA16/seg-lungs-LUNA16/1.3.6.1.4.1.14519.5.2.1.6279.6001.128023902651233986592378348912.mhd"


    # ct_path = r"Dataset/Dataset1/subset0/subset0/1.3.6.1.4.1.14519.5.2.1.6279.6001.108197895896446896160048741492.mhd"
    # mask_path = "Dataset/Dataset1/seg-lungs-LUNA16/seg-lungs-LUNA16/1.3.6.1.4.1.14519.5.2.1.6279.6001.108197895896446896160048741492.mhd"

    SAVE_ORG = "Image_Results/DB1/Original/Sample2/"
    SAVE_ROI = "Image_Results/DB1/ROI/Sample2"
    SAVE_OUTPUT = "Image_Results/DB1/Output/Sample2"  # New output folder

    os.makedirs(SAVE_ORG, exist_ok=True)
    os.makedirs(SAVE_ROI, exist_ok=True)
    os.makedirs(SAVE_OUTPUT, exist_ok=True)

    ct_vol = load_mhd(ct_path)
    mask_vol = load_mhd(mask_path)  # Load mask volume
    num_slices = ct_vol.shape[0]

    print("Total slices:", num_slices)

    saved_count = 0
    #
    for z in range(num_slices):
        ct_slice = ct_vol[z]
        mask_slice = mask_vol[z]  # Get corresponding mask slice

        roi_img, original_img, found = extract_roi_slice(
            ct_slice,
            thr_low=-800,
            thr_high=530,
            min_area=50
        )

        # Save original slice
        org_path = os.path.join(SAVE_ORG, f"slice_{z:03d}.png")
        cv2.imwrite(org_path, original_img)

        # Save ROI slice ONLY if found
        if found:
            roi_path = os.path.join(SAVE_ROI, f"slice_{z:03d}.png")
            cv2.imwrite(roi_path, roi_img)
            saved_count += 1

        # Check mask for abnormality (unique values > 1)
        unique_vals = np.unique(mask_slice)
        is_abnormal = len(unique_vals[unique_vals > 1]) > 0

        print(f"The unique value count in mask slice{z} is:",unique_vals)

        # Create labeled copy of original image
        label_img = original_img.copy()
        label_text = "ABNORMAL" if is_abnormal else "NORMAL"

        # Add text overlay (top-left corner, white text with black outline)
        cv2.putText(label_img, label_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(label_img, label_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    #
        # Save labeled image
        output_path = os.path.join(SAVE_OUTPUT, f"slice_{z:03d}_labeled.png")
        cv2.imwrite(output_path, label_img)

        from PIL import Image


        def Pretrained_transformer_resnet_feature(image):
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image.astype('uint8'))

            image = np.repeat(np.asarray(image)[:, :, None], 3, axis=2)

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
            output_path2 = os.path.join("Image_Results/DB1/Transformer_Features/Sample2", f"slice_{z:3d}_tf.png")
            # cv2.imwrite(output_path2, out11)
            # Normalize to [0,1] range for plt.imsave
            if out11.max() > 1.0:
                out11_norm = (out11 - out11.min()) / (out11.max() - out11.min())
            else:
                out11_norm = out11

            # Ensure correct data type and range
            out11_norm = out11_norm.astype(np.float32)
            out11_norm = np.clip(out11_norm, 0, 1)
            os.makedirs("Image_Results/DB1/Transformer_Features/Sample2",exist_ok=True)
            plt.imsave(output_path2, out11_norm)

            vit_feat = numpy_image1.reshape(numpy_image1.shape[0], numpy_image1.shape[1],
                                            numpy_image1.shape[2] * numpy_image1.shape[3])

            return vit_feat


        def Resnet_feat(img):
            model = ResNet101(include_top=False, weights="imagenet", pooling="avg")

            model = Model(model.inputs, model.output)

            # img = prepare_slice_for_resnet(img)
            img = np.expand_dims(img, axis=0)
            feat = model.predict(img, verbose=0)[0]
            # resnet_seq.append(feat)
            return feat


        # mhd_image = sitk.ReadImage(
        #     "../Dataset/Dataset1/subset0/subset0/1.3.6.1.4.1.14519.5.2.1.6279.6001.105756658031515062000744821260.mhd")
        # img_slice = sitk.GetArrayFromImage(mhd_image)

        # if len(ct_slice.shape) == 3:
        #     img_slice_2d = img_slice[img_slice.shape[0] // 2]
        # else:
        #     img_slice_2d = img_slice

        out = Pretrained_transformer_resnet_feature(ct_slice)
        print(f"Transformer features shape: {out.shape}")
        img1 = Resnet_feat(out)
        print("The features of shape:", img1.shape)

    print(f"ROI extracted for {saved_count} slices")
