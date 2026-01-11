import pydicom
import numpy as np
import cv2
import os

from keras import Model
from keras.src.applications import ResNet101
from matplotlib import pyplot as plt
from transformers import ViTFeatureExtractor
from PIL import Image
from keras.utils import plot_model


# from Feature_Extraction.pre_trained_trans_resnet import Pretrained_transformer_resnet_feature


# -------------------------------
# LOAD DICOM (SINGLE SLICE)
# -------------------------------
def load_dcm(path):
    ds = pydicom.dcmread(path)
    img = ds.pixel_array.astype(np.float32)
    return img


# -------------------------------
# CT WINDOWING (FOR ORIGINAL)
# -------------------------------
def window_ct_image(ct_slice, wl=40, ww=400):
    low = wl - ww // 2
    high = wl + ww // 2
    ct = np.clip(ct_slice, low, high)
    ct = (ct - low) / (high - low)
    return (ct * 255).astype(np.uint8)


# -------------------------------
# ROI EXTRACTION (IMPROVED WITH UNWANTED CONTOUR REMOVAL)
# -------------------------------
def extract_roi_slice(ct_slice, thr_low=450, thr_high=1200,
                      min_area=50, bottom_frac=0.15):
    h, w = ct_slice.shape

    # Threshold in HU
    mask = np.logical_and(ct_slice >= thr_low,
                          ct_slice <= thr_high).astype(np.uint8) * 255

    # Remove bottom band
    cut = int((1.0 - bottom_frac) * h)
    mask[cut:, :] = 0

    # Morphology to clean noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Find all contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, False

    # Filter contours by area
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not valid_contours:
        return None, False

    if len(valid_contours) == 1:
        # Only one contour, use it
        largest_cnt = valid_contours[0]
    else:
        # Multiple contours: select largest one, remove others (unwanted areas)
        areas = [cv2.contourArea(c) for c in valid_contours]
        idx = np.argmax(areas)
        largest_cnt = valid_contours[idx]
        print(f"Selected largest contour (area {areas[idx]}), ignored {len(valid_contours) - 1} smaller ones.")

    # Create ROI mask with only the selected contour
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(roi_mask, [largest_cnt], -1, 255, thickness=-1)

    # Apply mask to keep original HU values
    roi = np.zeros_like(ct_slice)
    roi[roi_mask == 255] = ct_slice[roi_mask == 255]

    return roi, True


def Pretrained_transformer_resnet_feature(image,disease):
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
    output_path2 = os.path.join(f"Image_Results/DB2/{disease}/Transformer_Features/", f"img_{img_id:04d}_tf.png")
    # cv2.imwrite(output_path2, out11)
    # Normalize to [0,1] range for plt.imsave
    if out11.max() > 1.0:
        out11_norm = (out11 - out11.min()) / (out11.max() - out11.min())
    else:
        out11_norm = out11

    # Ensure correct data type and range
    out11_norm = out11_norm.astype(np.float32)
    out11_norm = np.clip(out11_norm, 0, 1)
    os.makedirs(f"Image_Results/DB2/{disease}/Transformer_Features/", exist_ok=True)
    plt.imsave(output_path2, out11_norm)

    vit_feat = numpy_image1.reshape(numpy_image1.shape[0], numpy_image1.shape[1],
                                    numpy_image1.shape[2] * numpy_image1.shape[3])

    return vit_feat


def Resnet_feat(img):
    model = ResNet101(include_top=False, weights="imagenet", pooling="avg")

    model = Model(model.inputs, model.get_layer("conv5_block3_2_relu").output)

    plot_model(model, to_file="Architectures/Resnet_feature_check.png", show_shapes=True, show_layer_names=True,
               show_layer_activations=True, show_dtype=True)
    # img = prepare_slice_for_resnet(img)
    img = np.expand_dims(img, axis=0)
    feat = model.predict(img, verbose=0)[0]
    feat = np.squeeze(feat)
    # resnet_seq.append(feat)
    return feat


# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":

    DB = ["DB2", "DB3"]
    for DB1 in DB:
        if DB1 == "DB2":
            paths = [
                "Dataset/Dataset2/Lung_Dx-E0002/Lung_Dx-A0170/12-02-2010-NA-PET03CBMWholebodyFirstHead Adult-02190/9.000000-Thorax  1.0  B31f-46132",
                "Dataset/Dataset2/Lung_Dx-E0002/Lung_Dx-B0012/02-25-2009-NA-ThoraxAThoraxRoutine Adult-82881/2.000000-ThoraxRoutine  5.0.0  B70f-54277",
                "Dataset/Dataset2/Lung_Dx-E0002/Lung_Dx-E0002/03-21-2009-NA-ThoraxThoraxabdo Adult-84326/2.000000-ThoraxRoutine  5.0.0  B70f-97697",
                "Dataset/Dataset2/Lung_Dx-E0002/Lung_Dx-G0012/04-03-2009-NA-CHC-88590/2.000000-A phase 5mm Stnd SS50-77334"
                ]
            disease = ["Adenocarcinoma", "Carcinoma", "Large Cell Carcinoma", "Squamous Cell Carcinoma"]
            for index, path in enumerate(paths):

                DICOM_ROOT = path

                SAVE_ORG = f"Image_Results/{DB1}/{disease[index]}/Original"
                SAVE_ROI = f"Image_Results/{DB1}/{disease[index]}/ROI"
                SAVE_TF = f"Image_Results/{DB1}/{disease[index]}/Transformer_Features/"
                SAVE_OUTPUT = f"Image_Results/{DB1}/{disease[index]}/Output/"

                os.makedirs(SAVE_ORG, exist_ok=True)
                os.makedirs(SAVE_ROI, exist_ok=True)
                os.makedirs(SAVE_TF, exist_ok=True)
                os.makedirs(SAVE_OUTPUT, exist_ok=True)

                label_text = "Adenocarcinoma"
                dcm_files = []
                for root, _, files in os.walk(DICOM_ROOT):
                    for f in files:
                        if f.lower().endswith(".dcm"):
                            dcm_files.append(os.path.join(root, f))

                img_id = 0
                roi_count = 0

                for dcm_path in dcm_files:
                    try:
                        ct_slice = load_dcm(dcm_path)
                        if ct_slice.ndim != 2:
                            continue

                        # Save original windowed image
                        original_img = window_ct_image(ct_slice)
                        cv2.imwrite(
                            os.path.join(SAVE_ORG, f"img_{img_id:04d}.png"),
                            original_img
                        )
                        print("Saving Original Image in :",SAVE_ORG)

                        # Extract ROI (now removes unwanted areas via largest contour)
                        roi_slice, found = extract_roi_slice(ct_slice)

                        out = Pretrained_transformer_resnet_feature(roi_slice,disease[index])
                        print(f"Transformer features shape: {out.shape}")
                        # img1 = Resnet_feat(out)
                        # print("Resnet Output:",img1.shape)
                        # plt.imshow(img1)
                        # plt.show()
                        # print("The features of shape:", img1.shape)

                        cv2.putText(original_img, label_text, (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 4, cv2.LINE_AA)
                        cv2.putText(original_img, label_text, (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
                        #
                        # Save labeled image
                        output_path = os.path.join(SAVE_OUTPUT, f"img_{img_id:04d}_output.png")
                        cv2.imwrite(output_path, original_img)

                        if found:
                            roi_img = window_ct_image(roi_slice)
                            plt.imsave(
                                os.path.join(SAVE_ROI, f"img_{img_id:04d}.png"),
                                roi_img,cmap="gray"
                            )
                            roi_count += 1

                        else:
                            print(f"No valid ROI found for img_{img_id:04d}")

                        img_id += 1

                    except Exception as e:
                        print(f"Skipping {dcm_path}: {e}")

                print(f"Processing complete. ROIs extracted and cleaned for {roi_count}/{img_id} images.")
