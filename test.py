# # import SimpleITK as sitk
# # import matplotlib.pyplot as plt
# # import numpy as np
# # from pathlib import Path
# # import time
# #
# #
# # def display_dcm_slices_mhd(mhd_path, pause_time=0.1, hu_min=-1000, hu_max=400):
# #     """
# #     Read MHD file and display slices sequentially using matplotlib.
# #
# #     Args:
# #         mhd_path: Path to MHD file
# #         pause_time: Seconds between slices
# #         hu_min, hu_max: HU window for normalization
# #     """
# #     # Read MHD file
# #     print(f"Loading {mhd_path}...")
# #     image = sitk.ReadImage(str(mhd_path))
# #     ct_vol = sitk.GetArrayFromImage(image)  # Shape: (Z, H, W)
# #
# #     print(f"CT volume shape: {ct_vol.shape}")
# #     print(f"HU range: {ct_vol.min():.1f} to {ct_vol.max():.1f}")
# #
# #     # Normalize to 0-1 range
# #     ct_normalized = np.clip((ct_vol - hu_min) / (hu_max - hu_min), 0, 1)
# #
# #     print(f"Displaying {ct_vol.shape[0]} slices with {pause_time}s pause...")
# #     print("Close plot window or Ctrl+C to stop")
# #
# #     for z in range(ct_vol.shape[0]):
# #         plt.clf()  # Clear previous plot
# #
# #         # Display slice
# #         plt.imshow(ct_normalized[z], cmap='gray', vmin=0, vmax=1)
# #         plt.title(f'Slice {z + 1}/{ct_vol.shape[0]} | HU: [{hu_min}, {hu_max}]')
# #         plt.axis('off')
# #         plt.tight_layout()
# #
# #         plt.pause(pause_time)  # Pause for specified time
# #
# #         # Optional: Break on key press (works in interactive mode)
# #         if plt.get_fignums():  # Check if figure still exists
# #             pass
# #
# #     plt.close()
# #     print("Display finished!")
# #
# #
# # # Usage
# # if __name__ == "__main__":
# #     mhd_path = "Dataset/Dataset1/subset0/subset0/1.3.6.1.4.1.14519.5.2.1.6279.6001.108197895896446896160048741492.mhd"
# #
# #     # Enable interactive mode for smooth animation
# #     plt.ion()
# #
# #     # Display with 0.1 second pause
# #     display_dcm_slices_mhd(mhd_path, pause_time=0.1, hu_min=-1000, hu_max=400)
# import os
#
# import numpy as np
# import matplotlib.pyplot as plt
# import cv2
#
# # img = cv2.imread("Image_Results/DB1/Segmented_area_from_radiomics/slice_001.png")
# #
# # plt.imshow(img)
# # plt.show()
#
# import numpy as np
# import pandas as pd
#
# # data = pd.read_csv("Results/DB2/Comparative_Analysis/Bar/Accuracy (%)__Graph.csv",header=None, index_col=False)
# #
# # df = data.iloc[1:,1:]
# # new_data = df.to_numpy(dtype=float)
# #
# # #
# # # data.drop(data.index[0], inplace=True)
# # # new_data = np.array(data)
# #
# # print(new_data)
#
# # path = "Results/DB2/Comparative_Analysis/Bar"
# #
# # save_path = "Analysis/Comparative_Analysis/DB2/"
# #
# # save_file_names = ["ACC_1.npy", "F1score_1.npy", "PRE_1.npy", "REC_1.npy", "SEN_1.npy", "SPE_1.npy"]
# #
# # all_files = os.listdir(path)
# #
# # csv_files = [file for file in all_files if file.endswith(".csv")]
# #
# # for index, new_file in enumerate(csv_files):
# #     new_path = os.path.join(path, new_file)
# #     data = pd.read_csv(new_path)
# #     new_data = data.iloc[1:,1:]
# #     new_data1 = new_data.to_numpy(dtype=float)
# #     save1 = os.path.join(save_path, save_file_names[index])
# #     np.save(save1, new_data1)
#
# import os
# import pydicom
# import xml.etree.ElementTree as ET
# from collections import defaultdict
#
# # =====================================================
# # STEP 1: GET ALL DICOM FILES + METADATA
# # =====================================================
# import os
# import pydicom
# import xml.etree.ElementTree as ET
#
#
# # def load_dicoms(dcm_root):
# #     """
# #     Returns:
# #         dict: {SOPInstanceUID: dicom_file_path}
# #     """
# #     dicoms = {}
# #
# #     for root, _, files in os.walk(dcm_root):
# #         for f in files:
# #             if f.lower().endswith(".dcm"):
# #                 path = os.path.join(root, f)
# #                 ds = pydicom.dcmread(path, stop_before_pixels=True)
# #
# #                 dicoms[ds.SOPInstanceUID] = path
# #
# #     return dicoms
# #
# #
# # # =====================================================
# # # STEP 2: PARSE ALL XML FILES
# # # =====================================================
# # def parse_all_xml(xml_root):
# #     """
# #     Returns:
# #         list of dicts: [{sop_uid, label}]
# #     """
# #     xml_data = []
# #
# #     for root_dir, _, files in os.walk(xml_root):
# #         for f in files:
# #             if not f.endswith(".xml"):
# #                 continue
# #
# #             xml_path = os.path.join(root_dir, f)
# #             tree = ET.parse(xml_path)
# #             root = tree.getroot()
# #
# #             # Namespace handling (MANDATORY)
# #             ns = {"lidc": root.tag.split("}")[0].strip("{")}
# #
# #             # ---- Each XML = one CT series ----
# #             for nodule in root.findall(".//lidc:unblindedReadNodule", ns):
# #
# #                 malignancy = nodule.findtext(
# #                     "lidc:characteristics/lidc:malignancy",
# #                     namespaces=ns
# #                 )
# #
# #                 if malignancy is None:
# #                     continue
# #
# #                 malignancy = int(malignancy)
# #
# #                 # ---- Each ROI belongs to one DICOM slice ----
# #                 for roi in nodule.findall("lidc:roi", ns):
# #                     sop_uid = roi.findtext(
# #                         "lidc:imageSOP_UID",
# #                         namespaces=ns
# #                     )
# #
# #                     if sop_uid is None:
# #                         continue
# #
# #                     xml_data.append({
# #                         "sop_uid": sop_uid,
# #                         "label": malignancy
# #                     })
# #
# #     return xml_data
# #
# #
# # # =====================================================
# # # STEP 3: MATCH DICOM ↔ XML
# # # =====================================================
# # def match_dicoms_with_labels(dicoms, xml_data):
# #     """
# #     dicoms: dict {SOPInstanceUID: path}
# #     xml_data: list {sop_uid, label}
# #     """
# #     results = []
# #
# #     for item in xml_data:
# #         sop = item["sop_uid"]
# #         label = item["label"]
# #
# #         if sop in dicoms:
# #             results.append({
# #                 "dcm_path": dicoms[sop],
# #                 "label": label
# #             })
# #         else:
# #             print("⚠️ DICOM not found for SOP UID:", sop)
# #
# #     return results
# #
# #
# # # =====================================================
# # # STEP 4: RUN EVERYTHING
# # # =====================================================
# # if __name__ == "__main__":
# #     DCM_FOLDER = "Dataset/Dataset3/LIDC-IDRI-0001-0200/LIDC-IDRI-0036/01-01-2000-NA-NA-49231/3000521.000000-NA-18990"
# #     DCM_FOLDER2 = r"Dataset/Dataset3/LIDC-IDRI-0001-0200/LIDC-IDRI-0049/01-01-2000-NA-NA-35347/3000627.000000-NA-75427"
# #     XML_FOLDER = r"Dataset/Dataset3/LIDC-XML-only/tcia-lidc-xml"
# #
# #     print("Loading DICOM files...")
# #     dicoms = load_dicoms(DCM_FOLDER)
# #     print(f"Found {len(dicoms)} DICOM slices")
# #
# #     print("Parsing XML annotations...")
# #     xml_data = parse_all_xml(XML_FOLDER)
# #     print(f"Found {len(xml_data)} annotated ROIs")
# #
# #     print("Matching DICOMs with XML labels...")
# #     matches = match_dicoms_with_labels(dicoms, xml_data)
# #
# #     print("\n===== RESULTS =====")
# #     for m in matches:
# #         print(m["dcm_path"], "→ Label:", m["label"])
#
# # new_path = "Dataset/Dataset3/LIDC-IDRI-0001-0200/"
# #
# # folders = os.listdir(new_path)
# #
# # sub_folders = [os.path.join(new_path, file) for file in folders]
# #
# # for i in sub_folders:
# #     data = os.listdir(i)
# #     for d in data:
# #         ff = os.path.join(i,d)
# #         dcm_files = os.listdir(ff)
# #         for img in dcm_files:
# #             dcm_img = # here read the dcm file
#
#
#
# import os
# import csv
# import pydicom
# import xml.etree.ElementTree as ET
#
# # ======================================================
# # PATHS
# # ======================================================
# DICOM_ROOT = "Dataset/Dataset3/LIDC-IDRI-0001-0200/"
# XML_ROOT   = "Dataset/Dataset3/LIDC-XML-only/tcia-lidc-xml"
# OUTPUT_CSV = "LIDC_DICOM_labels.csv"
#
# # ======================================================
# # STEP 1: PARSE ALL XML → sop_uid → label
# # ======================================================
# print("Parsing XML files...")
#
# sop_to_label = {}
#
# for root_dir, _, files in os.walk(XML_ROOT):
#     for f in files:
#         if not f.endswith(".xml"):
#             continue
#
#         xml_path = os.path.join(root_dir, f)
#         tree = ET.parse(xml_path)
#         root = tree.getroot()
#
#         # Namespace (MANDATORY for LIDC)
#         ns = {"lidc": root.tag.split("}")[0].strip("{")}
#
#         for nodule in root.findall(".//lidc:unblindedReadNodule", ns):
#             malignancy = nodule.findtext(
#                 "lidc:characteristics/lidc:malignancy",
#                 namespaces=ns
#             )
#             if malignancy is None:
#                 continue
#
#             malignancy = int(malignancy)
#
#             for roi in nodule.findall("lidc:roi", ns):
#                 sop_uid = roi.findtext("lidc:imageSOP_UID", namespaces=ns)
#                 if sop_uid:
#                     sop_to_label[sop_uid] = malignancy
#
# print("Total labeled SOPs found:", len(sop_to_label))
#
# # ======================================================
# # STEP 2: WALK THROUGH ALL DICOM FILES
# # ======================================================
# print("Scanning DICOM folders...")
#
# rows = []
#
# for root, _, files in os.walk(DICOM_ROOT):
#     for f in files:
#         if not f.lower().endswith(".dcm"):
#             continue
#
#         dcm_path = os.path.join(root, f)
#
#         try:
#             ds = pydicom.dcmread(dcm_path, stop_before_pixels=True)
#             sop_uid = ds.SOPInstanceUID
#         except:
#             continue
#
#         # Match with XML
#         if sop_uid in sop_to_label:
#             rows.append([
#                 dcm_path,
#                 sop_uid,
#                 sop_to_label[sop_uid]
#             ])
#
# print("Matched DICOM slices:", len(rows))
#
# # ======================================================
# # STEP 3: SAVE CSV
# # ======================================================
# print("Saving CSV...")
#
# with open(OUTPUT_CSV, "w", newline="") as f:
#     writer = csv.writer(f)
#     writer.writerow(["dcm_path", "sop_uid", "label"])
#     writer.writerows(rows)
#
# print("CSV saved as:", OUTPUT_CSV)
# print("DONE ✅")
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from transformers import ViTFeatureExtractor


def Pretrained_transformer_resnet_feature(image):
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
    # output_path2 = os.path.join(f"Image_Results/DB2/{disease}/Transformer_Features/", f"img_{index:04d}_tf.png")
    # cv2.imwrite(output_path2, out11)
    # Normalize to [0,1] range for plt.imsave
    if out11.max() > 1.0:
        out11_norm = (out11 - out11.min()) / (out11.max() - out11.min())
    else:
        out11_norm = out11

    # Ensure correct data type and range
    out11_norm = out11_norm.astype(np.float32)
    out11_norm = np.clip(out11_norm, 0, 1)
    # os.makedirs(f"Image_Results/DB3/{disease}/Transformer_Features/", exist_ok=True)
    # plt.imsave(output_path2, out11_norm)

    vit_feat = numpy_image1.reshape(numpy_image1.shape[0], numpy_image1.shape[1],
                                    numpy_image1.shape[2] * numpy_image1.shape[3])

    return out11_norm

path="Image_Results/DB3/Highly_Malignant/ROI/img_005596.png"

img = cv2.imread(path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

out = Pretrained_transformer_resnet_feature(img)

plt.subplot(1,2,1)
plt.imshow(out)
plt.title("output")
plt.subplot(1,2,2)
plt.title("input")
plt.imshow(img)
plt.show()