# import SimpleITK as sitk
# import matplotlib.pyplot as plt
#
# # Read MHD file
# mhd_image = sitk.ReadImage("Dataset/Dataset1/subset0/subset0/1.3.6.1.4.1.14519.5.2.1.6279.6001.105756658031515062000744821260.mhd")
#
# # Get shape (dimensions)
# shape = mhd_image.GetSize()  # (width, height, depth)
# print("MHD Shape:", shape)   # e.g., (512, 512, 128)
#
# # Display middle slice
# slice_idx = shape[2] // 2
# img_slice = sitk.GetArrayFromImage(mhd_image)[slice_idx]
#
# plt.figure(figsize=(8, 8))
# plt.imshow(img_slice, cmap='gray')
# plt.title(f'MHD Slice {slice_idx}/{shape[2]} - Shape: {shape}')
# plt.axis('off')
# plt.colorbar()
# plt.show()

import numpy as np

path = ""
