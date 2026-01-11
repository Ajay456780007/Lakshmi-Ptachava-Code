import matplotlib.pyplot as plt
from rembg import remove
import cv2
import os

base_path = "Image_Results/DB3/Indeterminate/ROI"
images = os.listdir(base_path)
for index,imag in enumerate(images):
    path = os.path.join(base_path,imag)
    img = cv2.imread(path)

    removed_bg = remove(img)

    removed_bg = cv2.cvtColor(removed_bg, cv2.COLOR_BGRA2GRAY)
    plt.imsave(path,removed_bg,cmap="gray")
    print(f"Completed {index}")
    plt.close()
