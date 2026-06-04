import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from tkinter import filedialog
import tkinter as tk

from typing import List, Tuple
from pathlib import Path
import secrets
import json

try:
    from nikon_automation.utility_fns import plot_detected_flakes
except ImportError:
    from utility_fns import plot_detected_flakes

SEG_MODEL = "M2F"
CLS_MODEL = "AMM"
PP_MODEL = "L2"

SCORE_THRESHOLD = 0.1
MIN_CLASS_OCCUPANCY = 0.5
SIZE_THRESHOLD = 200

PP_REFERENCE_MODEL = "simple_postprocessor"
PP_TRAINING_MASKS_DIR = r"C:\Users\2DFab\Documents\Software\autoflakedet\model_training\postprocessing_training_data"
PP_ANNOTATIONS_FILE = "annotations.json"

from maskterial import MaskTerial, load_models
from maskterial.structures import Flake

import logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(name)s - %(levelname)s - %(message)s')

PARENT_DIR = Path(__file__).resolve().parent

def save_contours_only(
    image: np.ndarray,
    flakes: list[Flake],
    reference_model = PP_REFERENCE_MODEL,
    input_image_title = "unknown source",
    model_mode="train" # mode is one of ['train', 'test']
):
    # Create black single-channel image
    h, w = image.shape[:2]
    contour_image = np.zeros((h, w), dtype=np.uint8)

    terminal_annotations_save_location = os.path.join(PP_TRAINING_MASKS_DIR, reference_model, model_mode, PP_ANNOTATIONS_FILE)

    def add_entry(key, value=0):
        # Load existing data if it exists
        if os.path.exists(terminal_annotations_save_location):
            with open(terminal_annotations_save_location, "r") as f:
                data = json.load(f)
        else:
            data = {}

        # Update data
        data[key] = value

        # Write back entire JSON
        with open(terminal_annotations_save_location, "w") as f:
            json.dump(data, f, indent=4)

    terminal_save_location = os.path.join(PP_TRAINING_MASKS_DIR, reference_model, model_mode, "masks")
    masklog_file = os.path.join(PP_TRAINING_MASKS_DIR, reference_model, model_mode, "masklog.txt")

    if not os.path.exists(terminal_save_location):
        os.makedirs(terminal_save_location)

    with open(masklog_file, "a") as mf:
        print(f"----- Saving contour detections from {input_image_title} -----", file=mf)
        print(f"----- Saving contour detections from {input_image_title} -----")

    for flake in flakes:
        mask = flake.mask.astype(np.uint8)

        # Find contours
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            contour_slate = contour_image.copy()

            # Draw white contours
            cv2.drawContours(
                contour_slate,
                [contour],
                -1,
                255,   # white color for grayscale image
                -1      # thickness, -1 means filled
            )

            parts = [secrets.token_hex(4) for _ in range(4)]
            hash_string = "-".join(parts)

            cv2.imwrite(os.path.join(terminal_save_location, hash_string + ".png"), contour_slate)
            add_entry(hash_string)
            
            with open(masklog_file, "a") as mf:
                print(f"Saved opaque contour to {hash_string + ".png"}", file=mf)
                print(f"Saved opaque contour to {hash_string + ".png"}")

def display_results(
    image: np.ndarray,
    flakes: list[Flake],
    colors: list[tuple[int, int, int]] = [
        (255, 0, 0),
        (0, 0, 255),
        (0, 255, 0),
        (0, 255, 255),
        (255, 0, 255),
        (255, 41, 255),
    ],
):
    for flake in flakes:
        mask = flake.mask.astype(np.uint8)
        class_id = int(flake.thickness)

        # Draw outline
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, colors[class_id], 2)

        # Get bounding box
        x, y, w, h = cv2.boundingRect(mask)

        # Draw bounding box
        cv2.rectangle(image, (x, y), (x + w, y + h), colors[class_id], 2)

        # Add class label
        label = f"Class {class_id}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2

        # Get text size for background
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, font_scale, thickness
        )

        # Adjust text position to keep it within bounds
        text_y = y - 5 if y - text_height - 10 >= 0 else y + h + text_height + 5
        bg_y1 = text_y - text_height - 5 if y - text_height - 10 >= 0 else y + h
        bg_y2 = text_y + 5 if y - text_height - 10 >= 0 else y + h + text_height + 10

        # Draw background rectangle for text
        cv2.rectangle(image, (x, bg_y1), (x + text_width, bg_y2), colors[class_id], -1)

        # Draw text
        cv2.putText(
            image, label, (x, text_y), font, font_scale, (255, 255, 255), thickness
        )

    fig, axis = plt.subplots(1, 1, figsize=(12, 12), dpi=100)
    plt.imshow(image[:, :, ::-1])
    plt.axis("off")
    plt.show()

class FlakeDetector:
    def __init__(self, segmentation_model_dir, classifier_model_dir, postprocessing_model_dir=None, score_threshold=0.7, min_class_occupancy=0.7, size_threshold=1000):

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        segmentation_model, classification_model, postprocessing_model = load_models(
            seg_model_type=SEG_MODEL if segmentation_model_dir else None,
            seg_model_root=segmentation_model_dir,
            cls_model_type=CLS_MODEL if classifier_model_dir else None,
            cls_model_root=classifier_model_dir,
            pp_model_type=PP_MODEL if postprocessing_model_dir else None,
            pp_model_root=postprocessing_model_dir,
            device=self.device,
        )
        
        self.predictor = MaskTerial(
            segmentation_model=segmentation_model,
            classification_model=classification_model,
            postprocessing_model=postprocessing_model,
            score_threshold=score_threshold,
            min_class_occupancy=min_class_occupancy,
            size_threshold=size_threshold,
            device=self.device,
        )

    def scan_image_for_flakes(self, image_bytes : np.ndarray, display_success_option=False):
        flakes = self.predictor.predict(image_bytes)

        result = len(flakes) > 0
        if display_success_option and result:
            display_results(image_bytes, flakes)

        return result
    

def evaluate_contours_for_directory(reference_model=PP_REFERENCE_MODEL, model_mode="train", size_threshold=1000):
    input_image_directory = filedialog.askdirectory(title="Select images directory to get contours from", 
                                                    initialdir=r"C:\Users\2DFab\Documents\Software\autoflakedet\model_training")
    
    class_dir = filedialog.askdirectory(title="Select a classifier to perform post processing on", 
                                                    initialdir=r"C:\Users\2DFab\Documents\Software\autoflakedet\model_training")
    extensions = [".png", ".jpg"]
    for image_path in Path(input_image_directory).iterdir():

        # Skip non-image files
        if image_path.suffix.lower() not in extensions:
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Failed to load: {image_path}")
            continue

        # variable classifier
        seg_dir = None
        # class_dir = r"C:\Users\2DFab\Documents\Software\autoflakedet\model_training\trained_models\classifiers\thin_hBN_55_images_classifier"
        post_dir = None
        f = FlakeDetector(seg_dir, class_dir, post_dir, size_threshold=size_threshold)

        flakes = f.predictor.predict(image)
        save_contours_only(image, flakes, reference_model, image_path, model_mode)

        # # Detect flakes
        # contains = f.scan_image_for_flakes(image, display_success_option=True)

def print_log():
    log_file = filedialog.askopenfilename(title="Select a log file to print to terminal", 
                                        initialdir=r"C:\Users\2DFab\Documents\Software\autoflakedet\model_training",
                                        filetypes=[("Text files", "*.txt")])
    with open(log_file, "r") as f:
        count = 0

        for line in f:
            print(line, end="")
            count += 1

            if count % 20 == 0:
                input("\nPress Enter to continue...")

        if count % 20 != 0:
            input("\nEnd of file. Press Enter to exit...")

        
## Some utilities for flake detection data saving ##
def save_detection_data(
    filename: str,
    A: List[List[Tuple[float, float]]],
    B: List[Tuple[float, float]]
) -> None:
    """
    Writes A and B to a text file.

    Format:
    - One line per pair (A[i], B[i])
    - A[i] encoded as x1,y1;x2,y2;...
    - B[i] encoded as j,k
    - Separated by |

    Example line:
    1.0,2.0;3.0,4.0|5.0,6.0
    """
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    with open(filename, "w") as f:
        for a_list, (j, k) in zip(A, B):
            a_str = ";".join(f"{x},{y}" for x, y in a_list)
            b_str = f"{j},{k}"
            f.write(f"{a_str}|{b_str}\n")


def load_detection_data(
    filename: str
) -> Tuple[List[List[Tuple[float, float]]], List[Tuple[float, float]]]:
    """
    Reads the file created by save_detection_data() and reconstructs A and B.
    """
    A = []
    B = []

    with open(filename, "r") as f:
        for line in f:
            line = line.strip()

            a_part, b_part = line.split("|")

            # Decode A[i]
            a_list = []
            if a_part:
                for pair_str in a_part.split(";"):
                    x_str, y_str = pair_str.split(",")
                    a_list.append((float(x_str), float(y_str)))

            # Decode B[i]
            j_str, k_str = b_part.split(",")
            b_tuple = (float(j_str), float(k_str))

            A.append(a_list)
            B.append(b_tuple)

    return A, B

def show_detections(plot_title=None):
    start_folder = os.path.join(PARENT_DIR, "flakeDetections")
    logger.info("Load a previous run or the current run of saved detections.")
    root = tk.Tk()
    root.withdraw()
    root.update()
    root.attributes('-topmost', True)

    file_path = filedialog.askopenfilename(
        initialdir=start_folder,
        title="Select a flake detection data text file for displaying a grid view",
        filetypes=[("Text files", "*.txt")]
    )

    if file_path in ("", None):
        logger.info("No detection data selected. Skipping display.")
        return

    flake_points, chip_dims = load_detection_data(file_path)

    for cIdx, (fp, (cw, ch)) in enumerate(zip(flake_points, chip_dims)):
        plot_detected_flakes(fp, cw, ch, chipIdx=cIdx, plot_title=plot_title)

# example usage for testing on samples
if __name__ == "__main__":
    seg_dir = r"C:\Users\2DFab\Documents\Software\autoflakedet\model_training\trained_models\segmentation\baseline_thinHbn_segmenter"
    # seg_dir = r"C:\Users\2DFab\Documents\Software\autoflakedet\model_training\trained_models\segmentation\thinhbn_150ms_segmenter"
    seg_dir = ""
    # class_dir = r"C:\Users\2DFab\Documents\Software\autoflakedet\model_training\trained_models\classifiers\thin_hBN_150ms_classifier"
    class_dir = r"C:\Users\2DFab\Documents\Software\autoflakedet\model_training\trained_models\classifiers\thin_hBN_55_images_classifier"
    # class_dir = r"C:\Users\2DFab\Documents\Software\autoflakedet\model_training\trained_models\classifiers\100x_classifier_51_images_400ms"
    # class_dir = ""
    post_dir = r"C:\Users\2DFab\Documents\Software\autoflakedet\model_training\trained_models\postprocessing\classifier_only_with_55_images_400ms"
    # post_dir = r"C:\Users\2DFab\Documents\Software\autoflakedet\model_training\trained_models\postprocessing\classifier_only_100x_51_images_400ms"
    # post_dir = None
    f = FlakeDetector(seg_dir, class_dir, post_dir, size_threshold=1000)
    image_to_examine = "some_image"
    print("Keep selecting images for flake detection. Select cancel when finished")
    while image_to_examine:
        image_to_examine = filedialog.askopenfilename(title="Select image for flake detection")
        if image_to_examine:
            contains = f.scan_image_for_flakes(cv2.imread(image_to_examine), display_success_option=True)
            print(contains)

    # evaluate_contours_for_directory(model_mode="test")