import ast
import cv2
import numpy as np
import pandas as pd


def draw_clean_box(img, x1, y1, x2, y2, color=(0, 255, 0), thickness=6):
    """A cleaner border style instead of fancy corner border"""
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    return img


def draw_label_beside(img, text, x1, y1, x2, y2, pad=10):
    """Draws a modern red label box beside the plate bounding box"""
    label_x1 = x2 + 20
    label_y1 = y1
    label_x2 = x2 + 450
    label_y2 = y1 + 120

    # white background for label
    cv2.rectangle(img, (label_x1, label_y1), (label_x2, label_y2), (255, 255, 255), -1)

    # text in red
    cv2.putText(
        img,
        text,
        (label_x1 + pad, label_y1 + 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.0,
        (0, 0, 255),  # RED COLOR
        7
    )
    return img


# LOAD INTERPOLATED CSV
results = pd.read_csv('./test_interpolated.csv')

# LOAD VIDEO
cap = cv2.VideoCapture('sample.mp4')
fourcc = cv2.VideoWriter_fourcc(*'mp4v')

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# SAVE AS out2.mp4
out = cv2.VideoWriter('./out2.mp4', fourcc, fps, (width, height))

# PRELOAD BEST LICENSE PLATE CROPS
license_plate = {}
for car_id in np.unique(results['car_id']):
    max_ = np.max(results[results['car_id'] == car_id]['license_number_score'])
    best_row = results[(results['car_id'] == car_id) &
                       (results['license_number_score'] == max_)].iloc[0]

    license_plate[car_id] = {
        'license_plate_number': best_row['license_number']
    }

frame_nmr = -1
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

# PROCESS VIDEO
ret = True
while ret:
    ret, frame = cap.read()
    frame_nmr += 1

    if not ret:
        break

    df_ = results[results['frame_nmr'] == frame_nmr]

    for _, row in df_.iterrows():
        # CAR BOUNDING BOX
        car_x1, car_y1, car_x2, car_y2 = ast.literal_eval(
            row['car_bbox'].replace('[ ', '[').replace('   ', ' ')
                         .replace('  ', ' ').replace(' ', ',')
        )

        draw_clean_box(frame, int(car_x1), int(car_y1), int(car_x2), int(car_y2),
                       color=(0, 255, 0), thickness=9)

        # LICENSE PLATE BOUNDING BOX
        x1, y1, x2, y2 = ast.literal_eval(
            row['license_plate_bbox'].replace('[ ', '[').replace('   ', ' ')
                                     .replace('  ', ' ').replace(' ', ',')
        )
        draw_clean_box(frame, int(x1), int(y1), int(x2), int(y2),
                       color=(0, 0, 255), thickness=6)

        # LICENSE NUMBER TEXT
        plate_text = license_plate[row['car_id']]['license_plate_number']

        # SHOW RED LABEL BESIDE THE PLATE
        draw_label_beside(
            frame,
            plate_text,
            int(x1), int(y1), int(x2), int(y2)
        )

    out.write(frame)

out.release()
cap.release()

print("Visualization completed! Output saved as out2.mp4")
