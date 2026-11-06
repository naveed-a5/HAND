
import cv2
from pathlib import Path

DATASET = Path(
    r"C:\Users\SAMA\OneDrive\Desktop\dataset\LeapGestRecog"
)

for gesture in ["01_palm", "06_index"]:
    folder = DATASET / "00" / gesture
    images = sorted(folder.glob("*"))

    print(f"\n{gesture}: {len(images)} images")

    for image_path in images[:5]:
        image = cv2.imread(str(image_path))

        if image is None:
            continue

        cv2.imshow(gesture, image)
        print(image_path.name, "- Press any key for next image")
        cv2.waitKey(0)

    cv2.destroyAllWindows()

print("Finished viewing samples.")