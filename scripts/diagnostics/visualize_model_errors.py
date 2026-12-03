
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import Patch
from ultralytics import FastSAM, YOLOE

from scripts.r.compute_access_obstruction import (
    create_access_zones,
    compute_obstruction_mask,
)

from scripts.r.evaluate_r_gt import load_gt_mask

from scripts.r.evaluate_r_yoloe_test import (
    MODEL_NAME,
    PROMPTS,
    get_yoloe_obstacle_mask,
    compute_r,
)


ROOT = Path("data/real_extension_v3/selected")
ANN = Path("annotations/cvat_real_extension_v3")
OUT = Path("outputs/model_error_examples")

OUT.mkdir(parents=True, exist_ok=True)

CASES = [
    ("S0", "v3_0001.jpg"),
    ("S1", "v3_0017.png"),
    ("S2", "v3_0023.png"),
    ("S3", "v3_0024.png"),
]


def overlay(image, mask, color, alpha=0.4):
    result = image.copy()
    m = mask.astype(bool)

    result[m] = (
        (1 - alpha) * result[m]
        + alpha * np.array(color)
    ).astype(np.uint8)

    return result


def draw_contour(image, mask, color):
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    cv2.drawContours(
        image, contours, -1, color, 2
    )


def visualize(image, fire, obstacle, z1, z2):
    vis = image.copy()

    # Obstacle mask
    vis = overlay(
        vis, obstacle, [200, 30, 180], 0.5
    )

    # Contours
    draw_contour(vis, fire, (0, 200, 0))
    draw_contour(vis, z1, (255, 80, 0))
    draw_contour(vis, z2, (0, 160, 255))

    return vis


def main():
    fastsam = FastSAM("FastSAM-s.pt")

    yoloe = YOLOE(MODEL_NAME)
    yoloe.set_classes(PROMPTS)

    plt.rcParams["font.family"] = "DejaVu Sans"

    fig, axes = plt.subplots(
        len(CASES), 4,
        figsize=(12, 12),
        squeeze=False,
    )

    for i, (scenario, name) in enumerate(CASES):

        image_path = ROOT / scenario / name

        label_path = (
            ANN / "test" / "labels"
            / f"{Path(name).stem}.txt"
        )

        image_bgr = cv2.imread(str(image_path))

        if image_bgr is None:
            raise FileNotFoundError(image_path)

        image = cv2.cvtColor(
            image_bgr, cv2.COLOR_BGR2RGB
        )

        # Ground truth masks
        fire = load_gt_mask(
            label_path,
            image.shape,
            class_id=0,
        )

        gt_obstacle = load_gt_mask(
            label_path,
            image.shape,
            class_id=1,
        )

        if fire.sum() == 0:
            raise ValueError(f"No fire mask: {name}")

        # Identical access zones for all methods
        z1, z2, info = create_access_zones(fire)

        # FastSAM
        fast_mask, fast_info = compute_obstruction_mask(
            image_path=image_path,
            fire_mask=fire,
            z1=z1,
            z2=z2,
            fastsam_model=fastsam,
        )

        # YOLOE
        yoloe_mask, candidates = get_yoloe_obstacle_mask(
            model=yoloe,
            image_path=image_path,
            fire_mask=fire,
            z1=z1,
            z2=z2,
        )

        # Compute r with original weights 0.7/0.3
        _, _, r_gt = compute_r(
            gt_obstacle, z1, z2, info["z2_valid"]
        )

        _, _, r_fast = compute_r(
            fast_mask, z1, z2, info["z2_valid"]
        )

        _, _, r_yoloe = compute_r(
            yoloe_mask, z1, z2, info["z2_valid"]
        )

        panels = [
            image,
            visualize(image, fire, gt_obstacle, z1, z2),
            visualize(image, fire, fast_mask, z1, z2),
            visualize(image, fire, yoloe_mask, z1, z2),
        ]

        titles = [
            f"{scenario}: {Path(name).stem}",
            f"Разметка\nr = {r_gt:.3f}",
            f"FastSAM\nr = {r_fast:.3f}",
            f"YOLOE-11s-seg\nr = {r_yoloe:.3f}",
        ]

        for j in range(4):
            ax = axes[i, j]
            ax.imshow(panels[j])
            ax.set_title(titles[j], fontsize=11)
            ax.axis("off")

            plt.imsave(
                OUT / f"{Path(name).stem}_{j}.png",
                panels[j],
            )

        classes = [
            c["class_name"]
            for c in candidates
        ]

        print(
            f"{name} | "
            f"GT={r_gt:.6f} | "
            f"FastSAM={r_fast:.6f} | "
            f"YOLOE={r_yoloe:.6f} | "
            f"Classes={classes}"
        )

    legend = [
        Patch(color="#00C800", label="Огнетушитель"),
        Patch(color="#FF5000", label="Зона Z₁"),
        Patch(color="#00A0FF", label="Зона Z₂"),
        Patch(color="#C81EB4", label="Препятствие"),
    ]

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=4,
        fontsize=10,
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])

    fig.savefig(
        OUT / "figure4_model_errors.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()

    print("Saved to:", OUT)


if __name__ == "__main__":
    main()

