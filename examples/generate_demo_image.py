from pathlib import Path

import cv2
import numpy as np


def draw_branch(image, start, angle, length, thickness, depth, rng):
    if depth <= 0 or length <= 10:
        return

    x, y = start
    end_x = int(x + np.cos(angle) * length)
    end_y = int(y + np.sin(angle) * length)

    cv2.line(image, (int(x), int(y)), (end_x, end_y), color=(35, 35, 35), thickness=max(1, thickness))

    branch_count = rng.integers(1, 4)
    for _ in range(branch_count):
        new_angle = angle + rng.uniform(-0.9, 0.9)
        new_length = length * rng.uniform(0.35, 0.72)
        new_thickness = max(1, thickness - 1)
        point_fraction = rng.uniform(0.35, 0.9)
        branch_x = int(x + (end_x - x) * point_fraction)
        branch_y = int(y + (end_y - y) * point_fraction)
        draw_branch(image, (branch_x, branch_y), new_angle, new_length, new_thickness, depth - 1, rng)


def main():
    rng = np.random.default_rng(42)
    image = np.full((900, 700, 3), 245, dtype=np.uint8)

    for root_x in [250, 340, 420]:
        draw_branch(
            image=image,
            start=(root_x, 60),
            angle=np.pi / 2 + rng.uniform(-0.15, 0.15),
            length=rng.uniform(260, 360),
            thickness=4,
            depth=7,
            rng=rng,
        )

    noise = rng.normal(0, 4, image.shape).astype(np.int16)
    noisy = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    out = Path(__file__).resolve().parent / "demo_roots.png"
    cv2.imwrite(str(out), noisy)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
