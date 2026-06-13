from __future__ import annotations


import re

from pathlib import Path

from typing import Dict


import numpy as np


from bioimage_analyzer.core.image_processing import write_image


def sanitize_filename(value: str) -> str:

    value = re.sub(r"[^a-zA-Z0-9_.-]+", "_", value.strip())

    value = value.strip("._")

    return value or "image"


def export_analysis_images(

    output_dir: str | Path,

    image_name: str,

    images: Dict[str, np.ndarray],

    extension: str = ".png",

) -> list[Path]:

    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)


    stem = sanitize_filename(Path(image_name).stem)

    saved_paths: list[Path] = []


    for view_name, image in images.items():

        view_stem = sanitize_filename(view_name.lower())

        path = output_dir / f"{stem}_{view_stem}{extension}"

        write_image(path, image)

        saved_paths.append(path)


    return saved_paths

