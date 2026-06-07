from __future__ import annotations


from dataclasses import dataclass

from pathlib import Path

from typing import Dict, Optional, Tuple


import cv2

import numpy as np

import pandas as pd

from scipy import ndimage as ndi

from skimage import measure, morphology

try:

    from skimage.filters import frangi

except Exception:

    frangi = None


from bioimage_analyzer.core.features import extract_root_features


@dataclass

class PipelineConfig:

    threshold_method: str = "otsu"

    manual_threshold: int = 120

    adaptive_block_size: int = 51

    adaptive_c: int = 5

    gaussian_kernel: int = 3

    min_object_area: int = 40

    opening_size: int = 1

    closing_size: int = 1

    invert: bool = True

    pixel_size_mm: float = 1.0


    root_segmentation_mode: bool = True

    auto_fix_background_mask: bool = True

    max_foreground_fraction: float = 0.45

    remove_background_components: bool = True

    background_component_area_fraction: float = 0.30

    background_component_edge_count: int = 2

    fill_small_holes: bool = True

    max_hole_area: int = 200


@dataclass

class ProcessResult:

    images: Dict[str, np.ndarray]

    summary: Dict[str, float | int | str]

    regions: pd.DataFrame


def read_image(path: str | Path) -> np.ndarray:

    path = Path(path)

    data = np.fromfile(str(path), dtype=np.uint8)

    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:

        raise ValueError(f"Nie można odczytać obrazu: {path}")

    return image


def write_image(path: str | Path, image: np.ndarray) -> None:

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)


    suffix = path.suffix.lower() or ".png"

    if suffix not in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:

        suffix = ".png"

        path = path.with_suffix(".png")


    success, encoded = cv2.imencode(suffix, image)

    if not success:

        raise ValueError(f"Nie można zakodować obrazu: {path}")


    encoded.tofile(str(path))


def create_black_root_segmentation(mask: np.ndarray) -> np.ndarray:


    mask_bool = mask > 0

    output = np.full(mask.shape, 255, dtype=np.uint8)

    output[mask_bool] = 0

    return output


def create_colored_mask_on_white(mask: np.ndarray, color_bgr: tuple[int, int, int]) -> np.ndarray:


    mask_bool = mask.astype(bool)

    output = np.full((mask.shape[0], mask.shape[1], 3), 255, dtype=np.uint8)

    output[mask_bool] = color_bgr

    return output


def create_gray_on_white(mask: np.ndarray, gray_value: int = 120) -> np.ndarray:

    output = np.full(mask.shape, 255, dtype=np.uint8)

    output[mask.astype(bool)] = int(gray_value)

    return output


def create_main_lateral_preview(cleaned: np.ndarray, masks: Dict[str, np.ndarray]) -> np.ndarray:


    height, width = cleaned.shape

    preview = np.full((height, width, 3), 255, dtype=np.uint8)


    main_root = masks.get("main_root_mask")

    lateral_roots = masks.get("lateral_root_mask")

    branch_points = masks.get("branch_points_mask")

    endpoints = masks.get("endpoints_mask")

    root_collar = masks.get("root_collar_mask")


    if lateral_roots is not None:

        lateral = lateral_roots.astype(bool)

        preview[lateral] = (0, 165, 255)


    if main_root is not None:

        main = main_root.astype(bool)

        preview[main] = (255, 0, 0)


    if branch_points is not None:

        coords = np.column_stack(np.nonzero(branch_points.astype(bool)))

        for row, col in coords[:: max(1, len(coords) // 700 + 1)]:

            cv2.circle(preview, (int(col), int(row)), 3, (0, 0, 255), -1)


    if endpoints is not None:

        coords = np.column_stack(np.nonzero(endpoints.astype(bool)))

        for row, col in coords[:: max(1, len(coords) // 700 + 1)]:

            cv2.circle(preview, (int(col), int(row)), 2, (255, 0, 255), -1)


    if root_collar is not None:

        coords = np.column_stack(np.nonzero(root_collar.astype(bool)))

        if len(coords):

            row, col = coords[len(coords) // 2]

            cv2.circle(preview, (int(col), int(row)), 7, (0, 255, 0), -1)


    return preview


def create_branch_points_preview(cleaned: np.ndarray, masks: Dict[str, np.ndarray]) -> np.ndarray:

    preview = np.full((cleaned.shape[0], cleaned.shape[1], 3), 255, dtype=np.uint8)

    preview[cleaned.astype(bool)] = (210, 210, 210)


    branch_points = masks.get("branch_points_mask")

    if branch_points is not None:

        coords = np.column_stack(np.nonzero(branch_points.astype(bool)))

        for row, col in coords[:: max(1, len(coords) // 900 + 1)]:

            cv2.circle(preview, (int(col), int(row)), 4, (0, 0, 255), -1)


    return preview


def _ensure_odd(value: int, minimum: int = 3) -> int:

    value = max(int(value), minimum)

    if value % 2 == 0:

        value += 1

    return value


def _remove_small_holes_safe(mask: np.ndarray, max_size: int) -> np.ndarray:

    if max_size <= 0:

        return mask

    try:

        return morphology.remove_small_holes(mask, max_size=int(max_size))

    except TypeError:

        return morphology.remove_small_holes(mask, area_threshold=int(max_size))


def _remove_small_objects_safe(mask: np.ndarray, min_size: int) -> np.ndarray:

    if min_size <= 0:

        return mask

    try:

        return morphology.remove_small_objects(mask, max_size=int(min_size))

    except TypeError:

        return morphology.remove_small_objects(mask, min_size=int(min_size))


def _crop_roi(image: np.ndarray, roi: Optional[Tuple[int, int, int, int]]) -> np.ndarray:

    if roi is None:

        return image.copy()


    x, y, w, h = roi

    height, width = image.shape[:2]

    x0 = max(0, min(width - 1, int(x)))

    y0 = max(0, min(height - 1, int(y)))

    x1 = max(0, min(width, int(x + w)))

    y1 = max(0, min(height, int(y + h)))


    if x1 <= x0 or y1 <= y0:

        return image.copy()


    return image[y0:y1, x0:x1].copy()


def _basic_threshold(gray: np.ndarray, method: str, invert: bool, manual_threshold: int, adaptive_block_size: int, adaptive_c: int) -> np.ndarray:

    if method == "rhizobox":

        method = "otsu"


    if method == "otsu":

        mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY

        _, binary = cv2.threshold(gray, 0, 255, mode + cv2.THRESH_OTSU)

        return binary


    if method == "adaptive":

        block_size = _ensure_odd(adaptive_block_size, minimum=3)

        mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY

        return cv2.adaptiveThreshold(

            gray,

            255,

            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,

            mode,

            block_size,

            int(adaptive_c),

        )


    mode = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY

    _, binary = cv2.threshold(gray, int(manual_threshold), 255, mode)

    return binary


def detect_rhizobox_roi(image_bgr: np.ndarray) -> tuple[int, int, int, int]:


    height, width = image_bgr.shape[:2]

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    _, saturation, value = cv2.split(hsv)


    frame_candidate = ((value > 100) & (saturation < 90)).astype(np.uint8)


    start_y = int(0.05 * height)

    col_score = frame_candidate[start_y:, :].sum(axis=0).astype(float)

    if width >= 21:

        col_score = np.convolve(col_score, np.ones(21) / 21, mode="same")


    left_search_end = max(5, int(0.28 * width))

    right_search_start = min(width - 5, int(0.72 * width))


    left_peak = int(np.argmax(col_score[:left_search_end])) if left_search_end > 0 else int(0.08 * width)

    right_peak = int(right_search_start + np.argmax(col_score[right_search_start:])) if right_search_start < width else int(0.92 * width)


    if right_peak - left_peak < 0.35 * width:

        detected_left = int(0.08 * width)

        detected_right = int(0.92 * width)

    else:

        detected_left = min(max(left_peak + 10, 0), width - 2)

        detected_right = max(min(right_peak - 10, width), detected_left + 2)


    expansion = int(0.16 * width)

    left = max(2, detected_left - expansion)

    right = min(width - 2, detected_right + expansion)


    if right - left < 0.75 * width:

        left = max(2, int(0.015 * width))

        right = min(width - 2, int(0.985 * width))


    gray_inside = cv2.cvtColor(image_bgr[:, left:right], cv2.COLOR_BGR2GRAY)

    row_mean = gray_inside.mean(axis=1)

    row_grad = np.abs(np.diff(row_mean))


    search_top_end = max(30, int(0.25 * height))

    top = int(np.argmax(row_grad[:search_top_end]) + 1) if search_top_end > 1 else int(0.08 * height)


    if top < 15 or top > 0.22 * height:

        top = int(0.08 * height)


    top = max(0, top - 12)


    return int(left), int(right), int(top), int(height)


def _green_leaf_mask(image_bgr: np.ndarray) -> np.ndarray:

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    hue, saturation, value = cv2.split(hsv)

    green = ((hue > 25) & (hue < 95) & (saturation > 45) & (value > 45)).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))

    return cv2.dilate(green, kernel) > 0


def _filter_rhizobox_components(mask: np.ndarray) -> np.ndarray:


    labels = measure.label(mask.astype(bool), connectivity=2)

    output = np.zeros_like(mask, dtype=bool)


    for region in measure.regionprops(labels):

        area = int(region.area)

        if area < 8:

            continue


        min_row, min_col, max_row, max_col = region.bbox

        box_h = max_row - min_row

        box_w = max_col - min_col

        extent = float(region.extent)

        eccentricity = float(region.eccentricity)

        slender_ratio = max(box_h, box_w) / max(1, min(box_h, box_w))


        root_like = (

            (extent < 0.78 and (eccentricity > 0.45 or slender_ratio > 1.25 or area > 25))

            or (area > 80 and extent < 0.88)

        )


        too_compact = area > 180 and extent > 0.90 and slender_ratio < 1.60


        if root_like and not too_compact:

            output[labels == region.label] = True


    return output


def _remove_edge_frame_components(mask: np.ndarray, margin_px: int = 3) -> np.ndarray:


    mask_bool = mask.astype(bool)

    labels = measure.label(mask_bool, connectivity=2)

    output = np.zeros_like(mask_bool, dtype=bool)

    height, width = mask_bool.shape


    for region in measure.regionprops(labels):

        min_row, min_col, max_row, max_col = region.bbox

        area = int(region.area)

        box_h = max_row - min_row

        box_w = max_col - min_col

        touches_edge = (

            min_row <= margin_px

            or min_col <= margin_px

            or max_row >= height - margin_px

            or max_col >= width - margin_px

        )


        slender_vertical_frame = box_h > 0.45 * height and box_w < 0.08 * width

        slender_horizontal_frame = box_w > 0.45 * width and box_h < 0.08 * height

        very_large = area > 0.015 * height * width


        if touches_edge and (very_large or slender_vertical_frame or slender_horizontal_frame):

            continue


        output[labels == region.label] = True


    return output


def segment_bright_roots_on_dark_soil(

    image_bgr: np.ndarray,

    config: PipelineConfig,

) -> tuple[np.ndarray, Dict[str, float | int | str], Dict[str, np.ndarray]]:


    height, width = image_bgr.shape[:2]

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    _, saturation, _ = cv2.split(hsv)


    left, right, top, bottom = detect_rhizobox_roi(image_bgr)


    allowed = np.zeros((height, width), dtype=bool)

    allowed[top:bottom, left:right] = True


    green = _green_leaf_mask(image_bgr)

    valid = allowed & (~green)


    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    equalized = clahe.apply(gray)


    tophats = []

    for kernel_size in (7, 11, 17, 25):

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

        tophats.append(cv2.morphologyEx(equalized, cv2.MORPH_TOPHAT, kernel))

    tophat = np.maximum.reduce(tophats)


    if frangi is not None:

        try:

            vesselness = frangi(equalized / 255.0, sigmas=(1, 2, 3), black_ridges=False)

            vesselness = np.nan_to_num(vesselness)

            vesselness_u8 = (

                (255 * vesselness / vesselness.max()).astype(np.uint8)

                if float(vesselness.max()) > 0

                else np.zeros_like(gray, dtype=np.uint8)

            )

        except Exception:

            vesselness_u8 = np.zeros_like(gray, dtype=np.uint8)

    else:

        vesselness_u8 = np.zeros_like(gray, dtype=np.uint8)


    valid_tophat = tophat[valid]

    valid_vesselness = vesselness_u8[valid]


    tophat_threshold = np.percentile(valid_tophat, 98.5) if valid_tophat.size else 255

    vessel_threshold = np.percentile(valid_vesselness, 99.2) if valid_vesselness.size else 255


    line_mask = (

        (tophat > max(20, float(tophat_threshold)))

        | (vesselness_u8 > max(15, float(vessel_threshold)))

    ) & valid & (gray > 35)


    bright_root = (gray > 95) & (saturation < 95) & valid

    line_mask |= bright_root


    line_mask = _remove_small_objects_safe(line_mask, max(8, int(config.min_object_area // 5)))


    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    line_mask = cv2.morphologyEx(line_mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, close_kernel) > 0


    line_mask = _remove_small_objects_safe(line_mask, max(10, int(config.min_object_area // 4)))

    filtered = _filter_rhizobox_components(line_mask)

    before_edge_removal = int(np.sum(filtered))

    filtered = _remove_edge_frame_components(filtered, margin_px=3)

    after_edge_removal = int(np.sum(filtered))


    if int(np.sum(filtered)) < 30 and int(np.sum(line_mask)) > 0:

        filtered = _remove_edge_frame_components(line_mask, margin_px=3)


    cleaned = (filtered.astype(np.uint8) * 255)


    roi_debug = image_bgr.copy()

    cv2.rectangle(roi_debug, (left, top), (right - 1, bottom - 1), (0, 255, 255), 2)


    debug_images: Dict[str, np.ndarray] = {

        "Rhizobox — wykryty obszar analizy": roi_debug,

        "Rhizobox — maska liści zielonych": (green.astype(np.uint8) * 255),

        "Rhizobox — wzmocnienie cienkich korzeni": tophat,

        "Rhizobox — vesselness/frangi": vesselness_u8,

        "Rhizobox — kandydaci korzenia przed filtracją": (line_mask.astype(np.uint8) * 255),

        "Rhizobox — maska wstępna": (line_mask.astype(np.uint8) * 255),

        "Rhizobox — maska po filtracji": cleaned,

    }


    report: Dict[str, float | int | str] = {

        "profil_segmentacji": "rhizobox_jasne_korzenie_na_ciemnym_podłożu",

        "rhizobox_roi_left": int(left),

        "rhizobox_roi_right": int(right),

        "rhizobox_roi_top": int(top),

        "rhizobox_roi_bottom": int(bottom),

        "rhizobox_usunięto_liście_zielone_px": int(np.sum(green)),

        "rhizobox_kandydat_korzenia_px": int(np.sum(line_mask)),

        "rhizobox_korzeń_przed_usunięciem_ramek_px": int(before_edge_removal),

        "rhizobox_korzeń_po_usunięciu_ramek_px": int(after_edge_removal),

        "rhizobox_korzeń_po_filtracji_px": int(np.sum(filtered)),

        "udział_maski_przed_korektą": float(np.mean(line_mask)),

        "udział_maski_po_korekcji": float(np.mean(filtered)),

        "tryb_segmentacji_korzenia": "rhizobox_specjalny",

        "automatycznie_odwrócono_maskę_tła": "nie_dotyczy",

        "usunięte_komponenty_tła": 0,

        "usunięte_piksele_tła": 0,

    }


    return cleaned, report, debug_images


def _threshold(gray: np.ndarray, config: PipelineConfig) -> np.ndarray:

    return _basic_threshold(

        gray,

        method=config.threshold_method,

        invert=config.invert,

        manual_threshold=config.manual_threshold,

        adaptive_block_size=config.adaptive_block_size,

        adaptive_c=config.adaptive_c,

    )


def _component_touches_edges(stats_row: np.ndarray, image_shape: tuple[int, int]) -> int:

    height, width = image_shape

    x = int(stats_row[cv2.CC_STAT_LEFT])

    y = int(stats_row[cv2.CC_STAT_TOP])

    w = int(stats_row[cv2.CC_STAT_WIDTH])

    h = int(stats_row[cv2.CC_STAT_HEIGHT])


    touches = 0

    if x <= 0:

        touches += 1

    if y <= 0:

        touches += 1

    if x + w >= width:

        touches += 1

    if y + h >= height:

        touches += 1

    return touches


def _clean_binary_candidate(binary: np.ndarray, config: PipelineConfig) -> tuple[np.ndarray, Dict[str, float | int | str]]:

    report: Dict[str, float | int | str] = {}

    mask = binary > 0


    if config.fill_small_holes:

        mask = _remove_small_holes_safe(mask, int(config.max_hole_area))


    if config.min_object_area > 0:

        mask = _remove_small_objects_safe(mask, int(config.min_object_area))


    cleaned = (mask.astype(np.uint8) * 255)


    if config.opening_size > 0:

        k = 2 * int(config.opening_size) + 1

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)


    if config.closing_size > 0:

        k = 2 * int(config.closing_size) + 1

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)


    if config.fill_small_holes:

        cleaned = (_remove_small_holes_safe(cleaned > 0, int(config.max_hole_area)).astype(np.uint8) * 255)


    return cleaned, report


def _remove_background_like_components(

    binary: np.ndarray,

    config: PipelineConfig,

) -> tuple[np.ndarray, int, int]:

    mask = (binary > 0).astype(np.uint8)

    total_pixels = mask.shape[0] * mask.shape[1]

    if total_pixels <= 0 or not np.any(mask):

        return binary, 0, 0


    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    cleaned = np.zeros_like(mask)


    removed_components = 0

    removed_pixels = 0

    kept_components = 0


    for label in range(1, num_labels):

        area = int(stats[label, cv2.CC_STAT_AREA])

        area_fraction = area / total_pixels

        edge_count = _component_touches_edges(stats[label], mask.shape)


        component = labels == label

        region = measure.regionprops(component.astype(np.uint8))

        if region:

            props = region[0]

            eccentricity = float(props.eccentricity)

            extent = float(props.extent)

            solidity = float(props.solidity)

            bbox_h = int(props.bbox[2] - props.bbox[0])

            bbox_w = int(props.bbox[3] - props.bbox[1])

            slender_bbox_ratio = max(bbox_h, bbox_w) / max(1, min(bbox_h, bbox_w))

        else:

            eccentricity = 0.0

            extent = 1.0

            solidity = 1.0

            slender_bbox_ratio = 1.0


        root_like = (

            area_fraction <= 0.28

            and (

                extent < 0.45

                or eccentricity > 0.80

                or slender_bbox_ratio > 2.5

            )

        )


        background_like = False

        if area_fraction >= config.background_component_area_fraction and not root_like:

            background_like = True

        if edge_count >= config.background_component_edge_count and area_fraction >= 0.08 and not root_like:

            background_like = True

        if edge_count >= 3 and area_fraction >= 0.04 and extent > 0.45:

            background_like = True


        if background_like:

            removed_components += 1

            removed_pixels += area

        else:

            cleaned[component] = 1

            kept_components += 1


    if kept_components == 0 and np.any(mask):

        return (mask * 255).astype(np.uint8), 0, 0


    return (cleaned * 255).astype(np.uint8), removed_components, removed_pixels


def _fill_holes(mask: np.ndarray, max_hole_area: int) -> np.ndarray:

    if max_hole_area <= 0:

        return mask

    filled = _remove_small_holes_safe(mask > 0, int(max_hole_area))

    return (filled.astype(np.uint8) * 255)


def _skeleton_ratio(mask: np.ndarray) -> float:

    bool_mask = mask > 0

    area = int(np.sum(bool_mask))

    if area == 0:

        return 0.0


    h, w = bool_mask.shape

    if h * w > 1_500_000:

        scale = (1_500_000 / (h * w)) ** 0.5

        small = cv2.resize(bool_mask.astype(np.uint8), (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_NEAREST) > 0

        skel = morphology.skeletonize(small)

        return float(np.sum(skel)) / max(1, int(np.sum(small)))

    skel = morphology.skeletonize(bool_mask)

    return float(np.sum(skel)) / area


def _edge_touch_fraction(mask: np.ndarray) -> float:

    if mask.size == 0:

        return 0.0

    edges = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])

    return float(np.mean(edges > 0))


def _score_root_mask(mask: np.ndarray, config: PipelineConfig) -> tuple[float, Dict[str, float | int | str]]:

    bool_mask = mask > 0

    total = bool_mask.size

    area = int(np.sum(bool_mask))

    fraction = area / max(1, total)


    details: Dict[str, float | int | str] = {

        "udział_maski_kandydata": fraction,

        "piksele_maski_kandydata": area,

    }


    if area == 0:

        return -1e9, details


    labels = measure.label(bool_mask, connectivity=2)

    props = measure.regionprops(labels)

    component_count = len(props)

    details["liczba_komponentów_kandydata"] = component_count


    largest = max(props, key=lambda r: r.area) if props else None

    if largest is not None:

        largest_fraction = float(largest.area) / max(1, total)

        extent = float(largest.extent)

        eccentricity = float(largest.eccentricity)

        solidity = float(largest.solidity)

        bbox_h = int(largest.bbox[2] - largest.bbox[0])

        bbox_w = int(largest.bbox[3] - largest.bbox[1])

        slender_bbox_ratio = max(bbox_h, bbox_w) / max(1, min(bbox_h, bbox_w))

    else:

        largest_fraction = 0.0

        extent = 1.0

        eccentricity = 0.0

        solidity = 1.0

        slender_bbox_ratio = 1.0


    edge_fraction = _edge_touch_fraction(bool_mask)

    skel_ratio = _skeleton_ratio(mask)


    details.update(

        {

            "udział_największego_komponentu": largest_fraction,

            "wypełnienie_bbox_kandydata": extent,

            "ekscentryczność_kandydata": eccentricity,

            "solidność_kandydata": solidity,

            "smukłość_bbox_kandydata": slender_bbox_ratio,

            "udział_krawędzi_maski": edge_fraction,

            "stosunek_szkielet_powierzchnia_kandydata": skel_ratio,

        }

    )


    score = 0.0


    if fraction < 0.0002:

        score -= 80

    elif fraction <= 0.25:

        score += 60

    elif fraction <= config.max_foreground_fraction:

        score += 20

    else:

        score -= 160 * (fraction - config.max_foreground_fraction + 0.10)


    score += min(80.0, skel_ratio * 260.0)


    score += min(35.0, eccentricity * 35.0)

    score += min(25.0, slender_bbox_ratio * 4.0)

    score -= max(0.0, extent - 0.45) * 80.0

    score -= max(0.0, solidity - 0.85) * 30.0


    score -= edge_fraction * 60.0


    if component_count > 250:

        score -= 50

    elif component_count > 80:

        score -= 20


    details["ocena_kandydata"] = score

    return score, details


def _candidate_thresholds(gray: np.ndarray, config: PipelineConfig) -> list[tuple[str, np.ndarray]]:

    candidates: list[tuple[str, np.ndarray]] = []


    candidates.append((

        f"ustawienia_użytkownika_{config.threshold_method}_{'ciemny_korzeń' if config.invert else 'jasny_korzeń'}",

        _threshold(gray, config),

    ))


    candidates.append((

        "otsu_ciemny_korzeń",

        _basic_threshold(gray, "otsu", True, config.manual_threshold, config.adaptive_block_size, config.adaptive_c),

    ))

    candidates.append((

        "otsu_jasny_korzeń",

        _basic_threshold(gray, "otsu", False, config.manual_threshold, config.adaptive_block_size, config.adaptive_c),

    ))

    candidates.append((

        "adaptacyjna_ciemny_korzeń",

        _basic_threshold(gray, "adaptive", True, config.manual_threshold, config.adaptive_block_size, config.adaptive_c),

    ))

    candidates.append((

        "adaptacyjna_jasny_korzeń",

        _basic_threshold(gray, "adaptive", False, config.manual_threshold, config.adaptive_block_size, config.adaptive_c),

    ))


    kernel_size = max(31, _ensure_odd(min(gray.shape[:2]) // 12 if min(gray.shape[:2]) > 300 else 31))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    background = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)

    corrected = cv2.subtract(gray, background)

    corrected = cv2.normalize(corrected, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


    candidates.append((

        "lokalna_korekcja_tła_otsu",

        _basic_threshold(corrected, "otsu", False, config.manual_threshold, config.adaptive_block_size, config.adaptive_c),

    ))


    return candidates


def _select_best_root_mask(gray: np.ndarray, config: PipelineConfig) -> tuple[np.ndarray, Dict[str, float | int | str], Dict[str, np.ndarray]]:

    report: Dict[str, float | int | str] = {}

    debug_images: Dict[str, np.ndarray] = {}


    best_score = -1e18

    best_name = ""

    best_mask = np.zeros_like(gray, dtype=np.uint8)

    best_details: Dict[str, float | int | str] = {}


    for name, binary in _candidate_thresholds(gray, config):

        raw_fraction = float(np.mean(binary > 0))

        cleaned, _ = _clean_binary_candidate(binary, config)


        removed_components = 0

        removed_pixels = 0

        if config.remove_background_components:

            cleaned, removed_components, removed_pixels = _remove_background_like_components(cleaned, config)


        cleaned = _fill_holes(cleaned, config.max_hole_area if config.fill_small_holes else 0)


        score, details = _score_root_mask(cleaned, config)

        details["udział_maski_surowej"] = raw_fraction

        details["usunięte_komponenty_tła_kandydata"] = removed_components

        details["usunięte_piksele_tła_kandydata"] = removed_pixels


        debug_images[f"Kandydat maski - {name}"] = cleaned


        if score > best_score:

            best_score = score

            best_name = name

            best_mask = cleaned

            best_details = details


    if not np.any(best_mask):

        fallback = _threshold(gray, config)

        fallback, _ = _clean_binary_candidate(fallback, config)

        best_mask = fallback

        best_name = "awaryjna_maska_z_ustawień_użytkownika"

        best_score = -9999

        best_details = {"uwaga_segmentacji": "Najlepsza maska była pusta; użyto maski awaryjnej."}


    report.update(best_details)

    report["wybrany_wariant_segmentacji"] = best_name

    report["ocena_wybranej_segmentacji"] = float(best_score)

    report["udział_maski_przed_korektą"] = float(best_details.get("udział_maski_surowej", 0.0))

    report["udział_maski_po_korekcji"] = float(np.mean(best_mask > 0))

    report["tryb_segmentacji_korzenia"] = "automatyczny_wybór_najlepszej_maski"

    report["automatycznie_odwrócono_maskę_tła"] = "wybrano_najlepszy_kandydat"

    report["usunięte_komponenty_tła"] = int(best_details.get("usunięte_komponenty_tła_kandydata", 0))

    report["usunięte_piksele_tła"] = int(best_details.get("usunięte_piksele_tła_kandydata", 0))


    return best_mask, report, debug_images


def _morphological_cleanup(binary: np.ndarray, config: PipelineConfig) -> tuple[np.ndarray, Dict[str, float | int | str]]:

    report: Dict[str, float | int | str] = {}

    report["udział_maski_przed_korektą"] = float(np.mean(binary > 0))


    corrected_binary = binary.copy()


    if (

        config.root_segmentation_mode

        and config.auto_fix_background_mask

        and float(np.mean(binary > 0)) > config.max_foreground_fraction

    ):

        corrected_binary = cv2.bitwise_not(corrected_binary)

        report["automatycznie_odwrócono_maskę_tła"] = "tak"

    else:

        report["automatycznie_odwrócono_maskę_tła"] = "nie"


    cleaned, _ = _clean_binary_candidate(corrected_binary, config)


    removed_components = 0

    removed_pixels = 0

    if config.root_segmentation_mode and config.remove_background_components:

        cleaned, removed_components, removed_pixels = _remove_background_like_components(cleaned, config)


    cleaned = _fill_holes(cleaned, config.max_hole_area if config.fill_small_holes else 0)


    report["usunięte_komponenty_tła"] = removed_components

    report["usunięte_piksele_tła"] = removed_pixels

    report["udział_maski_po_korekcji"] = float(np.mean(cleaned > 0))

    report["tryb_segmentacji_korzenia"] = "włączony" if config.root_segmentation_mode else "wyłączony"

    return cleaned, report


def create_overlay(image_bgr: np.ndarray, cleaned: np.ndarray, skeleton: np.ndarray) -> np.ndarray:


    overlay = image_bgr.copy()

    mask_bool = cleaned > 0


    green_layer = overlay.copy()

    green_layer[mask_bool] = (0, 255, 0)

    overlay = cv2.addWeighted(overlay, 0.68, green_layer, 0.32, 0)


    mask_u8 = mask_bool.astype(np.uint8) * 255

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)


    skeleton_bool = skeleton.astype(bool)

    overlay[skeleton_bool] = (0, 0, 255)


    return overlay


def create_architecture_overlay(

    image_bgr: np.ndarray,

    cleaned: np.ndarray,

    skeleton: np.ndarray,

    masks: Dict[str, np.ndarray],

) -> np.ndarray:

    overlay = image_bgr.copy()


    mask_u8 = (cleaned > 0).astype(np.uint8) * 255

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cv2.drawContours(overlay, contours, -1, (0, 120, 0), 1)


    skeleton_bool = skeleton.astype(bool)

    overlay[skeleton_bool] = (80, 80, 80)


    main_root = masks.get("main_root_mask")

    lateral_roots = masks.get("lateral_root_mask")

    branch_points = masks.get("branch_points_mask")

    endpoints = masks.get("endpoints_mask")

    root_collar = masks.get("root_collar_mask")


    if lateral_roots is not None:

        overlay[lateral_roots.astype(bool)] = (0, 165, 255)


    if main_root is not None:

        overlay[main_root.astype(bool)] = (255, 0, 0)


    if branch_points is not None:

        branch_coords = np.column_stack(np.nonzero(branch_points.astype(bool)))

        for row, col in branch_coords[:: max(1, len(branch_coords) // 500 + 1)]:

            cv2.circle(overlay, (int(col), int(row)), 3, (0, 255, 255), -1)


    if endpoints is not None:

        endpoint_coords = np.column_stack(np.nonzero(endpoints.astype(bool)))

        for row, col in endpoint_coords[:: max(1, len(endpoint_coords) // 500 + 1)]:

            cv2.circle(overlay, (int(col), int(row)), 2, (255, 0, 255), -1)


    if root_collar is not None:

        collar_coords = np.column_stack(np.nonzero(root_collar.astype(bool)))

        if len(collar_coords):

            row, col = collar_coords[len(collar_coords) // 2]

            cv2.circle(overlay, (int(col), int(row)), 8, (0, 255, 0), -1)


    return overlay


def _empty_result_images(image_bgr: np.ndarray, gray: np.ndarray, filtered: np.ndarray, binary: np.ndarray, cleaned: np.ndarray) -> Dict[str, np.ndarray]:

    empty = np.zeros_like(gray, dtype=np.uint8)

    segmentacja_czarno_biała = create_black_root_segmentation(cleaned)

    return {

        "Oryginał": image_bgr,

        "Skala szarości": gray,

        "Po filtracji": filtered,

        "Binaryzacja": binary,

        "Segmentacja korzenia": cleaned,

        "Segmentacja — korzeń czarny, tło białe": segmentacja_czarno_biała,

        "Maska oczyszczona": cleaned,

        "Szkielet": empty,

        "Korzeń główny — niebieski": np.dstack([empty, empty, empty]),

        "Korzenie boczne — pomarańczowe": np.dstack([empty, empty, empty]),

        "Maska rozgałęzień": empty,

        "Architektura korzeni": image_bgr.copy(),

        "Nałożenie wyników": image_bgr.copy(),

    }


def analyze_existing_mask(

    image_bgr: np.ndarray,

    mask: np.ndarray,

    image_name: str,

    pixel_size_mm: float,

) -> ProcessResult:

    cleaned = (mask > 0).astype(np.uint8) * 255

    skeleton_bool = morphology.skeletonize(cleaned > 0)

    skeleton_img = (skeleton_bool.astype(np.uint8) * 255)


    features = extract_root_features(

        cleaned > 0,

        image_name=image_name,

        pixel_size_mm=float(pixel_size_mm),

    )


    overlay = create_overlay(image_bgr, cleaned, skeleton_bool)

    architecture_overlay = create_architecture_overlay(image_bgr, cleaned, skeleton_bool, features.masks)


    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


    main_root_mask_arr = features.masks.get("main_root_mask", np.zeros_like(cleaned)).astype(np.uint8)

    lateral_root_mask_arr = features.masks.get("lateral_root_mask", np.zeros_like(cleaned)).astype(np.uint8)

    branch_points_img = (features.masks.get("branch_points_mask", np.zeros_like(cleaned)).astype(np.uint8) * 255)


    main_root_img = create_colored_mask_on_white(main_root_mask_arr, (255, 0, 0))

    lateral_root_img = create_colored_mask_on_white(lateral_root_mask_arr, (0, 165, 255))

    segmentacja_czarno_biała = create_black_root_segmentation(cleaned)


    images: Dict[str, np.ndarray] = {

        "Oryginał": image_bgr,

        "Skala szarości": gray,

        "Segmentacja korzenia": cleaned,

        "Segmentacja — korzeń czarny, tło białe": segmentacja_czarno_biała,

        "Maska oczyszczona": cleaned,

        "Szkielet": skeleton_img,

        "Korzeń główny — niebieski": main_root_img,

        "Korzenie boczne — pomarańczowe": lateral_root_img,

        "Maska rozgałęzień": branch_points_img,

        "Architektura korzeni": architecture_overlay,

        "Nałożenie wyników": overlay,

    }


    summary = dict(features.summary)

    summary.update(

        {

            "tryb_segmentacji_korzenia": "maska_ręczna",

            "automatycznie_odwrócono_maskę_tła": "nie_dotyczy",

            "usunięte_komponenty_tła": 0,

            "usunięte_piksele_tła": 0,

        }

    )


    return ProcessResult(images=images, summary=summary, regions=features.regions)


def presegmentation_from_mask(

    image_bgr: np.ndarray,

    image_name: str,

    mask: np.ndarray,

    config: PipelineConfig,

    roi: Optional[Tuple[int, int, int, int]] = None,

    source_note: str = "segmentacja_poprawiona_ręcznie",

) -> ProcessResult:


    working = image_bgr.copy()

    cleaned = (mask > 0).astype(np.uint8) * 255


    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)

    filtered = gray.copy()

    binary = cleaned.copy()

    black_white = create_black_root_segmentation(cleaned)


    root_pixels = int(np.count_nonzero(black_white == 0))

    background_pixels = int(np.count_nonzero(black_white == 255))

    total_pixels = int(black_white.size)


    preview_features = extract_root_features(

        cleaned > 0,

        image_name=image_name,

        pixel_size_mm=float(config.pixel_size_mm),

    )


    main_mask = preview_features.masks.get("main_root_mask", np.zeros_like(cleaned)).astype(bool)

    lateral_mask = preview_features.masks.get("lateral_root_mask", np.zeros_like(cleaned)).astype(bool)

    branch_mask = preview_features.masks.get("branch_points_mask", np.zeros_like(cleaned)).astype(bool)


    main_root_black = create_black_root_segmentation(main_mask.astype(np.uint8))

    lateral_roots_gray = create_gray_on_white(lateral_mask.astype(np.uint8), gray_value=140)

    main_root_color = create_colored_mask_on_white(main_mask.astype(np.uint8), (255, 0, 0))

    lateral_roots_color = create_colored_mask_on_white(lateral_mask.astype(np.uint8), (0, 165, 255))

    main_lateral_preview = create_main_lateral_preview(cleaned, preview_features.masks)

    branch_points_preview = create_branch_points_preview(cleaned, preview_features.masks)


    overlay = working.copy()

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cv2.drawContours(overlay, contours, -1, (0, 180, 0), 2)


    images: Dict[str, np.ndarray] = {

        "Oryginał": working,

        "Skala szarości": gray,

        "Po filtracji": filtered,

        "Binaryzacja": binary,

        "Segmentacja — korzeń czarny, tło białe": black_white,

        "Maska robocza do analizy": cleaned,

        "Podział przed analizą — główny niebieski, boczne pomarańczowe": main_lateral_preview,

        "Korzeń główny przed analizą — niebieski": main_root_color,

        "Korzenie boczne przed analizą — pomarańczowe": lateral_roots_color,

        "Punkty rozgałęzień przed analizą": branch_points_preview,

        "Nałożenie segmentacji": overlay,

    }


    summary: Dict[str, float | int | str] = {

        "nazwa_obrazu": image_name,

        "rozmiar_piksela_mm": float(config.pixel_size_mm),

        "etap": source_note,

        "czarne_piksele_korzenia": root_pixels,

        "białe_piksele_tła": background_pixels,

        "wszystkie_piksele_segmentacji": total_pixels,

        "udział_czarnych_pikseli_korzenia": root_pixels / max(1, total_pixels),

        "segmentacja_do_analizy": "korzeń = czarne piksele; tło = białe piksele",

        "podział_przed_analizą": "korzeń główny = niebieski; korzenie boczne = pomarańczowe; punkty rozgałęzień = czerwone",

        "czarne_piksele_korzenia_głównego": int(np.count_nonzero(main_mask)),

        "szare_piksele_korzeni_bocznych": int(np.count_nonzero(lateral_mask)),

        "piksele_punktów_rozgałęzień": int(np.count_nonzero(branch_mask)),

        "długość_korzenia_głównego_przed_analizą_mm": preview_features.summary.get("długość_korzenia_głównego_mm", 0.0),

        "liczba_korzeni_bocznych_przed_analizą": preview_features.summary.get("liczba_korzeni_bocznych", 0),

        "łączna_długość_korzeni_bocznych_przed_analizą_mm": preview_features.summary.get("łączna_długość_korzeni_bocznych_mm", 0.0),

    }


    return ProcessResult(images=images, summary=summary, regions=pd.DataFrame())


def presegment_root(

    image_bgr: np.ndarray,

    image_name: str,

    roi: Optional[Tuple[int, int, int, int]],

    config: PipelineConfig,

) -> ProcessResult:


    working = _crop_roi(image_bgr, roi)

    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)


    if config.gaussian_kernel and config.gaussian_kernel > 1:

        kernel = _ensure_odd(config.gaussian_kernel, minimum=3)

        filtered = cv2.GaussianBlur(gray, (kernel, kernel), 0)

    else:

        filtered = gray.copy()


    debug_images: Dict[str, np.ndarray] = {}


    if config.threshold_method == "rhizobox":

        cleaned, segmentation_report, debug_images = segment_bright_roots_on_dark_soil(working, config)

        binary = debug_images.get("Rhizobox — maska wstępna", cleaned)

    else:

        binary = _threshold(filtered, config)

        if config.root_segmentation_mode:

            cleaned, segmentation_report, debug_images = _select_best_root_mask(filtered, config)

        else:

            cleaned, segmentation_report = _morphological_cleanup(binary, config)


    final_fraction = float(np.mean(cleaned > 0))

    if config.root_segmentation_mode and final_fraction > config.max_foreground_fraction:

        inverted = cv2.bitwise_not(cleaned)

        inverted_clean, _ = _clean_binary_candidate(inverted, config)

        inverted_score, _ = _score_root_mask(inverted_clean, config)

        current_score, _ = _score_root_mask(cleaned, config)

        if inverted_score > current_score:

            cleaned = inverted_clean

            segmentation_report["awaryjnie_odwrócono_maskę_końcową"] = "tak"

        else:

            segmentation_report["awaryjnie_odwrócono_maskę_końcową"] = "nie"

            segmentation_report["ostrzeżenie_segmentacji"] = "Maska nadal zajmuje dużą część obrazu; sprawdź ROI, HUB albo próg segmentacji."


    black_white = create_black_root_segmentation(cleaned)


    root_pixels = int(np.count_nonzero(black_white == 0))

    background_pixels = int(np.count_nonzero(black_white == 255))

    total_pixels = int(black_white.size)


    preview_features = extract_root_features(

        cleaned > 0,

        image_name=image_name,

        pixel_size_mm=float(config.pixel_size_mm),

    )


    main_mask = preview_features.masks.get("main_root_mask", np.zeros_like(cleaned)).astype(bool)

    lateral_mask = preview_features.masks.get("lateral_root_mask", np.zeros_like(cleaned)).astype(bool)

    branch_mask = preview_features.masks.get("branch_points_mask", np.zeros_like(cleaned)).astype(bool)


    main_root_black = create_black_root_segmentation(main_mask.astype(np.uint8))

    lateral_roots_gray = create_gray_on_white(lateral_mask.astype(np.uint8), gray_value=140)

    main_root_color = create_colored_mask_on_white(main_mask.astype(np.uint8), (255, 0, 0))

    lateral_roots_color = create_colored_mask_on_white(lateral_mask.astype(np.uint8), (0, 165, 255))

    main_lateral_preview = create_main_lateral_preview(cleaned, preview_features.masks)

    branch_points_preview = create_branch_points_preview(cleaned, preview_features.masks)


    overlay = working.copy()

    contours, _ = cv2.findContours((cleaned > 0).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cv2.drawContours(overlay, contours, -1, (0, 180, 0), 2)


    images: Dict[str, np.ndarray] = {

        "Oryginał": working,

        "Skala szarości": gray,

        "Po filtracji": filtered,

        "Binaryzacja": binary,

        "Segmentacja — korzeń czarny, tło białe": black_white,

        "Maska robocza do analizy": cleaned,

        "Podział przed analizą — główny niebieski, boczne pomarańczowe": main_lateral_preview,

        "Korzeń główny przed analizą — niebieski": main_root_color,

        "Korzenie boczne przed analizą — pomarańczowe": lateral_roots_color,

        "Punkty rozgałęzień przed analizą": branch_points_preview,

        "Nałożenie segmentacji": overlay,

    }


    for name, img in debug_images.items():

        images[name] = img


    summary: Dict[str, float | int | str] = {

        "nazwa_obrazu": image_name,

        "rozmiar_piksela_mm": float(config.pixel_size_mm),

        "etap": "segmentacja_przed_analizą",

        "czarne_piksele_korzenia": root_pixels,

        "białe_piksele_tła": background_pixels,

        "wszystkie_piksele_segmentacji": total_pixels,

        "udział_czarnych_pikseli_korzenia": root_pixels / max(1, total_pixels),

        "segmentacja_do_analizy": "korzeń = czarne piksele; tło = białe piksele",

        "podział_przed_analizą": "korzeń główny = niebieski; korzenie boczne = pomarańczowe; punkty rozgałęzień = czerwone",

        "czarne_piksele_korzenia_głównego": int(np.count_nonzero(main_mask)),

        "szare_piksele_korzeni_bocznych": int(np.count_nonzero(lateral_mask)),

        "piksele_punktów_rozgałęzień": int(np.count_nonzero(branch_mask)),

        "długość_korzenia_głównego_przed_analizą_mm": preview_features.summary.get("długość_korzenia_głównego_mm", 0.0),

        "liczba_korzeni_bocznych_przed_analizą": preview_features.summary.get("liczba_korzeni_bocznych", 0),

        "łączna_długość_korzeni_bocznych_przed_analizą_mm": preview_features.summary.get("łączna_długość_korzeni_bocznych_mm", 0.0),

    }

    summary.update(segmentation_report)


    return ProcessResult(images=images, summary=summary, regions=pd.DataFrame())


def process_image(

    image_bgr: np.ndarray,

    image_name: str,

    roi: Optional[Tuple[int, int, int, int]],

    config: PipelineConfig,

) -> ProcessResult:

    working = _crop_roi(image_bgr, roi)

    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)


    if config.gaussian_kernel and config.gaussian_kernel > 1:

        kernel = _ensure_odd(config.gaussian_kernel, minimum=3)

        filtered = cv2.GaussianBlur(gray, (kernel, kernel), 0)

    else:

        filtered = gray.copy()


    binary = _threshold(filtered, config)


    debug_images: Dict[str, np.ndarray] = {}

    if config.root_segmentation_mode:

        cleaned, segmentation_report, debug_images = _select_best_root_mask(filtered, config)

    else:

        cleaned, segmentation_report = _morphological_cleanup(binary, config)


    final_fraction = float(np.mean(cleaned > 0))

    if config.root_segmentation_mode and final_fraction > config.max_foreground_fraction:

        inverted = cv2.bitwise_not(cleaned)

        inverted_clean, _ = _clean_binary_candidate(inverted, config)

        inverted_score, _ = _score_root_mask(inverted_clean, config)

        current_score, _ = _score_root_mask(cleaned, config)

        if inverted_score > current_score:

            cleaned = inverted_clean

            segmentation_report["awaryjnie_odwrócono_maskę_końcową"] = "tak"

        else:

            segmentation_report["awaryjnie_odwrócono_maskę_końcową"] = "nie"

            segmentation_report["ostrzeżenie_segmentacji"] = "Maska nadal zajmuje dużą część obrazu; sprawdź ROI, HUB albo próg segmentacji."


    skeleton_bool = morphology.skeletonize(cleaned > 0)

    skeleton_img = (skeleton_bool.astype(np.uint8) * 255)


    try:

        features = extract_root_features(

            cleaned > 0,

            image_name=image_name,

            pixel_size_mm=float(config.pixel_size_mm),

        )

    except Exception as exc:


        features = extract_root_features(

            np.zeros_like(cleaned, dtype=bool),

            image_name=image_name,

            pixel_size_mm=float(config.pixel_size_mm),

        )

        segmentation_report["błąd_ekstrakcji_cech"] = str(exc)


    overlay = create_overlay(working, cleaned, skeleton_bool)

    architecture_overlay = create_architecture_overlay(working, cleaned, skeleton_bool, features.masks)


    main_root_mask_arr = features.masks.get("main_root_mask", np.zeros_like(cleaned)).astype(np.uint8)

    lateral_root_mask_arr = features.masks.get("lateral_root_mask", np.zeros_like(cleaned)).astype(np.uint8)

    branch_points_img = (features.masks.get("branch_points_mask", np.zeros_like(cleaned)).astype(np.uint8) * 255)


    main_root_img = create_colored_mask_on_white(main_root_mask_arr, (255, 0, 0))

    lateral_root_img = create_colored_mask_on_white(lateral_root_mask_arr, (0, 165, 255))

    segmentacja_czarno_biała = create_black_root_segmentation(cleaned)


    images: Dict[str, np.ndarray] = {

        "Oryginał": working,

        "Skala szarości": gray,

        "Po filtracji": filtered,

        "Binaryzacja": binary,

        "Segmentacja korzenia": cleaned,

        "Segmentacja — korzeń czarny, tło białe": segmentacja_czarno_biała,

        "Maska oczyszczona": cleaned,

        "Szkielet": skeleton_img,

        "Korzeń główny — niebieski": main_root_img,

        "Korzenie boczne — pomarańczowe": lateral_root_img,

        "Maska rozgałęzień": branch_points_img,

        "Architektura korzeni": architecture_overlay,

        "Nałożenie wyników": overlay,

    }


    if config.root_segmentation_mode:

        for name, img in debug_images.items():

            images[name] = img


    summary = dict(features.summary)

    summary.update(segmentation_report)


    return ProcessResult(images=images, summary=summary, regions=features.regions)

