from __future__ import annotations


from dataclasses import dataclass

from pathlib import Path

from typing import Dict, Literal


import cv2

import numpy as np

import pandas as pd


from bioimage_analyzer.core.image_processing import write_image


DenoiseMethod = Literal["none", "median", "bilateral", "nlmeans"]


@dataclass

class ImageHubConfig:

    background_correction: bool = True

    background_kernel_size: int = 61

    denoise_method: DenoiseMethod = "median"

    median_kernel_size: int = 3

    bilateral_diameter: int = 7

    remove_small_artifacts: bool = True

    artifact_kernel_size: int = 9

    max_artifact_area_px: int = 80

    artifact_dilation_px: int = 2

    contrast_normalization: bool = False

    use_cleaned_as_analysis_input: bool = True


@dataclass

class ImageHubResult:

    cleaned_image: np.ndarray

    images: Dict[str, np.ndarray]

    report: pd.DataFrame


def _ensure_odd(value: int, minimum: int = 3) -> int:

    value = max(int(value), minimum)

    if value % 2 == 0:

        value += 1

    return value


def _report_row(step: str, target: str, count: int | float, details: str) -> dict:

    return {

        "etap": step,

        "obszar": target,

        "liczba": count,

        "opis": details,

    }


def _background_correction(image_bgr: np.ndarray, kernel_size: int) -> tuple[np.ndarray, np.ndarray]:

    kernel_size = _ensure_odd(kernel_size, minimum=15)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))


    channels = cv2.split(image_bgr)

    corrected_channels = []

    backgrounds = []


    for channel in channels:

        background = cv2.morphologyEx(channel, cv2.MORPH_OPEN, kernel)

        corrected = cv2.subtract(channel, background)

        corrected = cv2.add(corrected, int(np.median(background)))

        corrected_channels.append(corrected)

        backgrounds.append(background)


    return cv2.merge(corrected_channels), cv2.merge(backgrounds)


def _denoise(image_bgr: np.ndarray, config: ImageHubConfig) -> np.ndarray:

    if config.denoise_method == "median":

        kernel = _ensure_odd(config.median_kernel_size, minimum=3)

        return cv2.medianBlur(image_bgr, kernel)


    if config.denoise_method == "bilateral":

        diameter = max(3, int(config.bilateral_diameter))

        return cv2.bilateralFilter(image_bgr, diameter, sigmaColor=60, sigmaSpace=60)


    if config.denoise_method == "nlmeans":

        return cv2.fastNlMeansDenoisingColored(

            image_bgr,

            None,

            h=7,

            hColor=7,

            templateWindowSize=7,

            searchWindowSize=21,

        )


    return image_bgr.copy()


def _detect_small_artifacts(

    image_bgr: np.ndarray,

    kernel_size: int,

    max_area_px: int,

    dilation_px: int,

) -> tuple[np.ndarray, int, int]:

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


    kernel_size = _ensure_odd(kernel_size, minimum=3)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))


    bright_spots = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)

    dark_spots = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    response = cv2.max(bright_spots, dark_spots)


    if int(response.max()) == 0:

        return np.zeros_like(gray, dtype=np.uint8), 0, 0


    _, candidate_mask = cv2.threshold(response, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)


    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidate_mask, connectivity=8)

    artifact_mask = np.zeros_like(gray, dtype=np.uint8)

    artifact_components = 0


    max_area_px = max(1, int(max_area_px))


    for label in range(1, num_labels):

        area = int(stats[label, cv2.CC_STAT_AREA])

        if area <= max_area_px:

            artifact_mask[labels == label] = 255

            artifact_components += 1


    if dilation_px > 0 and artifact_components > 0:

        d = 2 * int(dilation_px) + 1

        dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))

        artifact_mask = cv2.dilate(artifact_mask, dil_kernel)


    artifact_pixels = int(np.count_nonzero(artifact_mask))

    return artifact_mask, artifact_components, artifact_pixels


def _contrast_normalization(image_bgr: np.ndarray) -> np.ndarray:

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)

    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    l_norm = clahe.apply(l_channel)

    lab_norm = cv2.merge([l_norm, a_channel, b_channel])

    return cv2.cvtColor(lab_norm, cv2.COLOR_LAB2BGR)


def run_image_hub(image_bgr: np.ndarray, config: ImageHubConfig | None = None) -> ImageHubResult:

    config = config or ImageHubConfig()


    report_rows: list[dict] = []

    images: Dict[str, np.ndarray] = {"HUB obraz wejściowy": image_bgr.copy()}


    working = image_bgr.copy()

    report_rows.append(

        _report_row(

            "wejście",

            "obraz",

            int(image_bgr.shape[0] * image_bgr.shape[1]),

            f"Wczytany obraz: {image_bgr.shape[1]} x {image_bgr.shape[0]} pikseli.",

        )

    )


    if config.background_correction:

        corrected, background = _background_correction(working, config.background_kernel_size)

        diff = cv2.absdiff(working, corrected)

        changed_pixels = int(np.count_nonzero(cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)))

        working = corrected

        images["HUB oszacowane tło"] = background

        images["HUB korekcja tła"] = corrected

        report_rows.append(

            _report_row(

                "korekcja_tła",

                "nierówne_oświetlenie",

                changed_pixels,

                f"Skorygowano nierówne tło metodą otwarcia morfologicznego; jądro={_ensure_odd(config.background_kernel_size, 15)} px.",

            )

        )

    else:

        report_rows.append(_report_row("korekcja_tła", "nierówne_oświetlenie", 0, "Pominięto według ustawień użytkownika."))


    before_denoise = working.copy()

    working = _denoise(working, config)

    denoise_diff = cv2.absdiff(before_denoise, working)

    denoise_changed_pixels = int(np.count_nonzero(cv2.cvtColor(denoise_diff, cv2.COLOR_BGR2GRAY)))

    images["HUB po odszumianiu"] = working.copy()

    report_rows.append(

        _report_row(

            "odszumianie",

            "szum_obrazu",

            denoise_changed_pixels,

            f"Zastosowana metoda odszumiania: {config.denoise_method}.",

        )

    )


    if config.remove_small_artifacts:

        artifact_mask, artifact_components, artifact_pixels = _detect_small_artifacts(

            working,

            kernel_size=config.artifact_kernel_size,

            max_area_px=config.max_artifact_area_px,

            dilation_px=config.artifact_dilation_px,

        )

        images["HUB maska artefaktów"] = artifact_mask


        if artifact_pixels > 0:

            working = cv2.inpaint(working, artifact_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)


        images["HUB po usunięciu artefaktów"] = working.copy()

        report_rows.append(

            _report_row(

                "wykrywanie_artefaktów",

                "drobne_plamki_pył_szum",

                artifact_components,

                f"Wykryto drobne komponenty artefaktów o powierzchni <= {config.max_artifact_area_px} px. Piksele maski po dylatacji: {artifact_pixels}.",

            )

        )

        report_rows.append(

            _report_row(

                "usuwanie_artefaktów",

                "drobne_plamki_pył_szum",

                artifact_pixels,

                "Piksele artefaktów odtworzono metodą inpaintingu OpenCV Telea.",

            )

        )

    else:

        report_rows.append(_report_row("wykrywanie_artefaktów", "drobne_plamki_pył_szum", 0, "Pominięto według ustawień użytkownika."))


    if config.contrast_normalization:

        before_contrast = working.copy()

        working = _contrast_normalization(working)

        diff = cv2.absdiff(before_contrast, working)

        changed_pixels = int(np.count_nonzero(cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)))

        images["HUB normalizacja kontrastu"] = working.copy()

        report_rows.append(

            _report_row(

                "normalizacja_kontrastu",

                "kontrast_lokalny",

                changed_pixels,

                "Zastosowano CLAHE w kanale L przestrzeni LAB.",

            )

        )

    else:

        report_rows.append(_report_row("normalizacja_kontrastu", "kontrast_lokalny", 0, "Pominięto według ustawień użytkownika."))


    images["HUB obraz oczyszczony"] = working.copy()

    report_rows.append(

        _report_row(

            "wyjście",

            "obraz",

            int(working.shape[0] * working.shape[1]),

            "Obraz oczyszczony jest gotowy do segmentacji i ekstrakcji cech.",

        )

    )


    return ImageHubResult(cleaned_image=working, images=images, report=pd.DataFrame(report_rows))


def export_image_hub_result(

    output_dir: str | Path,

    image_name: str,

    result: ImageHubResult,

) -> list[Path]:

    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)


    stem = Path(image_name).stem

    saved: list[Path] = []


    for view_name, image in result.images.items():

        safe_view = view_name.lower().replace(" ", "_")

        path = output_dir / f"{stem}_{safe_view}.png"

        write_image(path, image)

        saved.append(path)


    report_path = output_dir / f"{stem}_raport_HUB.xlsx"

    with pd.ExcelWriter(report_path, engine="openpyxl") as writer:

        result.report.to_excel(writer, sheet_name="raport_HUB", index=False)


    saved.append(report_path)

    return saved

