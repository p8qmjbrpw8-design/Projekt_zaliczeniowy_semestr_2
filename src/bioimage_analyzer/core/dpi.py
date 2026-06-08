from __future__ import annotations


from dataclasses import dataclass

from pathlib import Path

from typing import Optional


from PIL import Image


@dataclass

class DPIInfo:

    dpi_x: Optional[float] = None

    dpi_y: Optional[float] = None

    pixel_size_x_mm: Optional[float] = None

    pixel_size_y_mm: Optional[float] = None

    pixel_size_mm: Optional[float] = None

    source: str = "brak informacji o skali"


    @property

    def is_valid(self) -> bool:

        return self.pixel_size_mm is not None and self.pixel_size_mm > 0


    def to_summary_dict(self) -> dict:

        return {

            "dpi_x": self.dpi_x if self.dpi_x is not None else "",

            "dpi_y": self.dpi_y if self.dpi_y is not None else "",

            "rozmiar_piksela_x_mm_z_dpi": self.pixel_size_x_mm if self.pixel_size_x_mm is not None else "",

            "rozmiar_piksela_y_mm_z_dpi": self.pixel_size_y_mm if self.pixel_size_y_mm is not None else "",

            "rozmiar_piksela_mm_z_dpi": self.pixel_size_mm if self.pixel_size_mm is not None else "",

            "źródło_dpi": self.source,

        }


    def label_text(self) -> str:

        if not self.is_valid:

            return "Skala: brak wiarygodnych danych; wpisz DPI ręcznie albo użyj kalibracji punktowej."


        if self.dpi_x is not None and self.dpi_y is not None:

            if abs(self.dpi_x - self.dpi_y) < 1e-9:

                return f"DPI: {self.dpi_x:.3f}; skala: {self.pixel_size_mm:.6f} mm/piksel; źródło: {self.source}."


            return (

                f"DPI X/Y: {self.dpi_x:.3f} / {self.dpi_y:.3f}; "

                f"skala średnia: {self.pixel_size_mm:.6f} mm/piksel; źródło: {self.source}."

            )


        return f"Skala: {self.pixel_size_mm:.6f} mm/piksel; źródło: {self.source}."


def _as_float(value) -> Optional[float]:

    try:

        if isinstance(value, tuple) and len(value) == 2:

            numerator, denominator = value

            if denominator:

                return float(numerator) / float(denominator)

        return float(value)

    except Exception:

        return None


def _valid_dpi(value: Optional[float]) -> bool:

    return value is not None and 1.0 < value < 50000.0


def dpi_to_pixel_size_mm(dpi_x: float, dpi_y: Optional[float] = None, source: str = "DPI wpisane ręcznie") -> DPIInfo:

    dpi_y = dpi_x if dpi_y is None else dpi_y


    if not _valid_dpi(dpi_x) or not _valid_dpi(dpi_y):

        return DPIInfo(source="nieprawidłowe DPI")


    pixel_size_x = 25.4 / float(dpi_x)

    pixel_size_y = 25.4 / float(dpi_y)

    pixel_size_mean = (pixel_size_x + pixel_size_y) / 2.0


    return DPIInfo(

        dpi_x=float(dpi_x),

        dpi_y=float(dpi_y),

        pixel_size_x_mm=pixel_size_x,

        pixel_size_y_mm=pixel_size_y,

        pixel_size_mm=pixel_size_mean,

        source=source,

    )


def manual_pixel_size_info(pixel_size_mm: float, source: str = "kalibracja ręczna") -> DPIInfo:

    if pixel_size_mm <= 0:

        return DPIInfo(source="nieprawidłowa kalibracja ręczna")


    return DPIInfo(

        dpi_x=None,

        dpi_y=None,

        pixel_size_x_mm=None,

        pixel_size_y_mm=None,

        pixel_size_mm=float(pixel_size_mm),

        source=source,

    )


def read_image_dpi(path: str | Path) -> DPIInfo:

    path = Path(path)


    try:

        with Image.open(path) as img:

            info = img.info or {}


            dpi = info.get("dpi")

            if isinstance(dpi, tuple) and len(dpi) >= 2:

                dpi_x = _as_float(dpi[0])

                dpi_y = _as_float(dpi[1])

                if _valid_dpi(dpi_x) and _valid_dpi(dpi_y):

                    return dpi_to_pixel_size_mm(dpi_x, dpi_y, source="metadane obrazu DPI")


            jfif_density = info.get("jfif_density")

            jfif_unit = info.get("jfif_unit")

            if isinstance(jfif_density, tuple) and len(jfif_density) >= 2:

                x_density = _as_float(jfif_density[0])

                y_density = _as_float(jfif_density[1])


                if jfif_unit == 1 and _valid_dpi(x_density) and _valid_dpi(y_density):

                    return dpi_to_pixel_size_mm(x_density, y_density, source="metadane JPEG/JFIF DPI")


                if jfif_unit == 2 and x_density and y_density:

                    return dpi_to_pixel_size_mm(x_density * 2.54, y_density * 2.54, source="metadane JPEG/JFIF: piksele/cm")


            tags = getattr(img, "tag_v2", None)

            if tags is not None:

                x_res = _as_float(tags.get(282))

                y_res = _as_float(tags.get(283))

                unit = tags.get(296)


                if x_res and y_res:

                    if unit == 2:

                        return dpi_to_pixel_size_mm(x_res, y_res, source="metadane TIFF DPI")

                    if unit == 3:

                        return dpi_to_pixel_size_mm(x_res * 2.54, y_res * 2.54, source="metadane TIFF: piksele/cm")


    except Exception:

        return DPIInfo(source="nie udało się odczytać metadanych DPI")


    return DPIInfo(source="brak metadanych DPI")

