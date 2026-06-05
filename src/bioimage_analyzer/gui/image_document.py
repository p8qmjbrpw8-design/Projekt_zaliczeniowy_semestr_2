from __future__ import annotations


from pathlib import Path

from typing import Dict, Optional, Tuple


import numpy as np

import pandas as pd

from PySide6.QtCore import Signal

from PySide6.QtWidgets import QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget


from bioimage_analyzer.core.dpi import DPIInfo

from bioimage_analyzer.gui.viewer import ImageGraphicsView


class ImageDocument(QWidget):

    roi_changed = Signal(object)


    def __init__(self, image_path: str | Path, image_bgr: np.ndarray, dpi_info: DPIInfo | None = None, parent=None):

        super().__init__(parent)


        self.image_path = Path(image_path)

        self.original_image = image_bgr

        self.dpi_info = dpi_info or DPIInfo()


        self.hub_cleaned_image: Optional[np.ndarray] = None

        self.use_hub_cleaned_for_analysis: bool = False

        self.hub_report: pd.DataFrame = pd.DataFrame()


        self.presegmentation_mask: Optional[np.ndarray] = None

        self.presegmentation_source_image: Optional[np.ndarray] = None

        self.presegmentation_black_white: Optional[np.ndarray] = None

        self.presegmentation_summary: dict = {}

        self.has_presegmentation: bool = False


        self.images: Dict[str, np.ndarray] = {"Oryginał": image_bgr}

        self.last_roi: Optional[Tuple[int, int, int, int]] = None

        self.has_analysis: bool = False


        self.viewer = ImageGraphicsView()

        self.viewer.roi_changed.connect(self.roi_changed.emit)


        self.mode_combo = QComboBox()

        self.mode_combo.setObjectName("imageViewCombo")

        self.mode_combo.addItems(list(self.images.keys()))

        self.mode_combo.currentTextChanged.connect(self._display_selected_image)


        self.reset_zoom_button = QPushButton("Reset widoku")

        self.reset_zoom_button.setObjectName("imageToolbarButton")

        self.reset_zoom_button.clicked.connect(self.viewer.reset_view)


        self.clear_roi_button = QPushButton("Wyczyść ROI")

        self.clear_roi_button.setObjectName("imageToolbarButton")

        self.clear_roi_button.clicked.connect(self.viewer.clear_roi)


        self.view_label = QLabel("Widok laboratoryjny:")

        self.view_label.setObjectName("imageToolbarLabel")


        toolbar_frame = QFrame()

        toolbar_frame.setObjectName("imageDocumentToolbar")

        toolbar = QHBoxLayout(toolbar_frame)

        toolbar.setContentsMargins(10, 8, 10, 8)

        toolbar.setSpacing(8)

        toolbar.addWidget(self.view_label)

        toolbar.addWidget(self.mode_combo, stretch=1)

        toolbar.addWidget(self.reset_zoom_button)

        toolbar.addWidget(self.clear_roi_button)


        layout = QVBoxLayout(self)

        layout.setContentsMargins(6, 6, 6, 6)

        layout.setSpacing(6)

        layout.addWidget(toolbar_frame)

        layout.addWidget(self.viewer, stretch=1)


        self.viewer.set_image(self.original_image)


    def _refresh_combo(self, target: str | None = None) -> None:

        current = target or self.mode_combo.currentText()

        self.mode_combo.blockSignals(True)

        self.mode_combo.clear()

        self.mode_combo.addItems(list(self.images.keys()))

        self.mode_combo.blockSignals(False)


        index = self.mode_combo.findText(current)

        if index < 0 and self.images:

            index = 0

        if index >= 0:

            self.mode_combo.setCurrentIndex(index)

        self._display_selected_image(self.mode_combo.currentText())


    def set_presegmentation_images(

        self,

        images: Dict[str, np.ndarray],

        root_mask: np.ndarray,

        source_image: np.ndarray,

        black_white: np.ndarray,

        summary: dict,

        last_roi: Optional[Tuple[int, int, int, int]] = None,

    ) -> None:

        self.presegmentation_mask = (root_mask > 0).astype(np.uint8)

        self.presegmentation_source_image = source_image

        self.presegmentation_black_white = black_white

        self.presegmentation_summary = dict(summary)

        self.has_presegmentation = True

        self.has_analysis = False

        self.last_roi = last_roi


        self.images = images

        self._refresh_combo(target="Podział przed analizą — główny niebieski, boczne pomarańczowe" if "Podział przed analizą — główny niebieski, boczne pomarańczowe" in self.images else "Segmentacja — korzeń czarny, tło białe")


    def set_analysis_images(

        self,

        images: Dict[str, np.ndarray],

        last_roi: Optional[Tuple[int, int, int, int]] = None,

    ) -> None:

        self.images = images

        self.last_roi = last_roi

        self.has_analysis = True


        target = (

            "Segmentacja — korzeń czarny, tło białe"

            if "Segmentacja — korzeń czarny, tło białe" in self.images

            else ("Architektura korzeni" if "Architektura korzeni" in self.images else "Nałożenie wyników")

        )

        self._refresh_combo(target=target)


    def set_hub_result(

        self,

        hub_images: Dict[str, np.ndarray],

        cleaned_image: np.ndarray,

        report: pd.DataFrame,

        use_for_analysis: bool = True,

    ) -> None:

        self.hub_cleaned_image = cleaned_image

        self.hub_report = report.copy()

        self.use_hub_cleaned_for_analysis = use_for_analysis


        self.presegmentation_mask = None

        self.presegmentation_source_image = None

        self.presegmentation_black_white = None

        self.presegmentation_summary = {}

        self.has_presegmentation = False


        merged = {"Oryginał": self.original_image}

        merged.update(hub_images)

        self.images = merged

        self.has_analysis = False


        target = "HUB obraz oczyszczony" if "HUB obraz oczyszczony" in self.images else "Oryginał"

        self._refresh_combo(target=target)


    def _display_selected_image(self, name: str) -> None:

        image = self.images.get(name)

        if image is not None:

            self.viewer.set_image(image)


    def get_roi(self) -> Optional[Tuple[int, int, int, int]]:

        return self.viewer.get_roi_rect_pixels()


    def analysis_source_image(self) -> np.ndarray:

        if self.use_hub_cleaned_for_analysis and self.hub_cleaned_image is not None:

            return self.hub_cleaned_image

        return self.original_image


    def current_analysis_image(self) -> np.ndarray:

        if self.presegmentation_source_image is not None:

            return self.presegmentation_source_image

        return self.images.get("Oryginał", self.analysis_source_image())


    def current_mask(self) -> Optional[np.ndarray]:

        if self.presegmentation_mask is not None:

            return self.presegmentation_mask.astype(np.uint8)


        mask = self.images.get("Maska oczyszczona")

        if mask is None:

            mask = self.images.get("Maska robocza do analizy")

        if mask is None:

            return None

        return (mask > 0).astype(np.uint8)

