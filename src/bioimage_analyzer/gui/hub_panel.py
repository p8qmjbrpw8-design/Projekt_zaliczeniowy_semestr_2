from __future__ import annotations


from pathlib import Path

from typing import Callable, Optional


import pandas as pd

from PySide6.QtWidgets import (

    QCheckBox,

    QComboBox,

    QDockWidget,

    QFileDialog,

    QFormLayout,

    QGroupBox,

    QLabel,

    QMessageBox,

    QPushButton,

    QSpinBox,

    QTableView,

    QVBoxLayout,

    QWidget,

)


from bioimage_analyzer.core.image_hub import (

    ImageHubConfig,

    ImageHubResult,

    export_image_hub_result,

    run_image_hub,

)

from bioimage_analyzer.gui.image_document import ImageDocument

from bioimage_analyzer.gui.models import PandasTableModel


class HubPanel(QDockWidget):

    def __init__(self, active_document_provider: Callable[[], Optional[ImageDocument]], parent=None):

        super().__init__("HUB — przygotowanie obrazu laboratoryjnego", parent)


        self.active_document_provider = active_document_provider

        self.last_result: Optional[ImageHubResult] = None

        self.report_model = PandasTableModel(pd.DataFrame())


        root = QWidget()

        layout = QVBoxLayout(root)


        info = QLabel(

            "HUB czyści surowe zdjęcie przed segmentacją: koryguje tło, "

            "ogranicza szum, wykrywa drobne artefakty i usuwa je przez inpainting."

        )

        info.setWordWrap(True)


        config_group = QGroupBox("Opcje czyszczenia obrazu")

        form = QFormLayout(config_group)


        self.background_correction = QCheckBox("Koryguj nierówne tło / oświetlenie")

        self.background_correction.setChecked(True)


        self.background_kernel = QSpinBox()

        self.background_kernel.setRange(15, 501)

        self.background_kernel.setSingleStep(2)

        self.background_kernel.setValue(61)


        self.denoise_method = QComboBox()

        self.denoise_method.addItem("Filtr medianowy", "median")

        self.denoise_method.addItem("Filtr bilateralny", "bilateral")

        self.denoise_method.addItem("Non-local means", "nlmeans")

        self.denoise_method.addItem("Bez odszumiania", "none")


        self.median_kernel = QSpinBox()

        self.median_kernel.setRange(3, 31)

        self.median_kernel.setSingleStep(2)

        self.median_kernel.setValue(3)


        self.remove_artifacts = QCheckBox("Wykrywaj i usuwaj drobne artefakty")

        self.remove_artifacts.setChecked(True)


        self.artifact_kernel = QSpinBox()

        self.artifact_kernel.setRange(3, 101)

        self.artifact_kernel.setSingleStep(2)

        self.artifact_kernel.setValue(9)


        self.max_artifact_area = QSpinBox()

        self.max_artifact_area.setRange(1, 10000)

        self.max_artifact_area.setValue(80)


        self.artifact_dilation = QSpinBox()

        self.artifact_dilation.setRange(0, 20)

        self.artifact_dilation.setValue(2)


        self.contrast_normalization = QCheckBox("Opcjonalna normalizacja kontrastu lokalnego")

        self.contrast_normalization.setChecked(False)


        self.use_for_analysis = QCheckBox("Użyj obrazu oczyszczonego przez HUB do analizy")

        self.use_for_analysis.setChecked(True)


        form.addRow(self.background_correction)

        form.addRow("Jądro korekcji tła:", self.background_kernel)

        form.addRow("Odszumianie:", self.denoise_method)

        form.addRow("Jądro mediany:", self.median_kernel)

        form.addRow(self.remove_artifacts)

        form.addRow("Jądro wykrywania artefaktów:", self.artifact_kernel)

        form.addRow("Maks. powierzchnia artefaktu [px]:", self.max_artifact_area)

        form.addRow("Dylatacja maski artefaktów [px]:", self.artifact_dilation)

        form.addRow(self.contrast_normalization)

        form.addRow(self.use_for_analysis)


        action_group = QGroupBox("Akcje")

        action_layout = QVBoxLayout(action_group)


        self.clean_button = QPushButton("Wyczyść aktywny obraz w HUB")

        self.clean_button.clicked.connect(self.clean_active_image)


        self.export_button = QPushButton("Eksportuj obrazy HUB + raport")

        self.export_button.clicked.connect(self.export_hub_result)


        self.status_label = QLabel("Nie wykonano jeszcze czyszczenia HUB.")

        self.status_label.setWordWrap(True)


        action_layout.addWidget(self.clean_button)

        action_layout.addWidget(self.export_button)

        action_layout.addWidget(self.status_label)


        self.report_view = QTableView()

        self.report_view.setAlternatingRowColors(True)

        self.report_view.setModel(self.report_model)


        layout.addWidget(info)

        layout.addWidget(config_group)

        layout.addWidget(action_group)

        layout.addWidget(QLabel("Raport HUB — co zostało wyczyszczone:"))

        layout.addWidget(self.report_view, stretch=1)


        self.setWidget(root)


    def _config(self) -> ImageHubConfig:

        return ImageHubConfig(

            background_correction=self.background_correction.isChecked(),

            background_kernel_size=self.background_kernel.value(),

            denoise_method=self.denoise_method.currentData(),

            median_kernel_size=self.median_kernel.value(),

            remove_small_artifacts=self.remove_artifacts.isChecked(),

            artifact_kernel_size=self.artifact_kernel.value(),

            max_artifact_area_px=self.max_artifact_area.value(),

            artifact_dilation_px=self.artifact_dilation.value(),

            contrast_normalization=self.contrast_normalization.isChecked(),

            use_cleaned_as_analysis_input=self.use_for_analysis.isChecked(),

        )


    def clean_active_image(self) -> None:

        document = self.active_document_provider()

        if document is None:

            QMessageBox.information(self, "Brak obrazu", "Najpierw otwórz i wybierz obraz.")

            return


        try:

            result = run_image_hub(document.original_image, self._config())

            self.last_result = result


            document.set_hub_result(

                hub_images=result.images,

                cleaned_image=result.cleaned_image,

                report=result.report,

                use_for_analysis=self.use_for_analysis.isChecked(),

            )


            self.report_model.set_dataframe(result.report)

            self.report_view.resizeColumnsToContents()


            artifact_rows = result.report[result.report["etap"].isin(["wykrywanie_artefaktów", "usuwanie_artefaktów"])]

            artifact_summary = "; ".join(

                f"{row['etap']}: {row['liczba']}" for _, row in artifact_rows.iterrows()

            )


            if self.use_for_analysis.isChecked():

                mode = "Obraz oczyszczony będzie użyty w kolejnej segmentacji."

            else:

                mode = "Obraz oczyszczony jest tylko pokazany; analiza pozostaje na oryginale."


            self.status_label.setText(f"Czyszczenie HUB zakończone. {artifact_summary}. {mode}")


        except Exception as exc:

            QMessageBox.critical(self, "Błąd czyszczenia obrazu w HUB", str(exc))


    def export_hub_result(self) -> None:

        document = self.active_document_provider()

        if document is None or self.last_result is None:

            QMessageBox.information(self, "Brak wyniku HUB", "Najpierw uruchom czyszczenie HUB dla aktywnego obrazu.")

            return


        output_dir = QFileDialog.getExistingDirectory(

            self,

            "Wybierz folder do zapisu obrazów i raportu HUB",

            "",

        )

        if not output_dir:

            return


        try:

            saved = export_image_hub_result(

                output_dir=output_dir,

                image_name=document.image_path.name,

                result=self.last_result,

            )

            self.status_label.setText(f"Wyeksportowano {len(saved)} plików HUB do folderu: {output_dir}.")

        except Exception as exc:

            QMessageBox.critical(self, "Błąd eksportu HUB", str(exc))

