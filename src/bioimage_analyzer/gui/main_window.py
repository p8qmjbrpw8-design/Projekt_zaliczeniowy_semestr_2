from __future__ import annotations


from pathlib import Path

from typing import List, Optional, Tuple


import pandas as pd

from PySide6.QtCore import Qt

from PySide6.QtGui import QAction, QKeySequence

from PySide6.QtWidgets import (

    QFileDialog,

    QDialog,

    QDoubleSpinBox,

    QLabel,

    QMainWindow,

    QMdiArea,

    QMessageBox,

    QPushButton,

    QToolBar,

)


from bioimage_analyzer.core.dpi import read_image_dpi

from bioimage_analyzer.core.exporting import export_analysis_images

from bioimage_analyzer.core.image_processing import analyze_existing_mask, presegmentation_from_mask, presegment_root, process_image, read_image

from bioimage_analyzer.core.reporting import generate_pdf_report

from bioimage_analyzer.gui.calibration import ScaleCalibrationDialog

from bioimage_analyzer.gui.hub_panel import HubPanel

from bioimage_analyzer.gui.image_document import ImageDocument

from bioimage_analyzer.gui.mask_editor import MaskEditorDialog

from bioimage_analyzer.gui.ml_panel import MLPanel

from bioimage_analyzer.gui.results_panel import ResultsPanel

from bioimage_analyzer.gui.segmentation_editor import SegmentationEditorDialog

from bioimage_analyzer.gui.settings_panel import SettingsPanel


class MainWindow(QMainWindow):

    def __init__(self):

        super().__init__()


        self.setWindowTitle("Analiza obrazów korzeniowych")


        self.mdi = QMdiArea()

        self.mdi.setViewMode(QMdiArea.SubWindowView)

        self.setCentralWidget(self.mdi)


        self.stage_label = QLabel("Etap: gotowe")

        self.stage_label.setObjectName("stageLabel")


        self.scale_label = QLabel("Skala: wpisz DPI ręcznie")

        self.scale_label.setObjectName("scaleLabel")


        self.main_dpi_spin = QDoubleSpinBox()

        self.main_dpi_spin.setObjectName("mainDpiSpin")

        self.main_dpi_spin.setRange(1.0, 50000.0)

        self.main_dpi_spin.setDecimals(3)

        self.main_dpi_spin.setSingleStep(50.0)

        self.main_dpi_spin.setValue(600.0)

        self.main_dpi_spin.setSuffix(" DPI")

        self.main_dpi_spin.setToolTip("Wpisz DPI liczbowo, np. 600. Skala zostanie obliczona jako 25,4 / DPI.")


        self.apply_main_dpi_button = QPushButton("Zastosuj DPI")

        self.apply_main_dpi_button.setObjectName("applyMainDpiButton")

        self.apply_main_dpi_button.setToolTip("Zastosuj DPI wpisane w głównym oknie.")


        self.settings_panel = SettingsPanel(self)

        self.results_panel = ResultsPanel(self)

        self.hub_panel = HubPanel(self.active_document, self)

        self.ml_panel = MLPanel(self.current_summary_dataframe, self)


        self.summary_rows: List[dict] = []

        self.region_frames: List[pd.DataFrame] = []


        self._create_actions()

        self._create_menus()

        self._create_toolbar()

        self._setup_status_bar()

        self._setup_non_overlapping_panels()


        self.settings_panel.analyze_requested.connect(self.analyze_active_image)

        self.apply_main_dpi_button.clicked.connect(self.apply_main_window_dpi)

        self.main_dpi_spin.editingFinished.connect(self.apply_main_window_dpi)

        self.mdi.subWindowActivated.connect(self._on_subwindow_activated)


        self.apply_main_window_dpi(show_message=False)


        self.statusBar().showMessage("Gotowe. Rozpocznij od kroku 1: Otwórz obraz.")

        self.stage_label.setText("Etap: gotowe")


    def _setup_status_bar(self) -> None:

        self.statusBar().addPermanentWidget(self.stage_label, 1)

        self.statusBar().addPermanentWidget(self.scale_label, 1)


    def apply_main_window_dpi(self, show_message: bool = True) -> None:


        try:

            dpi = float(self.main_dpi_spin.value())


            self.settings_panel.same_dpi_xy.setChecked(True)

            self.settings_panel.dpi_x.setValue(dpi)

            self.settings_panel.dpi_y.setValue(dpi)

            self.settings_panel.apply_manual_dpi()


            info = self.settings_panel.current_dpi_info()

            self.scale_label.setText(info.label_text())

            self.stage_label.setText(f"Etap 2: DPI {dpi:.3f} zastosowane")


            if show_message:

                pixel_size = info.pixel_size_mm if info.pixel_size_mm is not None else 0.0

                self.statusBar().showMessage(

                    f"Zastosowano DPI = {dpi:.3f}. Skala: {pixel_size:.6f} mm/piksel."

                )


        except Exception as exc:

            QMessageBox.warning(self, "Błąd DPI", f"Nie udało się zastosować DPI z głównego okna.\\n\\n{exc}")


    def _add_toolbar_separator_label(self, toolbar: QToolBar, text: str) -> None:

        label = QLabel(text)

        label.setObjectName("toolbarSectionLabel")

        toolbar.addWidget(label)


    def _setup_non_overlapping_panels(self) -> None:


        self.settings_panel.setMinimumSize(520, 760)

        self.results_panel.setMinimumSize(900, 420)

        self.hub_panel.setMinimumSize(640, 820)

        self.ml_panel.setMinimumSize(640, 760)


        self.addDockWidget(Qt.RightDockWidgetArea, self.settings_panel)

        self.addDockWidget(Qt.BottomDockWidgetArea, self.results_panel)

        self.addDockWidget(Qt.RightDockWidgetArea, self.hub_panel)

        self.addDockWidget(Qt.RightDockWidgetArea, self.ml_panel)


        for panel in [self.settings_panel, self.results_panel, self.hub_panel, self.ml_panel]:

            try:

                panel.setFloating(True)

            except Exception:

                pass

            panel.hide()


    def _create_actions(self) -> None:

        self.open_action = QAction("1  Otwórz obraz", self)

        self.open_action.setShortcut(QKeySequence.Open)

        self.open_action.triggered.connect(self.open_images)


        self.export_action = QAction("10  Eksport wyników", self)

        self.export_action.setShortcut(QKeySequence.SaveAs)

        self.export_action.triggered.connect(self.export_results)


        self.save_images_action = QAction("8  Zapisz obrazy", self)

        self.save_images_action.triggered.connect(self.save_active_analysis_images)


        self.pdf_report_action = QAction("9  Raport PDF", self)

        self.pdf_report_action.triggered.connect(self.generate_report)


        self.quit_action = QAction("Zamknij", self)

        self.quit_action.setShortcut(QKeySequence.Quit)

        self.quit_action.triggered.connect(self.close)


        self.segment_action = QAction("4  Segmentuj korzeń", self)

        self.segment_action.setShortcut("Ctrl+G")

        self.segment_action.triggered.connect(self.segment_active_root)


        self.analyze_action = QAction("6  Analizuj segmentację", self)

        self.analyze_action.setShortcut("Ctrl+R")

        self.analyze_action.triggered.connect(self.analyze_active_image)


        self.edit_mask_action = QAction("5  Popraw segmentację", self)

        self.edit_mask_action.setShortcut("Ctrl+E")

        self.edit_mask_action.triggered.connect(self.edit_active_mask)


        self.calibrate_scale_action = QAction("2b Kalibracja punktowa", self)

        self.calibrate_scale_action.setShortcut("Ctrl+K")

        self.calibrate_scale_action.triggered.connect(self.calibrate_scale)


        self.tile_action = QAction("Ułóż okna kafelkowo", self)

        self.tile_action.triggered.connect(self.mdi.tileSubWindows)


        self.cascade_action = QAction("Ułóż okna kaskadowo", self)

        self.cascade_action.triggered.connect(self.mdi.cascadeSubWindows)


        self.clear_results_action = QAction("Wyczyść wyniki", self)

        self.clear_results_action.triggered.connect(self.clear_results)


        self.show_settings_action = QAction("2b Ustawienia zaawansowane", self)

        self.show_settings_action.triggered.connect(lambda: self._show_floating_panel(self.settings_panel, 540, 820))


        self.show_results_action = QAction("7  Wyniki", self)

        self.show_results_action.triggered.connect(lambda: self._show_floating_panel(self.results_panel, 980, 480))


        self.show_hub_action = QAction("3  HUB", self)

        self.show_hub_action.triggered.connect(lambda: self._show_floating_panel(self.hub_panel, 640, 820))


        self.show_ml_action = QAction("11  ML", self)

        self.show_ml_action.triggered.connect(lambda: self._show_floating_panel(self.ml_panel, 640, 760))


    def _create_menus(self) -> None:

        file_menu = self.menuBar().addMenu("Plik")

        file_menu.addAction(self.open_action)

        file_menu.addAction(self.export_action)

        file_menu.addAction(self.save_images_action)

        file_menu.addAction(self.pdf_report_action)

        file_menu.addSeparator()

        file_menu.addAction(self.quit_action)


        analysis_menu = self.menuBar().addMenu("Analiza")

        analysis_menu.addAction(self.calibrate_scale_action)

        analysis_menu.addAction(self.show_hub_action)

        analysis_menu.addAction(self.segment_action)

        analysis_menu.addAction(self.edit_mask_action)

        analysis_menu.addAction(self.analyze_action)

        analysis_menu.addSeparator()

        analysis_menu.addAction(self.save_images_action)

        analysis_menu.addAction(self.pdf_report_action)

        analysis_menu.addSeparator()

        analysis_menu.addAction(self.clear_results_action)


        modules_menu = self.menuBar().addMenu("Moduły")

        modules_menu.addAction(self.show_settings_action)

        modules_menu.addAction(self.show_results_action)

        modules_menu.addSeparator()

        modules_menu.addAction(self.show_hub_action)

        modules_menu.addAction(self.show_ml_action)


        view_menu = self.menuBar().addMenu("Widok")

        view_menu.addAction(self.tile_action)

        view_menu.addAction(self.cascade_action)


    def _create_toolbar(self) -> None:

        toolbar = QToolBar("Kroki pracy", self)

        toolbar.setObjectName("workflowToolbar")

        toolbar.setMovable(False)


        toolbar.addAction(self.open_action)

        toolbar.addWidget(QLabel("DPI:"))

        toolbar.addWidget(self.main_dpi_spin)

        toolbar.addWidget(self.apply_main_dpi_button)

        toolbar.addAction(self.show_settings_action)

        toolbar.addAction(self.show_hub_action)

        toolbar.addAction(self.segment_action)

        toolbar.addAction(self.edit_mask_action)

        toolbar.addAction(self.analyze_action)

        toolbar.addAction(self.show_results_action)

        toolbar.addAction(self.save_images_action)

        toolbar.addAction(self.pdf_report_action)

        toolbar.addAction(self.export_action)

        toolbar.addAction(self.show_ml_action)


        toolbar.addSeparator()

        toolbar.addAction(self.tile_action)

        toolbar.addAction(self.cascade_action)


        self.addToolBar(toolbar)


    def _show_docked_panel(self, panel) -> None:


        self._show_floating_panel(panel, max(panel.width(), 600), max(panel.height(), 500))


    def _show_floating_panel(self, panel, width: int, height: int) -> None:

        try:

            panel.setFloating(True)

            panel.resize(width, height)

            panel.show()

            panel.raise_()

            panel.activateWindow()

        except Exception as exc:

            QMessageBox.warning(self, "Nie można otworzyć modułu", f"Moduł nie został otwarty.\n\n{exc}")


    def _on_subwindow_activated(self) -> None:

        document = self.active_document()

        if document is not None:

            self.settings_panel.apply_dpi_info(document.dpi_info)

            self.scale_label.setText(self.settings_panel.current_dpi_info().label_text())


    def active_document(self) -> ImageDocument | None:

        subwindow = self.mdi.activeSubWindow()

        if subwindow is None:

            return None

        widget = subwindow.widget()

        if isinstance(widget, ImageDocument):

            return widget

        return None


    def current_summary_dataframe(self) -> pd.DataFrame:

        return pd.DataFrame(self.summary_rows)


    def current_regions_dataframe(self) -> pd.DataFrame:

        return pd.concat(self.region_frames, ignore_index=True) if self.region_frames else pd.DataFrame()


    def open_images(self) -> None:

        paths, _ = QFileDialog.getOpenFileNames(

            self,

            "Otwórz obrazy biologiczne",

            "",

            "Obrazy (*.png *.jpg *.jpeg *.tif *.tiff *.bmp);;Wszystkie pliki (*.*)",

        )


        for path in paths:

            try:

                image = read_image(path)

                dpi_info = read_image_dpi(path)

                document = ImageDocument(path, image, dpi_info=dpi_info)

                subwindow = self.mdi.addSubWindow(document)

                subwindow.setWindowTitle(Path(path).name)

                subwindow.resize(900, 700)

                subwindow.show()


                self.settings_panel.apply_dpi_info(dpi_info)


            except Exception as exc:

                QMessageBox.critical(self, "Błąd wczytywania obrazu", f"Nie można otworzyć:\n{path}\n\n{exc}")


        if paths:

            self.statusBar().showMessage(

                f"Otworzono {len(paths)} obrazów. Wpisz DPI w głównym oknie, np. 600, i kliknij: Zastosuj DPI."

            )


    def _append_result(

        self,

        summary: dict,

        regions: pd.DataFrame,

        roi: Optional[Tuple[int, int, int, int]],

        result_source: str,

        document: ImageDocument,

    ) -> None:

        summary = dict(summary)

        summary["źródło_wyniku"] = result_source

        summary.update(self.settings_panel.current_dpi_info().to_summary_dict())


        if roi is None:

            summary.update({"roi_x": "", "roi_y": "", "roi_szerokość": "", "roi_wysokość": ""})

        else:

            x, y, w, h = roi

            summary.update({"roi_x": x, "roi_y": y, "roi_szerokość": w, "roi_wysokość": h})


        self.summary_rows.append(summary)


        regions = regions.copy()

        if not regions.empty:

            regions["źródło_wyniku"] = result_source

            for key, value in self.settings_panel.current_dpi_info().to_summary_dict().items():

                regions[key] = value

            if roi is None:

                regions["roi_x"] = ""

                regions["roi_y"] = ""

            else:

                regions["roi_x"] = roi[0]

                regions["roi_y"] = roi[1]

            self.region_frames.append(regions)


        self._refresh_results_table()


    def segment_active_root(self) -> None:

        document = self.active_document()

        if document is None:

            QMessageBox.information(self, "Brak obrazu", "Najpierw otwórz i wybierz okno z obrazem.")

            return


        try:

            config = self.settings_panel.config()

            roi = document.get_roi()

            result = presegment_root(

                image_bgr=document.analysis_source_image(),

                image_name=document.image_path.name,

                roi=roi,

                config=config,

            )


            root_mask = result.images["Maska robocza do analizy"]

            black_white = result.images["Segmentacja — korzeń czarny, tło białe"]

            source_image = result.images["Oryginał"]


            document.set_presegmentation_images(

                images=result.images,

                root_mask=root_mask,

                source_image=source_image,

                black_white=black_white,

                summary=result.summary,

                last_roi=roi,

            )


            black_pixels = int(result.summary.get("czarne_piksele_korzenia", 0))

            fraction = float(result.summary.get("udział_czarnych_pikseli_korzenia", 0.0)) * 100.0


            self.stage_label.setText("Etap 4: segmentacja gotowa")

            self.statusBar().showMessage(

                f"Segmentacja gotowa: korzeń = {black_pixels} czarnych pikseli ({fraction:.2f}% obrazu). "

                "Teraz kliknij: Popraw segmentację, a dopiero potem Analizuj segmentację."

            )


        except Exception as exc:

            QMessageBox.critical(self, "Błąd segmentacji korzenia", str(exc))


    def analyze_active_image(self) -> None:

        document = self.active_document()

        if document is None:

            QMessageBox.information(self, "Brak obrazu", "Najpierw otwórz i wybierz okno z obrazem.")

            return


        try:

            config = self.settings_panel.config()


            if document.has_presegmentation and document.presegmentation_mask is not None and document.presegmentation_source_image is not None:

                roi = document.last_roi

                result = analyze_existing_mask(

                    image_bgr=document.presegmentation_source_image,

                    mask=document.presegmentation_mask,

                    image_name=document.image_path.name,

                    pixel_size_mm=config.pixel_size_mm,

                )


                black_white = document.presegmentation_black_white

                if black_white is not None:

                    result.images["Segmentacja — korzeń czarny, tło białe"] = black_white

                result.images["Maska robocza do analizy"] = (document.presegmentation_mask.astype("uint8") * 255)


                result.summary.update(document.presegmentation_summary)

                result.summary["etap"] = "analiza_z_wcześniejszej_segmentacji"

                result.summary["analizowane_piksele"] = "tylko czarne piksele korzenia z widoku segmentacji"

                source_label = "segmentacja_przed_analizą"

            else:

                QMessageBox.information(

                    self,

                    "Najpierw wykonaj segmentację",

                    "Najpierw kliknij „Segmentuj korzeń”. Analiza liczy teraz cechy z gotowej segmentacji: korzeń czarny, tło białe.",

                )

                return


            document.set_analysis_images(result.images, last_roi=roi)


            self._append_result(

                summary=result.summary,

                regions=result.regions,

                roi=roi,

                result_source=source_label,

                document=document,

            )


            self._show_floating_panel(self.results_panel, 980, 480)

            self.stage_label.setText("Etap 6: analiza zakończona")

            self.statusBar().showMessage(f"Analiza zakończona: {document.image_path.name}")


        except Exception as exc:

            QMessageBox.critical(self, "Błąd analizy", str(exc))


    def edit_active_mask(self) -> None:

        document = self.active_document()

        if document is None:

            QMessageBox.information(self, "Brak obrazu", "Najpierw otwórz i wybierz okno z obrazem.")

            return


        if not document.has_presegmentation or document.presegmentation_mask is None:

            QMessageBox.information(

                self,

                "Brak segmentacji",

                "Najpierw kliknij „Segmentuj korzeń”. Potem możesz poprawić segmentację czarnym lub białym pędzlem.",

            )

            return


        dialog = SegmentationEditorDialog(document.presegmentation_mask, parent=self)

        if dialog.exec() != QDialog.DialogCode.Accepted:

            return


        edited_mask = dialog.edited_mask()


        try:

            config = self.settings_panel.config()

            source_image = document.presegmentation_source_image

            if source_image is None:

                source_image = document.analysis_source_image()


            result = presegmentation_from_mask(

                image_bgr=source_image,

                image_name=document.image_path.name,

                mask=edited_mask,

                config=config,

                roi=document.last_roi,

                source_note="segmentacja_poprawiona_ręcznie_przed_analizą",

            )


            root_mask = result.images["Maska robocza do analizy"]

            black_white = result.images["Segmentacja — korzeń czarny, tło białe"]

            source_image = result.images["Oryginał"]


            document.set_presegmentation_images(

                images=result.images,

                root_mask=root_mask,

                source_image=source_image,

                black_white=black_white,

                summary=result.summary,

                last_roi=document.last_roi,

            )


            black_pixels = int(result.summary.get("czarne_piksele_korzenia", 0))

            self.stage_label.setText("Etap 5: segmentacja poprawiona")

            self.statusBar().showMessage(

                f"Segmentacja poprawiona. Korzeń = {black_pixels} czarnych pikseli. Teraz kliknij: Analizuj segmentację."

            )


        except Exception as exc:

            QMessageBox.critical(self, "Błąd korekty segmentacji", str(exc))


    def calibrate_scale(self) -> None:

        document = self.active_document()

        if document is None:

            QMessageBox.information(self, "Brak obrazu", "Najpierw otwórz i wybierz okno z obrazem.")

            return


        dialog = ScaleCalibrationDialog(document.current_analysis_image(), parent=self)

        if dialog.exec() != QDialog.DialogCode.Accepted:

            return


        pixel_size = dialog.pixel_size_mm()

        if pixel_size <= 0:

            QMessageBox.information(

                self,

                "Kalibracja niepełna",

                "Kliknij dwa punkty i podaj rzeczywistą odległość przed zatwierdzeniem.",

            )

            return


        self.settings_panel.set_pixel_size_from_calibration(pixel_size)

        self.scale_label.setText(self.settings_panel.current_dpi_info().label_text())

        self.stage_label.setText("Etap 2: skala ustawiona")

        self.statusBar().showMessage(f"Skala z kalibracji punktowej ustawiona: {pixel_size:.6f} mm/piksel")


    def save_active_analysis_images(self) -> None:

        document = self.active_document()

        if document is None:

            QMessageBox.information(self, "Brak obrazu", "Najpierw otwórz i wybierz przeanalizowany obraz.")

            return


        if not document.has_analysis:

            QMessageBox.information(self, "Brak analizy", "Najpierw przeanalizuj aktywny obraz.")

            return


        output_dir = QFileDialog.getExistingDirectory(

            self,

            "Wybierz folder do zapisu masek, szkieletów i overlay",

            "",

        )

        if not output_dir:

            return


        try:

            paths = export_analysis_images(

                output_dir=output_dir,

                image_name=document.image_path.name,

                images=document.images,

            )

            self.statusBar().showMessage(f"Zapisano {len(paths)} obrazów analizy do folderu: {output_dir}")

        except Exception as exc:

            QMessageBox.critical(self, "Błąd eksportu obrazów", str(exc))


    def generate_report(self) -> None:

        if not self.summary_rows:

            QMessageBox.information(self, "Brak wyników", "Najpierw przeanalizuj co najmniej jeden obraz.")

            return


        path, _ = QFileDialog.getSaveFileName(

            self,

            "Utwórz raport PDF",

            "raport_bioimage.pdf",

            "Raport PDF (*.pdf);;Wszystkie pliki (*.*)",

        )

        if not path:

            return


        if not path.lower().endswith(".pdf"):

            path += ".pdf"


        document = self.active_document()

        active_images = document.images if document is not None and document.has_analysis else None


        try:

            generate_pdf_report(

                output_path=path,

                summary_df=self.current_summary_dataframe(),

                regions_df=self.current_regions_dataframe(),

                settings=self.settings_panel.config(),

                active_images=active_images,

            )

            self.statusBar().showMessage(f"Utworzono raport PDF: {path}")

        except Exception as exc:

            QMessageBox.critical(self, "Błąd raportu PDF", str(exc))


    def _refresh_results_table(self) -> None:

        self.results_panel.set_results(self.current_summary_dataframe(), self.current_regions_dataframe())


    def clear_results(self) -> None:

        self.summary_rows.clear()

        self.region_frames.clear()

        self.results_panel.set_results(pd.DataFrame(), pd.DataFrame())

        self.statusBar().showMessage("Wyniki wyczyszczone.")


    def export_results(self) -> None:

        if not self.summary_rows:

            QMessageBox.information(self, "Brak wyników", "Nie ma wyników do eksportu.")

            return


        path, selected_filter = QFileDialog.getSaveFileName(

            self,

            "Eksportuj wyniki analizy",

            "wyniki_bioimage.xlsx",

            "Skoroszyt Excel (*.xlsx);;Podsumowanie CSV (*.csv)",

        )


        if not path:

            return


        summary_df = self.current_summary_dataframe()

        regions_df = self.current_regions_dataframe()


        try:

            if path.lower().endswith(".csv") or "CSV" in selected_filter:

                if not path.lower().endswith(".csv"):

                    path += ".csv"

                summary_df.to_csv(path, index=False, encoding="utf-8-sig")

            else:

                if not path.lower().endswith(".xlsx"):

                    path += ".xlsx"

                with pd.ExcelWriter(path, engine="openpyxl") as writer:

                    summary_df.to_excel(writer, sheet_name="podsumowanie", index=False)

                    regions_df.to_excel(writer, sheet_name="regiony", index=False)


            self.statusBar().showMessage(f"Wyniki wyeksportowane: {path}")


        except Exception as exc:

            QMessageBox.critical(self, "Błąd eksportu", str(exc))

