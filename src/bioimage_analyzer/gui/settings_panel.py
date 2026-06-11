from __future__ import annotations


from PySide6.QtCore import Signal

from PySide6.QtWidgets import (

    QCheckBox,

    QComboBox,

    QDockWidget,

    QDoubleSpinBox,

    QFormLayout,

    QGroupBox,

    QLabel,

    QPushButton,

    QSpinBox,

    QVBoxLayout,

    QWidget,

)


from bioimage_analyzer.core.dpi import DPIInfo, dpi_to_pixel_size_mm, manual_pixel_size_info

from bioimage_analyzer.core.image_processing import PipelineConfig


class SettingsPanel(QDockWidget):

    analyze_requested = Signal()

    settings_changed = Signal()


    def __init__(self, parent=None):

        super().__init__("Panel ustawień analizy", parent)


        self.metadata_dpi_info = DPIInfo()

        self.current_scale_info = manual_pixel_size_info(1.0, source="wartość domyślna")


        root = QWidget()

        layout = QVBoxLayout(root)


        segmentation_group = QGroupBox("1. Parametry segmentacji")

        form = QFormLayout(segmentation_group)


        self.threshold_method = QComboBox()

        self.threshold_method.addItem("Rhizobox — jasne korzenie na ciemnym podłożu", "rhizobox")

        self.threshold_method.addItem("Otsu", "otsu")

        self.threshold_method.addItem("Adaptacyjna", "adaptive")

        self.threshold_method.addItem("Ręczna", "manual")


        self.manual_threshold = QSpinBox()

        self.manual_threshold.setRange(0, 255)

        self.manual_threshold.setValue(120)


        self.adaptive_block_size = QSpinBox()

        self.adaptive_block_size.setRange(3, 501)

        self.adaptive_block_size.setSingleStep(2)

        self.adaptive_block_size.setValue(51)


        self.adaptive_c = QSpinBox()

        self.adaptive_c.setRange(-50, 50)

        self.adaptive_c.setValue(5)


        self.invert = QCheckBox("Ciemny korzeń na jasnym tle")

        self.invert.setChecked(True)


        form.addRow("Profil segmentacji:", self.threshold_method)

        form.addRow("Próg ręczny:", self.manual_threshold)

        form.addRow("Blok adaptacyjny:", self.adaptive_block_size)

        form.addRow("Stała C:", self.adaptive_c)

        form.addRow("Odwrócenie maski:", self.invert)


        root_group = QGroupBox("2. Segmentacja korzenia i ochrona przed tłem")

        root_form = QFormLayout(root_group)


        self.root_segmentation_mode = QCheckBox("Włącz tryb segmentacji korzenia")

        self.root_segmentation_mode.setChecked(True)


        self.auto_fix_background_mask = QCheckBox("Automatycznie odwróć maskę, gdy zaznacza tło")

        self.auto_fix_background_mask.setChecked(True)


        self.max_foreground_percent = QSpinBox()

        self.max_foreground_percent.setRange(5, 95)

        self.max_foreground_percent.setValue(35)


        self.remove_background_components = QCheckBox("Usuń duże komponenty tła dotykające krawędzi")

        self.remove_background_components.setChecked(True)


        self.background_component_percent = QSpinBox()

        self.background_component_percent.setRange(5, 95)

        self.background_component_percent.setValue(25)


        self.background_edge_count = QSpinBox()

        self.background_edge_count.setRange(1, 4)

        self.background_edge_count.setValue(2)


        self.fill_small_holes = QCheckBox("Wypełniaj małe dziury w masce korzenia")

        self.fill_small_holes.setChecked(True)


        self.max_hole_area = QSpinBox()

        self.max_hole_area.setRange(0, 100000)

        self.max_hole_area.setValue(200)


        root_form.addRow(self.root_segmentation_mode)

        root_form.addRow(self.auto_fix_background_mask)

        root_form.addRow("Maks. udział maski przed korektą [%]:", self.max_foreground_percent)

        root_form.addRow(self.remove_background_components)

        root_form.addRow("Duży komponent tła od [% obrazu]:", self.background_component_percent)

        root_form.addRow("Liczba dotkniętych krawędzi:", self.background_edge_count)

        root_form.addRow(self.fill_small_holes)

        root_form.addRow("Maks. powierzchnia dziury [px]:", self.max_hole_area)


        cleanup_group = QGroupBox("3. Filtracja i morfologia")

        cleanup_form = QFormLayout(cleanup_group)


        self.gaussian_kernel = QSpinBox()

        self.gaussian_kernel.setRange(0, 51)

        self.gaussian_kernel.setSingleStep(2)

        self.gaussian_kernel.setValue(3)


        self.min_object_area = QSpinBox()

        self.min_object_area.setRange(0, 100000)

        self.min_object_area.setValue(25)


        self.opening_size = QSpinBox()

        self.opening_size.setRange(0, 20)

        self.opening_size.setValue(1)


        self.closing_size = QSpinBox()

        self.closing_size.setRange(0, 20)

        self.closing_size.setValue(1)


        cleanup_form.addRow("Filtr Gaussa:", self.gaussian_kernel)

        cleanup_form.addRow("Minimalna powierzchnia obiektu:", self.min_object_area)

        cleanup_form.addRow("Promień otwarcia:", self.opening_size)

        cleanup_form.addRow("Promień domknięcia:", self.closing_size)


        measurement_group = QGroupBox("4. Kalibracja jednostek rzeczywistych")

        measurement_form = QFormLayout(measurement_group)


        self.pixel_size_mm = QDoubleSpinBox()

        self.pixel_size_mm.setRange(0.000001, 1000.0)

        self.pixel_size_mm.setDecimals(6)

        self.pixel_size_mm.setSingleStep(0.01)

        self.pixel_size_mm.setValue(1.0)


        self.dpi_x = QDoubleSpinBox()

        self.dpi_x.setRange(1.0, 50000.0)

        self.dpi_x.setDecimals(3)

        self.dpi_x.setSingleStep(10.0)

        self.dpi_x.setValue(300.0)


        self.dpi_y = QDoubleSpinBox()

        self.dpi_y.setRange(1.0, 50000.0)

        self.dpi_y.setDecimals(3)

        self.dpi_y.setSingleStep(10.0)

        self.dpi_y.setValue(300.0)


        self.same_dpi_xy = QCheckBox("DPI X = DPI Y")

        self.same_dpi_xy.setChecked(True)


        self.apply_manual_dpi_button = QPushButton("Zastosuj DPI wpisane ręcznie")

        self.apply_manual_dpi_button.clicked.connect(self.apply_manual_dpi)


        self.load_metadata_dpi_button = QPushButton("Wstaw DPI z metadanych obrazu")

        self.load_metadata_dpi_button.clicked.connect(self.insert_metadata_dpi_to_fields)


        self.metadata_dpi_label = QLabel("DPI z metadanych: brak obrazu.")

        self.metadata_dpi_label.setWordWrap(True)


        self.current_scale_label = QLabel("Aktualna skala: 1,000000 mm/piksel; źródło: wartość domyślna.")

        self.current_scale_label.setWordWrap(True)


        self.dpi_x.valueChanged.connect(self._sync_dpi_y_if_needed)

        self.same_dpi_xy.stateChanged.connect(self._sync_dpi_y_if_needed)


        measurement_form.addRow("Rozmiar piksela [mm/piksel]:", self.pixel_size_mm)

        measurement_form.addRow("DPI X:", self.dpi_x)

        measurement_form.addRow("DPI Y:", self.dpi_y)

        measurement_form.addRow(self.same_dpi_xy)

        measurement_form.addRow(self.apply_manual_dpi_button)

        measurement_form.addRow(self.load_metadata_dpi_button)

        measurement_form.addRow("Metadane:", self.metadata_dpi_label)

        measurement_form.addRow("Używana skala:", self.current_scale_label)


        self.analyze_button = QPushButton("Analizuj segmentację")

        self.analyze_button.clicked.connect(self.analyze_requested.emit)


        layout.addWidget(segmentation_group)

        layout.addWidget(root_group)

        layout.addWidget(cleanup_group)

        layout.addWidget(measurement_group)

        layout.addWidget(self.analyze_button)

        layout.addStretch(1)


        self.setWidget(root)


        for widget in [

            self.threshold_method,

            self.manual_threshold,

            self.adaptive_block_size,

            self.adaptive_c,

            self.gaussian_kernel,

            self.min_object_area,

            self.opening_size,

            self.closing_size,

            self.invert,

            self.root_segmentation_mode,

            self.auto_fix_background_mask,

            self.max_foreground_percent,

            self.remove_background_components,

            self.background_component_percent,

            self.background_edge_count,

            self.fill_small_holes,

            self.max_hole_area,

            self.pixel_size_mm,

        ]:

            if hasattr(widget, "valueChanged"):

                widget.valueChanged.connect(self._emit_settings_changed)

            elif hasattr(widget, "currentIndexChanged"):

                widget.currentIndexChanged.connect(self._emit_settings_changed)

            elif hasattr(widget, "stateChanged"):

                widget.stateChanged.connect(self._emit_settings_changed)


        self.pixel_size_mm.valueChanged.connect(self._pixel_size_changed_manually)


    def _emit_settings_changed(self, *args) -> None:


        self.settings_changed.emit()


    def _sync_dpi_y_if_needed(self, *args) -> None:

        if self.same_dpi_xy.isChecked():

            self.dpi_y.blockSignals(True)

            self.dpi_y.setValue(self.dpi_x.value())

            self.dpi_y.blockSignals(False)


    def _set_pixel_size_without_marking_manual(self, value: float) -> None:

        self.pixel_size_mm.blockSignals(True)

        self.pixel_size_mm.setValue(float(value))

        self.pixel_size_mm.blockSignals(False)

        self.settings_changed.emit()


    def _pixel_size_changed_manually(self, *args) -> None:

        value = self.pixel_size_mm.value()

        self.current_scale_info = manual_pixel_size_info(value, source="rozmiar piksela wpisany ręcznie")

        self.current_scale_label.setText(self.current_scale_info.label_text())

        self.settings_changed.emit()


    def config(self) -> PipelineConfig:

        return PipelineConfig(

            threshold_method=self.threshold_method.currentData(),

            manual_threshold=self.manual_threshold.value(),

            adaptive_block_size=self.adaptive_block_size.value(),

            adaptive_c=self.adaptive_c.value(),

            gaussian_kernel=self.gaussian_kernel.value(),

            min_object_area=self.min_object_area.value(),

            opening_size=self.opening_size.value(),

            closing_size=self.closing_size.value(),

            invert=self.invert.isChecked(),

            pixel_size_mm=self.pixel_size_mm.value(),

            root_segmentation_mode=self.root_segmentation_mode.isChecked(),

            auto_fix_background_mask=self.auto_fix_background_mask.isChecked(),

            max_foreground_fraction=self.max_foreground_percent.value() / 100.0,

            remove_background_components=self.remove_background_components.isChecked(),

            background_component_area_fraction=self.background_component_percent.value() / 100.0,

            background_component_edge_count=self.background_edge_count.value(),

            fill_small_holes=self.fill_small_holes.isChecked(),

            max_hole_area=self.max_hole_area.value(),

        )


    def apply_dpi_info(self, dpi_info: DPIInfo) -> None:

        self.metadata_dpi_info = dpi_info

        self.metadata_dpi_label.setText(dpi_info.label_text())


        if dpi_info.dpi_x is not None and dpi_info.dpi_y is not None:

            self.dpi_x.blockSignals(True)

            self.dpi_y.blockSignals(True)

            self.dpi_x.setValue(float(dpi_info.dpi_x))

            self.dpi_y.setValue(float(dpi_info.dpi_y))

            self.dpi_x.blockSignals(False)

            self.dpi_y.blockSignals(False)


    def insert_metadata_dpi_to_fields(self) -> None:

        if self.metadata_dpi_info.dpi_x is None or self.metadata_dpi_info.dpi_y is None:

            self.metadata_dpi_label.setText("DPI z metadanych: brak wartości do wstawienia.")

            return


        self.dpi_x.setValue(float(self.metadata_dpi_info.dpi_x))

        self.dpi_y.setValue(float(self.metadata_dpi_info.dpi_y))


    def apply_manual_dpi(self) -> None:

        dpi_y = self.dpi_x.value() if self.same_dpi_xy.isChecked() else self.dpi_y.value()

        info = dpi_to_pixel_size_mm(self.dpi_x.value(), dpi_y, source="DPI wpisane ręcznie")

        self.current_scale_info = info


        if info.is_valid and info.pixel_size_mm is not None:

            self._set_pixel_size_without_marking_manual(info.pixel_size_mm)


        self.current_scale_label.setText(info.label_text())


    def set_pixel_size_from_calibration(self, value: float) -> None:

        info = manual_pixel_size_info(value, source="kalibracja ręczna dwoma punktami")

        self.current_scale_info = info


        if info.is_valid and info.pixel_size_mm is not None:

            self._set_pixel_size_without_marking_manual(info.pixel_size_mm)


        self.current_scale_label.setText(info.label_text())


    def current_dpi_info(self) -> DPIInfo:

        return self.current_scale_info

