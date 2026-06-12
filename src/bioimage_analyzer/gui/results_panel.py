from __future__ import annotations


from tempfile import TemporaryDirectory


import pandas as pd

from PySide6.QtGui import QPixmap

from PySide6.QtWidgets import (

    QDockWidget,

    QLabel,

    QScrollArea,

    QTabWidget,

    QTableView,

    QWidget,

    QVBoxLayout,

)


from bioimage_analyzer.core.charts import save_auto_charts

from bioimage_analyzer.gui.models import PandasTableModel


def _format_value_for_vertical_table(value) -> str:

    if pd.isna(value):

        return ""

    if isinstance(value, float):

        return f"{value:.6f}".rstrip("0").rstrip(".")

    return str(value)


def summary_to_vertical(summary: pd.DataFrame) -> pd.DataFrame:


    if summary is None or summary.empty:

        return pd.DataFrame(columns=["numer_wyniku", "nazwa_obrazu", "źródło_wyniku", "cecha", "wartość"])


    rows: list[dict[str, str | int]] = []


    for result_index, (_, source_row) in enumerate(summary.iterrows(), start=1):

        image_name = source_row.get("nazwa_obrazu", "")

        result_source = source_row.get("źródło_wyniku", "")


        for feature_name in summary.columns:

            if feature_name in {"nazwa_obrazu", "źródło_wyniku"}:

                continue


            rows.append(

                {

                    "numer_wyniku": result_index,

                    "nazwa_obrazu": image_name,

                    "źródło_wyniku": result_source,

                    "cecha": str(feature_name),

                    "wartość": _format_value_for_vertical_table(source_row.get(feature_name, "")),

                }

            )


    return pd.DataFrame(rows)


def regions_to_vertical(regions: pd.DataFrame) -> pd.DataFrame:


    if regions is None or regions.empty:

        return pd.DataFrame(columns=["nazwa_obrazu", "nazwa_regionu", "cecha", "wartość"])


    rows: list[dict[str, str | int]] = []


    for _, source_row in regions.iterrows():

        image_name = source_row.get("nazwa_obrazu", "")


        if "nazwa_regionu" in regions.columns:

            region_name = source_row.get("nazwa_regionu", "")

        else:

            old_region_id = source_row.get("id_regionu", "")

            region_name = f"Region {old_region_id}" if old_region_id != "" else ""


        for feature_name in regions.columns:

            if feature_name in {"nazwa_obrazu", "nazwa_regionu", "id_regionu"}:

                continue


            rows.append(

                {

                    "nazwa_obrazu": image_name,

                    "nazwa_regionu": region_name,

                    "cecha": str(feature_name),

                    "wartość": _format_value_for_vertical_table(source_row.get(feature_name, "")),

                }

            )


    return pd.DataFrame(rows)


class ResultsPanel(QDockWidget):

    def __init__(self, parent=None):

        super().__init__("Panel wyników laboratoryjnych — układ pionowy", parent)


        self.summary_model = PandasTableModel(pd.DataFrame())

        self.regions_model = PandasTableModel(pd.DataFrame())

        self._charts_tmpdir: TemporaryDirectory | None = None


        self.summary_view = QTableView()

        self.summary_view.setAlternatingRowColors(True)

        self.summary_view.setWordWrap(False)

        self.summary_view.setModel(self.summary_model)


        self.regions_view = QTableView()

        self.regions_view.setAlternatingRowColors(True)

        self.regions_view.setWordWrap(False)

        self.regions_view.setModel(self.regions_model)


        self.charts_widget = QWidget()

        self.charts_layout = QVBoxLayout(self.charts_widget)

        self.charts_layout.setContentsMargins(8, 8, 8, 8)

        self.charts_layout.setSpacing(14)


        self.charts_scroll = QScrollArea()

        self.charts_scroll.setWidgetResizable(True)

        self.charts_scroll.setWidget(self.charts_widget)


        tabs = QTabWidget()

        tabs.addTab(self.summary_view, "Podsumowanie pionowo")

        tabs.addTab(self.regions_view, "Regiony pionowo")

        tabs.addTab(self.charts_scroll, "Wykresy")


        root = QWidget()

        layout = QVBoxLayout(root)

        layout.setContentsMargins(4, 4, 4, 4)

        layout.addWidget(tabs)


        self.setWidget(root)


    def _clear_charts(self) -> None:

        while self.charts_layout.count():

            item = self.charts_layout.takeAt(0)

            widget = item.widget()

            if widget is not None:

                widget.deleteLater()


        if self._charts_tmpdir is not None:

            self._charts_tmpdir.cleanup()

            self._charts_tmpdir = None


    def _set_charts(self, summary: pd.DataFrame) -> None:

        self._clear_charts()


        if summary is None or summary.empty:

            label = QLabel("Brak danych do wygenerowania wykresów.")

            self.charts_layout.addWidget(label)

            self.charts_layout.addStretch(1)

            return


        self._charts_tmpdir = TemporaryDirectory()

        charts = save_auto_charts(self._charts_tmpdir.name, summary)


        if not charts:

            label = QLabel("Nie znaleziono odpowiednich kolumn liczbowych do wykresów.")

            self.charts_layout.addWidget(label)

            self.charts_layout.addStretch(1)

            return


        for title, path in charts:

            title_label = QLabel(title)

            title_label.setObjectName("chartTitleLabel")

            self.charts_layout.addWidget(title_label)


            chart_label = QLabel()

            chart_label.setObjectName("chartImageLabel")

            chart_label.setPixmap(QPixmap(str(path)))

            chart_label.setScaledContents(False)

            self.charts_layout.addWidget(chart_label)


        self.charts_layout.addStretch(1)


    def set_results(self, summary: pd.DataFrame, regions: pd.DataFrame) -> None:

        vertical_summary = summary_to_vertical(summary)

        vertical_regions = regions_to_vertical(regions)


        self.summary_model.set_dataframe(vertical_summary)

        self.regions_model.set_dataframe(vertical_regions)


        self.summary_view.resizeColumnsToContents()

        self.regions_view.resizeColumnsToContents()


        if vertical_summary.shape[1] >= 5:

            self.summary_view.setColumnWidth(3, 360)

            self.summary_view.setColumnWidth(4, 180)

        if vertical_regions.shape[1] >= 4:

            self.regions_view.setColumnWidth(2, 360)

            self.regions_view.setColumnWidth(3, 180)


        self._set_charts(summary)

