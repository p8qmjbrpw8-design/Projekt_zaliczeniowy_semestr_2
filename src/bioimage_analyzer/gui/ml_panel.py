from __future__ import annotations


from pathlib import Path

from typing import Callable


import numpy as np

import pandas as pd

from PySide6.QtWidgets import (

    QComboBox,

    QDockWidget,

    QFileDialog,

    QFormLayout,

    QGroupBox,

    QLabel,

    QMessageBox,

    QPushButton,

    QTableView,

    QVBoxLayout,

    QWidget,

)


from bioimage_analyzer.core.ml import BioImageMLModel

from bioimage_analyzer.gui.models import PandasTableModel


class MLPanel(QDockWidget):

    def __init__(self, feature_provider: Callable[[], pd.DataFrame], parent=None):

        super().__init__("Uczenie maszynowe", parent)


        self.feature_provider = feature_provider

        self.training_data = pd.DataFrame()

        self.model = BioImageMLModel()

        self.prediction_model = PandasTableModel(pd.DataFrame())


        root = QWidget()

        layout = QVBoxLayout(root)


        data_group = QGroupBox("Dane treningowe")

        data_form = QFormLayout(data_group)


        self.load_training_button = QPushButton("Wczytaj CSV/XLSX")

        self.load_training_button.clicked.connect(self.load_training_data)


        self.target_combo = QComboBox()


        self.task_combo = QComboBox()

        self.task_combo.addItem("Klasyfikacja", "classification")

        self.task_combo.addItem("Regresja", "regression")


        data_form.addRow("Dane:", self.load_training_button)

        data_form.addRow("Kolumna docelowa:", self.target_combo)

        data_form.addRow("Typ zadania:", self.task_combo)


        model_group = QGroupBox("Model")

        model_layout = QVBoxLayout(model_group)


        self.train_button = QPushButton("Trenuj Random Forest")

        self.train_button.clicked.connect(self.train_model)


        self.predict_button = QPushButton("Predykcja dla aktualnych wyników")

        self.predict_button.clicked.connect(self.predict_current_results)


        self.save_model_button = QPushButton("Zapisz model")

        self.save_model_button.clicked.connect(self.save_model)


        self.load_model_button = QPushButton("Wczytaj model")

        self.load_model_button.clicked.connect(self.load_model)


        self.status_label = QLabel("Brak wytrenowanego modelu.")


        model_layout.addWidget(self.train_button)

        model_layout.addWidget(self.predict_button)

        model_layout.addWidget(self.save_model_button)

        model_layout.addWidget(self.load_model_button)

        model_layout.addWidget(self.status_label)


        self.prediction_view = QTableView()

        self.prediction_view.setAlternatingRowColors(True)

        self.prediction_view.setModel(self.prediction_model)


        layout.addWidget(data_group)

        layout.addWidget(model_group)

        layout.addWidget(QLabel("Predykcje:"))

        layout.addWidget(self.prediction_view, stretch=1)


        self.setWidget(root)


    def _read_table(self, path: str | Path) -> pd.DataFrame:

        path = Path(path)

        if path.suffix.lower() in {".xlsx", ".xls"}:

            return pd.read_excel(path)

        return pd.read_csv(path)


    def load_training_data(self) -> None:

        path, _ = QFileDialog.getOpenFileName(

            self,

            "Wczytaj oznaczone dane treningowe",

            "",

            "Tabele (*.csv *.xlsx *.xls);;Wszystkie pliki (*.*)",

        )

        if not path:

            return


        try:

            self.training_data = self._read_table(path)

            self.target_combo.clear()

            self.target_combo.addItems(self.training_data.columns.astype(str).tolist())

            self.status_label.setText(f"Wczytano: {Path(path).name}, liczba wierszy: {len(self.training_data)}")

        except Exception as exc:

            QMessageBox.critical(self, "Błąd danych ML", str(exc))


    def train_model(self) -> None:

        if self.training_data.empty:

            QMessageBox.information(self, "Brak danych treningowych", "Najpierw wczytaj oznaczony plik CSV/XLSX.")

            return


        target = self.target_combo.currentText()

        task_type = self.task_combo.currentData()


        try:

            report = self.model.train(

                self.training_data,

                target_column=target,

                task_type=task_type,

            )


            metric = report.validation_metric_value

            if np.isnan(metric):

                metric_text = "walidacja nie została obliczona, za mało wierszy"

            else:

                metric_name = "R2" if report.validation_metric_name == "R2" else "dokładność"

                metric_text = f"{metric_name}: {metric:.3f}"


            self.status_label.setText(

                f"Model wytrenowany. Wiersze: {report.row_count}. "

                f"Cechy: {len(report.feature_columns)}. {metric_text}."

            )


        except Exception as exc:

            QMessageBox.critical(self, "Błąd trenowania ML", str(exc))


    def predict_current_results(self) -> None:

        try:

            current = self.feature_provider()

            if current.empty:

                QMessageBox.information(self, "Brak cech", "Najpierw przeanalizuj co najmniej jeden obraz.")

                return


            predictions = self.model.predict(current)

            self.prediction_model.set_dataframe(predictions)

            self.prediction_view.resizeColumnsToContents()

            self.status_label.setText(f"Wykonano predykcję dla {len(predictions)} wierszy.")


        except Exception as exc:

            QMessageBox.critical(self, "Błąd predykcji ML", str(exc))


    def save_model(self) -> None:

        path, _ = QFileDialog.getSaveFileName(

            self,

            "Zapisz model ML",

            "model_bioimage.joblib",

            "Model Joblib (*.joblib);;Wszystkie pliki (*.*)",

        )

        if not path:

            return


        if not path.lower().endswith(".joblib"):

            path += ".joblib"


        try:

            self.model.save(path)

            self.status_label.setText(f"Model zapisany: {Path(path).name}")

        except Exception as exc:

            QMessageBox.critical(self, "Błąd zapisu ML", str(exc))


    def load_model(self) -> None:

        path, _ = QFileDialog.getOpenFileName(

            self,

            "Wczytaj model ML",

            "",

            "Model Joblib (*.joblib);;Wszystkie pliki (*.*)",

        )

        if not path:

            return


        try:

            self.model.load(path)

            self.status_label.setText(

                f"Wczytano model. Kolumna docelowa: {self.model.target_column}. "

                f"Liczba cech: {len(self.model.feature_columns)}."

            )

        except Exception as exc:

            QMessageBox.critical(self, "Błąd wczytywania ML", str(exc))

