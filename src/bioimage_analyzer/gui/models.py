from __future__ import annotations


import pandas as pd

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt


class PandasTableModel(QAbstractTableModel):

    def __init__(self, dataframe: pd.DataFrame | None = None):

        super().__init__()

        self._df = dataframe if dataframe is not None else pd.DataFrame()


    def set_dataframe(self, dataframe: pd.DataFrame) -> None:

        self.beginResetModel()

        self._df = dataframe.copy()

        self.endResetModel()


    def dataframe(self) -> pd.DataFrame:

        return self._df.copy()


    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:

        if parent.isValid():

            return 0

        return len(self._df.index)


    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:

        if parent.isValid():

            return 0

        return len(self._df.columns)


    def data(self, index: QModelIndex, role: int = Qt.DisplayRole):

        if not index.isValid():

            return None


        if role in (Qt.DisplayRole, Qt.EditRole):

            value = self._df.iloc[index.row(), index.column()]

            if pd.isna(value):

                return ""

            if isinstance(value, float):

                return f"{value:.4f}"

            return str(value)


        return None


    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.DisplayRole):

        if role != Qt.DisplayRole:

            return None


        if orientation == Qt.Horizontal:

            if 0 <= section < len(self._df.columns):

                return str(self._df.columns[section])

            return ""


        return str(section + 1)

