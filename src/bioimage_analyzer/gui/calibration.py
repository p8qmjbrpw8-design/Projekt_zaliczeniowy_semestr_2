from __future__ import annotations


from typing import Optional, Tuple


import cv2

import numpy as np

from PySide6.QtCore import QPoint, QRect, Qt

from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap

from PySide6.QtWidgets import (

    QDialog,

    QDialogButtonBox,

    QDoubleSpinBox,

    QFormLayout,

    QLabel,

    QVBoxLayout,

    QWidget,

)


def _image_to_qpixmap(image_bgr: np.ndarray) -> QPixmap:

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    contiguous = np.ascontiguousarray(rgb)

    h, w, c = contiguous.shape

    qimage = QImage(

        contiguous.data,

        w,

        h,

        c * w,

        QImage.Format_RGB888,

    ).copy()

    return QPixmap.fromImage(qimage)


class CalibrationCanvas(QWidget):

    def __init__(self, image_bgr: np.ndarray, parent=None):

        super().__init__(parent)

        self.image_bgr = image_bgr

        self.pixmap = _image_to_qpixmap(image_bgr)

        self.points: list[Tuple[int, int]] = []

        self.display_rect = QRect()

        self.setMinimumSize(700, 500)


    def clear_points(self) -> None:

        self.points.clear()

        self.update()


    def pixel_distance(self) -> float:

        if len(self.points) != 2:

            return 0.0

        p1, p2 = self.points

        return float(((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5)


    def _image_point_from_widget(self, pos: QPoint) -> Optional[Tuple[int, int]]:

        if self.display_rect.isNull() or not self.display_rect.contains(pos):

            return None


        x_ratio = (pos.x() - self.display_rect.x()) / self.display_rect.width()

        y_ratio = (pos.y() - self.display_rect.y()) / self.display_rect.height()


        h, w = self.image_bgr.shape[:2]

        x = int(round(x_ratio * (w - 1)))

        y = int(round(y_ratio * (h - 1)))


        return max(0, min(w - 1, x)), max(0, min(h - 1, y))


    def _widget_point_from_image(self, point: Tuple[int, int]) -> QPoint:

        x, y = point

        h, w = self.image_bgr.shape[:2]

        wx = self.display_rect.x() + int((x / max(1, w - 1)) * self.display_rect.width())

        wy = self.display_rect.y() + int((y / max(1, h - 1)) * self.display_rect.height())

        return QPoint(wx, wy)


    def mousePressEvent(self, event):

        if event.button() == Qt.LeftButton:

            point = self._image_point_from_widget(event.position().toPoint())

            if point is not None:

                if len(self.points) >= 2:

                    self.points.clear()

                self.points.append(point)

                self.update()

                self.parent().update_distance_label()


    def paintEvent(self, event):

        painter = QPainter(self)

        painter.fillRect(self.rect(), QColor("#0B1120"))


        scaled = self.pixmap.scaled(

            self.size(),

            Qt.KeepAspectRatio,

            Qt.SmoothTransformation,

        )


        x = (self.width() - scaled.width()) // 2

        y = (self.height() - scaled.height()) // 2

        self.display_rect = QRect(x, y, scaled.width(), scaled.height())

        painter.drawPixmap(self.display_rect, scaled)


        painter.setPen(QPen(QColor(56, 189, 248), 2))

        painter.drawRect(self.display_rect)


        if self.points:

            painter.setPen(QPen(QColor(255, 255, 0), 3))

            widget_points = [self._widget_point_from_image(p) for p in self.points]

            for point in widget_points:

                painter.drawEllipse(point, 6, 6)

            if len(widget_points) == 2:

                painter.drawLine(widget_points[0], widget_points[1])


class ScaleCalibrationDialog(QDialog):

    def __init__(self, image_bgr: np.ndarray, parent=None):

        super().__init__(parent)

        self.setWindowTitle("Kalibracja skali")

        self.resize(1050, 740)


        self.canvas = CalibrationCanvas(image_bgr, self)


        self.real_length = QDoubleSpinBox()

        self.real_length.setRange(0.000001, 1000000.0)

        self.real_length.setDecimals(6)

        self.real_length.setValue(10.0)

        self.real_length.setSuffix(" mm")

        self.real_length.valueChanged.connect(self.update_distance_label)


        self.distance_label = QLabel("Kliknij dwa punkty o znanej odległości.")

        self.pixel_size_label = QLabel("Rozmiar piksela: -")


        form = QFormLayout()

        form.addRow("Rzeczywista odległość:", self.real_length)

        form.addRow("Zmierzona odległość:", self.distance_label)

        form.addRow("Obliczona skala:", self.pixel_size_label)


        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)

        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Zastosuj")

        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Anuluj")

        buttons.accepted.connect(self.accept)

        buttons.rejected.connect(self.reject)


        layout = QVBoxLayout(self)

        layout.addLayout(form)

        layout.addWidget(self.canvas, stretch=1)

        layout.addWidget(buttons)


    def update_distance_label(self, *args) -> None:

        distance = self.canvas.pixel_distance()

        if distance <= 0:

            self.distance_label.setText("Kliknij dwa punkty o znanej odległości.")

            self.pixel_size_label.setText("Rozmiar piksela: -")

            return


        pixel_size = self.real_length.value() / distance

        self.distance_label.setText(f"{distance:.3f} px")

        self.pixel_size_label.setText(f"{pixel_size:.6f} mm/piksel")


    def pixel_size_mm(self) -> float:

        distance = self.canvas.pixel_distance()

        if distance <= 0:

            return 0.0

        return float(self.real_length.value() / distance)

