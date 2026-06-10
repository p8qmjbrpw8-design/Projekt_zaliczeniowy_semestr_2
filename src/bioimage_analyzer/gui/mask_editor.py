from __future__ import annotations


from typing import Literal, Optional, Tuple


import cv2

import numpy as np

from PySide6.QtCore import QPoint, QRect, Qt

from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap

from PySide6.QtWidgets import (

    QButtonGroup,

    QDialog,

    QDialogButtonBox,

    QHBoxLayout,

    QLabel,

    QPushButton,

    QRadioButton,

    QSlider,

    QVBoxLayout,

    QWidget,

)


def _bgr_to_qpixmap(image_bgr: np.ndarray, mask: np.ndarray) -> QPixmap:

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    mask_bool = mask.astype(bool)


    blended = rgb.copy()

    blended[mask_bool] = blended[mask_bool] * 0.55 + np.array([255, 0, 0], dtype=np.float32) * 0.45

    blended = np.clip(blended, 0, 255).astype(np.uint8)


    contiguous = np.ascontiguousarray(blended)

    h, w, c = contiguous.shape

    qimage = QImage(

        contiguous.data,

        w,

        h,

        c * w,

        QImage.Format_RGB888,

    ).copy()

    return QPixmap.fromImage(qimage)


class MaskCanvas(QWidget):

    def __init__(self, image_bgr: np.ndarray, mask: np.ndarray, parent=None):

        super().__init__(parent)

        self.image_bgr = image_bgr

        self.mask = mask.astype(np.uint8).copy()

        self.mode: Literal["paint", "erase"] = "paint"

        self.brush_size = 12

        self._pixmap = _bgr_to_qpixmap(self.image_bgr, self.mask)

        self._display_rect = QRect()

        self._is_drawing = False

        self.setMinimumSize(700, 500)

        self.setMouseTracking(True)


    def set_mode(self, mode: Literal["paint", "erase"]) -> None:

        self.mode = mode


    def set_brush_size(self, value: int) -> None:

        self.brush_size = max(1, int(value))

        self.update()


    def _refresh_pixmap(self) -> None:

        self._pixmap = _bgr_to_qpixmap(self.image_bgr, self.mask)


    def _image_point_from_widget(self, pos: QPoint) -> Optional[Tuple[int, int]]:

        if self._display_rect.isNull() or not self._display_rect.contains(pos):

            return None


        x_ratio = (pos.x() - self._display_rect.x()) / self._display_rect.width()

        y_ratio = (pos.y() - self._display_rect.y()) / self._display_rect.height()


        height, width = self.mask.shape

        x = int(round(x_ratio * (width - 1)))

        y = int(round(y_ratio * (height - 1)))


        return max(0, min(width - 1, x)), max(0, min(height - 1, y))


    def _apply_brush(self, pos: QPoint) -> None:

        point = self._image_point_from_widget(pos)

        if point is None:

            return


        x, y = point

        value = 1 if self.mode == "paint" else 0

        cv2.circle(self.mask, (x, y), int(self.brush_size), value, thickness=-1)

        self._refresh_pixmap()

        self.update()


    def paintEvent(self, event):

        painter = QPainter(self)

        painter.fillRect(self.rect(), QColor("#0B1120"))


        scaled = self._pixmap.scaled(

            self.size(),

            Qt.KeepAspectRatio,

            Qt.SmoothTransformation,

        )


        x = (self.width() - scaled.width()) // 2

        y = (self.height() - scaled.height()) // 2

        self._display_rect = QRect(x, y, scaled.width(), scaled.height())

        painter.drawPixmap(self._display_rect, scaled)


        pen = QPen(QColor(56, 189, 248), 2)

        painter.setPen(pen)

        painter.drawRect(self._display_rect)


    def mousePressEvent(self, event):

        if event.button() == Qt.LeftButton:

            self._is_drawing = True

            self._apply_brush(event.position().toPoint())


    def mouseMoveEvent(self, event):

        if self._is_drawing:

            self._apply_brush(event.position().toPoint())


    def mouseReleaseEvent(self, event):

        if event.button() == Qt.LeftButton:

            self._is_drawing = False


class MaskEditorDialog(QDialog):

    def __init__(self, image_bgr: np.ndarray, mask: np.ndarray, parent=None):

        super().__init__(parent)

        self.setWindowTitle("Ręczna korekta maski")


        self.setStyleSheet("""
            QDialog {
                background: #F4F8FB;
                color: #102A43;
            }
            QLabel {
                color: #102A43;
                background: #F4F8FB;
                font-size: 12px;
                font-weight: 600;
            }
            QRadioButton {
                color: #102A43;
                background: #FFFFFF;
                border: 1px solid #C9DCE6;
                border-radius: 8px;
                padding: 8px 10px;
                spacing: 8px;
                font-weight: 600;
            }
            QRadioButton::indicator {
                width: 16px;
                height: 16px;
            }
            QSlider::groove:horizontal {
                border: 1px solid #C9DCE6;
                height: 8px;
                background: #E6EEF2;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #0F5E6E;
                border: 1px solid #0B4A57;
                width: 18px;
                margin: -6px 0;
                border-radius: 9px;
            }
            QPushButton {
                background: #FFFFFF;
                color: #102A43;
                border: 1px solid #BFD3DC;
                border-radius: 8px;
                padding: 8px 12px;
                font-weight: 700;
            }
            QPushButton:hover {
                background: #E7F4F7;
                border-color: #7DB5C6;
            }
            QPushButton:pressed {
                background: #D5ECF2;
            }
            QDialogButtonBox QPushButton {
                min-width: 160px;
                background: #0F5E6E;
                color: white;
                border: 1px solid #0B4A57;
            }
            QDialogButtonBox QPushButton:hover {
                background: #157388;
            }
            QDialogButtonBox QPushButton:pressed {
                background: #0B4A57;
            }
        """)

        self.resize(1100, 760)


        self.canvas = MaskCanvas(image_bgr=image_bgr, mask=mask)


        self.paint_button = QRadioButton("Dodaj do maski")

        self.paint_button.setChecked(True)


        self.erase_button = QRadioButton("Usuń z maski")


        group = QButtonGroup(self)

        group.addButton(self.paint_button)

        group.addButton(self.erase_button)


        self.paint_button.toggled.connect(lambda checked: checked and self.canvas.set_mode("paint"))

        self.erase_button.toggled.connect(lambda checked: checked and self.canvas.set_mode("erase"))


        self.brush_slider = QSlider(Qt.Horizontal)

        self.brush_slider.setRange(1, 80)

        self.brush_slider.setValue(12)

        self.brush_slider.valueChanged.connect(self.canvas.set_brush_size)


        self.brush_label = QLabel("Pędzel: 12 px")
        self.brush_label.setStyleSheet("color: #102A43; font-weight: 800; background: #F4F8FB;")

        self.brush_slider.valueChanged.connect(lambda v: self.brush_label.setText(f"Pędzel: {v} px"))


        self.clear_button = QPushButton("Wyczyść maskę")

        self.clear_button.clicked.connect(self._clear_mask)


        self.fill_button = QPushButton("Wypełnij całość")

        self.fill_button.clicked.connect(self._fill_mask)


        controls = QHBoxLayout()

        controls.addWidget(self.paint_button)

        controls.addWidget(self.erase_button)

        controls.addSpacing(20)

        controls.addWidget(self.brush_label)

        controls.addWidget(self.brush_slider, stretch=1)

        controls.addWidget(self.clear_button)

        controls.addWidget(self.fill_button)


        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)

        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Zastosuj")

        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Anuluj")

        buttons.accepted.connect(self.accept)

        buttons.rejected.connect(self.reject)


        layout = QVBoxLayout(self)

        layout.addLayout(controls)

        layout.addWidget(self.canvas, stretch=1)

        layout.addWidget(buttons)


    def _clear_mask(self) -> None:

        self.canvas.mask[:, :] = 0

        self.canvas._refresh_pixmap()

        self.canvas.update()


    def _fill_mask(self) -> None:

        self.canvas.mask[:, :] = 1

        self.canvas._refresh_pixmap()

        self.canvas.update()


    def edited_mask(self) -> np.ndarray:

        return self.canvas.mask.copy()

