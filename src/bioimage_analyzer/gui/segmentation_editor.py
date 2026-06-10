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


def _mask_to_qpixmap(mask: np.ndarray) -> QPixmap:


    mask_bool = mask.astype(bool)

    image = np.full(mask_bool.shape, 255, dtype=np.uint8)

    image[mask_bool] = 0


    contiguous = np.ascontiguousarray(image)

    h, w = contiguous.shape

    qimage = QImage(

        contiguous.data,

        w,

        h,

        w,

        QImage.Format_Grayscale8,

    ).copy()

    return QPixmap.fromImage(qimage)


class SegmentationCanvas(QWidget):

    def __init__(self, mask: np.ndarray, parent=None):

        super().__init__(parent)

        self.mask = (mask > 0).astype(np.uint8)

        self.mode: Literal["black", "white"] = "black"

        self.brush_size = 10

        self._pixmap = _mask_to_qpixmap(self.mask)

        self._display_rect = QRect()

        self._is_drawing = False

        self.setMinimumSize(760, 540)

        self.setMouseTracking(True)


    def set_mode(self, mode: Literal["black", "white"]) -> None:

        self.mode = mode


    def set_brush_size(self, value: int) -> None:

        self.brush_size = max(1, int(value))

        self.update()


    def _refresh_pixmap(self) -> None:

        self._pixmap = _mask_to_qpixmap(self.mask)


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

        value = 1 if self.mode == "black" else 0

        cv2.circle(self.mask, (x, y), int(self.brush_size), value, thickness=-1)

        self._refresh_pixmap()

        self.update()


    def paintEvent(self, event):

        painter = QPainter(self)

        painter.fillRect(self.rect(), QColor("#111827"))


        scaled = self._pixmap.scaled(

            self.size(),

            Qt.KeepAspectRatio,

            Qt.SmoothTransformation,

        )


        x = (self.width() - scaled.width()) // 2

        y = (self.height() - scaled.height()) // 2

        self._display_rect = QRect(x, y, scaled.width(), scaled.height())

        painter.drawPixmap(self._display_rect, scaled)


        painter.setPen(QPen(QColor(56, 189, 248), 2))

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


class SegmentationEditorDialog(QDialog):

    def __init__(self, mask: np.ndarray, parent=None):

        super().__init__(parent)

        self.setWindowTitle("Popraw segmentację — czarny korzeń, białe tło")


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

        self.setObjectName("segmentationEditorDialog")

        self.resize(1120, 780)


        self.canvas = SegmentationCanvas(mask)

        self.canvas.setObjectName("segmentationCanvas")


        self.black_button = QRadioButton("Czarny pędzel — dodaj korzeń")

        self.black_button.setObjectName("segmentationRadio")

        self.black_button.setChecked(True)


        self.white_button = QRadioButton("Biały pędzel — usuń z korzenia / przywróć tło")

        self.white_button.setObjectName("segmentationRadio")


        group = QButtonGroup(self)

        group.addButton(self.black_button)

        group.addButton(self.white_button)


        self.black_button.toggled.connect(lambda checked: checked and self.canvas.set_mode("black"))

        self.white_button.toggled.connect(lambda checked: checked and self.canvas.set_mode("white"))


        self.brush_slider = QSlider(Qt.Horizontal)

        self.brush_slider.setObjectName("segmentationBrushSlider")

        self.brush_slider.setRange(1, 100)

        self.brush_slider.setValue(10)

        self.brush_slider.valueChanged.connect(self.canvas.set_brush_size)


        self.brush_label = QLabel("Pędzel: 10 px")
        self.brush_label.setStyleSheet("color: #102A43; font-weight: 800; background: #F4F8FB;")

        self.brush_label.setObjectName("segmentationBrushLabel")

        self.brush_slider.valueChanged.connect(lambda v: self.brush_label.setText(f"Pędzel: {v} px"))


        self.clear_button = QPushButton("Wyczyść korzeń")

        self.clear_button.setObjectName("segmentationDangerButton")

        self.clear_button.clicked.connect(self._clear_root)


        self.fill_button = QPushButton("Wypełnij wszystko jako korzeń")

        self.fill_button.setObjectName("segmentationActionButton")

        self.fill_button.clicked.connect(self._fill_root)


        controls = QHBoxLayout()

        controls.addWidget(self.black_button)

        controls.addWidget(self.white_button)

        controls.addSpacing(20)

        controls.addWidget(self.brush_label)

        controls.addWidget(self.brush_slider, stretch=1)

        controls.addWidget(self.clear_button)

        controls.addWidget(self.fill_button)


        info = QLabel(

            "Edytujesz segmentację przed analizą: czarne piksele będą liczone jako korzeń, białe jako tło."

        )

        info.setObjectName("segmentationInfoLabel")

        info.setWordWrap(True)
        info.setStyleSheet("color: #102A43; font-weight: 700; background: #F4F8FB; padding: 6px;")


        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)

        buttons.setObjectName("segmentationDialogButtons")

        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Zastosuj segmentację")

        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Anuluj")

        buttons.button(QDialogButtonBox.StandardButton.Ok).setObjectName("segmentationApplyButton")

        buttons.button(QDialogButtonBox.StandardButton.Cancel).setObjectName("segmentationCancelButton")

        buttons.accepted.connect(self.accept)

        buttons.rejected.connect(self.reject)


        layout = QVBoxLayout(self)

        layout.addWidget(info)

        layout.addLayout(controls)

        layout.addWidget(self.canvas, stretch=1)

        layout.addWidget(buttons)


    def _clear_root(self) -> None:

        self.canvas.mask[:, :] = 0

        self.canvas._refresh_pixmap()

        self.canvas.update()


    def _fill_root(self) -> None:

        self.canvas.mask[:, :] = 1

        self.canvas._refresh_pixmap()

        self.canvas.update()


    def edited_mask(self) -> np.ndarray:

        return self.canvas.mask.copy()

