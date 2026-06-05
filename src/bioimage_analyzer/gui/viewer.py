from __future__ import annotations


from typing import Optional, Tuple


import cv2

import numpy as np

from PySide6.QtCore import QRectF, Qt, Signal

from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap

from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsRectItem, QGraphicsScene, QGraphicsView


def array_to_qpixmap(image: np.ndarray) -> QPixmap:

    if image.ndim == 2:

        contiguous = np.ascontiguousarray(image)

        height, width = contiguous.shape

        qimage = QImage(

            contiguous.data,

            width,

            height,

            contiguous.strides[0],

            QImage.Format_Grayscale8,

        ).copy()

        return QPixmap.fromImage(qimage)


    if image.ndim == 3 and image.shape[2] == 3:

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        contiguous = np.ascontiguousarray(rgb)

        height, width, channels = contiguous.shape

        qimage = QImage(

            contiguous.data,

            width,

            height,

            channels * width,

            QImage.Format_RGB888,

        ).copy()

        return QPixmap.fromImage(qimage)


    raise ValueError("Unsupported image format for Qt display.")


class ImageGraphicsView(QGraphicsView):

    roi_changed = Signal(object)


    def __init__(self, parent=None):

        super().__init__(parent)


        self._scene = QGraphicsScene(self)

        self.setScene(self._scene)


        self._pixmap_item: Optional[QGraphicsPixmapItem] = None

        self._roi_item: Optional[QGraphicsRectItem] = None


        self._drawing_roi = False

        self._panning = False

        self._roi_start = None

        self._last_pan_pos = None

        self._zoom = 1.0


        self.setRenderHint(QPainter.Antialiasing, True)

        self.setRenderHint(QPainter.SmoothPixmapTransform, True)

        self.setDragMode(QGraphicsView.NoDrag)

        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)

        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)

        self.setMouseTracking(True)

        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)


    def set_image(self, image: np.ndarray) -> None:

        pixmap = array_to_qpixmap(image)


        self._scene.clear()

        self._pixmap_item = self._scene.addPixmap(pixmap)

        self._pixmap_item.setZValue(0)


        self._roi_item = None

        self._zoom = 1.0

        self.resetTransform()


        self._scene.setSceneRect(QRectF(pixmap.rect()))

        self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)


    def clear_roi(self) -> None:

        if self._roi_item is not None:

            self._scene.removeItem(self._roi_item)

            self._roi_item = None

            self.roi_changed.emit(None)


    def reset_view(self) -> None:

        if self._pixmap_item is not None:

            self.resetTransform()

            self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)

            self._zoom = 1.0


    def get_roi_rect_pixels(self) -> Optional[Tuple[int, int, int, int]]:

        if self._roi_item is None or self._pixmap_item is None:

            return None


        rect = self._roi_item.rect().normalized()

        scene_rect = self._scene.sceneRect()

        rect = rect.intersected(scene_rect)


        if rect.width() < 2 or rect.height() < 2:

            return None


        return (

            int(round(rect.x())),

            int(round(rect.y())),

            int(round(rect.width())),

            int(round(rect.height())),

        )


    def wheelEvent(self, event):

        if self._pixmap_item is None:

            return super().wheelEvent(event)


        zoom_in = event.angleDelta().y() > 0

        factor = 1.25 if zoom_in else 0.8

        self._zoom *= factor

        self.scale(factor, factor)


    def mousePressEvent(self, event):

        if self._pixmap_item is None:

            return super().mousePressEvent(event)


        if event.button() == Qt.LeftButton:

            self._drawing_roi = True

            self._roi_start = self.mapToScene(event.position().toPoint())


            if self._roi_item is None:

                pen = QPen(QColor(56, 189, 248), 2, Qt.SolidLine)

                brush = QBrush(QColor(56, 189, 248, 35))

                self._roi_item = QGraphicsRectItem()

                self._roi_item.setPen(pen)

                self._roi_item.setBrush(brush)

                self._roi_item.setZValue(10)

                self._scene.addItem(self._roi_item)


            self._roi_item.setRect(QRectF(self._roi_start, self._roi_start))

            return


        if event.button() in (Qt.MiddleButton, Qt.RightButton):

            self._panning = True

            self._last_pan_pos = event.position().toPoint()

            self.setCursor(Qt.ClosedHandCursor)

            return


        super().mousePressEvent(event)


    def mouseMoveEvent(self, event):

        if self._drawing_roi and self._roi_start is not None and self._roi_item is not None:

            current = self.mapToScene(event.position().toPoint())

            rect = QRectF(self._roi_start, current).normalized()

            rect = rect.intersected(self._scene.sceneRect())

            self._roi_item.setRect(rect)

            self.roi_changed.emit(self.get_roi_rect_pixels())

            return


        if self._panning and self._last_pan_pos is not None:

            current = event.position().toPoint()

            delta = current - self._last_pan_pos

            self._last_pan_pos = current


            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())

            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())

            return


        super().mouseMoveEvent(event)


    def mouseReleaseEvent(self, event):

        if event.button() == Qt.LeftButton and self._drawing_roi:

            self._drawing_roi = False

            self._roi_start = None

            self.roi_changed.emit(self.get_roi_rect_pixels())

            return


        if event.button() in (Qt.MiddleButton, Qt.RightButton) and self._panning:

            self._panning = False

            self._last_pan_pos = None

            self.setCursor(Qt.ArrowCursor)

            return


        super().mouseReleaseEvent(event)


    def keyPressEvent(self, event):

        if event.key() == Qt.Key_Escape:

            self.clear_roi()

            return

        if event.key() == Qt.Key_0:

            self.reset_view()

            return

        super().keyPressEvent(event)

