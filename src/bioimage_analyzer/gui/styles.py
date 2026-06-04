APP_STYLESHEET = """


QMainWindow {
    background: #F3F8FA;
}

QMdiArea {
    background: #EAF2F5;
    border: 1px solid #C9DCE6;
}

QWidget {
    color: #102A43;
    font-size: 12px;
    font-family: "Segoe UI", "Arial", sans-serif;
}

QLabel {
    color: #102A43;
}

QMenuBar {
    background: #FFFFFF;
    color: #102A43;
    border-bottom: 1px solid #D7E7EF;
    padding: 3px 8px;
}

QMenuBar::item {
    padding: 6px 10px;
    border-radius: 6px;
}

QMenuBar::item:selected {
    background: #E6F8FB;
    color: #075A6A;
}

QMenu {
    background: #FFFFFF;
    color: #102A43;
    border: 1px solid #C9DCE6;
    border-radius: 8px;
    padding: 6px;
}

QMenu::item {
    padding: 7px 28px 7px 16px;
    border-radius: 6px;
}

QMenu::item:selected {
    background: #DDF3F7;
    color: #075A6A;
}


QToolBar {
    background: #FFFFFF;
    spacing: 5px;
    border: 0;
    border-bottom: 1px solid #C9DCE6;
    padding: 7px 8px;
}

QToolBar::separator {
    background: #C9DCE6;
    width: 1px;
    margin: 5px 6px;
}

QToolButton {
    background: #F8FBFD;
    color: #0F3142;
    border: 1px solid #B9D4DF;
    padding: 7px 10px;
    border-radius: 8px;
    font-weight: 600;
}

QToolButton:hover {
    background: #E6F8FB;
    border: 1px solid #3BAFC2;
    color: #075A6A;
}

QToolButton:pressed {
    background: #BDECF4;
}

QDockWidget {
    background: #F3F8FA;
    color: #102A43;
    border: 1px solid #C9DCE6;
    titlebar-close-icon: none;
    titlebar-normal-icon: none;
}

QDockWidget::title {
    background: #DDF3F7;
    color: #0F5E6E;
    padding: 8px 10px;
    border: 1px solid #B9D4DF;
    font-weight: 700;
}

QGroupBox {
    background: #FFFFFF;
    border: 1px solid #C9DCE6;
    border-radius: 10px;
    margin-top: 12px;
    padding: 10px 8px 8px 8px;
    font-weight: 700;
    color: #0F5E6E;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    top: 2px;
    padding: 2px 7px;
    background: #FFFFFF;
    color: #0F5E6E;
    border-radius: 6px;
}

QPushButton {
    background: #0F8EA3;
    color: #FFFFFF;
    border: 1px solid #08798C;
    padding: 7px 11px;
    border-radius: 8px;
    font-weight: 600;
}

QPushButton:hover {
    background: #0DA7BF;
}

QPushButton:pressed {
    background: #08798C;
}

QPushButton:disabled {
    background: #D6DEE6;
    color: #7B8794;
    border: 1px solid #C9DCE6;
}

QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background: #FFFFFF;
    color: #102A43;
    border: 1px solid #B9D4DF;
    padding: 5px;
    border-radius: 7px;
    min-height: 20px;
}

QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
    border: 1px solid #0F8EA3;
}

QCheckBox {
    spacing: 8px;
    color: #102A43;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid #9FBAC8;
    background: #FFFFFF;
}

QCheckBox::indicator:checked {
    background: #0F8EA3;
    border: 1px solid #08798C;
}

QTableView {
    background: #FFFFFF;
    alternate-background-color: #F4FAFC;
    color: #102A43;
    gridline-color: #D7E7EF;
    border: 1px solid #C9DCE6;
    border-radius: 9px;
    selection-background-color: #BDECF4;
    selection-color: #102A43;
}

QHeaderView::section {
    background: #E2F3F7;
    color: #0F5E6E;
    padding: 6px;
    border: 1px solid #C9DCE6;
    font-weight: 700;
}

QTabWidget::pane {
    border: 1px solid #C9DCE6;
    border-radius: 9px;
    background: #FFFFFF;
}

QTabBar::tab {
    background: #EAF4F8;
    color: #416476;
    padding: 7px 12px;
    border: 1px solid #C9DCE6;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    margin-right: 3px;
}

QTabBar::tab:selected {
    background: #FFFFFF;
    color: #0F5E6E;
    border-bottom: 1px solid #FFFFFF;
    font-weight: 700;
}

QGraphicsView {
    background: #FFFFFF;
    border: 1px solid #C9DCE6;
    border-radius: 10px;
}

QStatusBar {
    background: #FFFFFF;
    color: #416476;
    border-top: 1px solid #C9DCE6;
    padding: 4px;
}

QLabel#stageLabel {
    background: #E6F8FB;
    color: #075A6A;
    border: 1px solid #B9D4DF;
    border-radius: 7px;
    padding: 4px 9px;
    font-weight: 700;
}

QLabel#scaleLabel {
    background: #FFF9E6;
    color: #7A4D00;
    border: 1px solid #F2D27C;
    border-radius: 7px;
    padding: 4px 9px;
    font-weight: 700;
}



QDoubleSpinBox#mainDpiSpin {
    min-width: 105px;
    max-width: 130px;
    background: #FFFDF5;
    color: #102A43;
    border: 1px solid #F2D27C;
    border-radius: 8px;
    padding: 6px;
    font-weight: 700;
}

QPushButton#applyMainDpiButton {
    background: #F59E0B;
    border: 1px solid #D97706;
    color: #FFFFFF;
    padding: 7px 11px;
    border-radius: 8px;
    font-weight: 800;
}

QPushButton#applyMainDpiButton:hover {
    background: #FBBF24;
    color: #102A43;
}



QFrame#imageDocumentToolbar {
    background: #FFFFFF;
    color: #102A43;
    border: 1px solid #C9DCE6;
    border-radius: 10px;
}

QLabel#imageToolbarLabel {
    color: #0F5E6E;
    background: transparent;
    font-weight: 800;
    padding: 4px 2px;
}

QComboBox#imageViewCombo {
    background: #FFFFFF;
    color: #102A43;
    border: 1px solid #9FBAC8;
    border-radius: 8px;
    padding: 6px 8px;
    min-height: 24px;
    font-weight: 600;
}

QComboBox#imageViewCombo QAbstractItemView {
    background: #FFFFFF;
    color: #102A43;
    selection-background-color: #DDF3F7;
    selection-color: #075A6A;
    border: 1px solid #C9DCE6;
}

QPushButton#imageToolbarButton {
    background: #F8FBFD;
    color: #0F3142;
    border: 1px solid #9FBAC8;
    border-radius: 8px;
    padding: 7px 12px;
    font-weight: 800;
}

QPushButton#imageToolbarButton:hover {
    background: #E6F8FB;
    color: #075A6A;
    border: 1px solid #3BAFC2;
}

QPushButton#imageToolbarButton:pressed {
    background: #BDECF4;
    color: #063D47;
}



QLabel#chartTitleLabel {
    color: #0F5E6E;
    background: #DDF3F7;
    border: 1px solid #B9D4DF;
    border-radius: 8px;
    padding: 8px 10px;
    font-weight: 800;
}

QLabel#chartImageLabel {
    background: #FFFFFF;
    border: 1px solid #C9DCE6;
    border-radius: 10px;
    padding: 8px;
}



QDialog#segmentationEditorDialog {
    background: #F3F8FA;
    color: #102A43;
}

QDialog#segmentationEditorDialog QLabel {
    color: #102A43;
    background: transparent;
}

QLabel#segmentationInfoLabel {
    background: #FFFFFF;
    color: #102A43;
    border: 1px solid #B9D4DF;
    border-radius: 10px;
    padding: 10px 12px;
    font-weight: 700;
}

QRadioButton#segmentationRadio {
    background: #FFFFFF;
    color: #102A43;
    border: 1px solid #C9DCE6;
    border-radius: 8px;
    padding: 8px 10px;
    font-weight: 700;
}

QRadioButton#segmentationRadio::indicator {
    width: 16px;
    height: 16px;
    border-radius: 8px;
    border: 1px solid #0F8EA3;
    background: #FFFFFF;
}

QRadioButton#segmentationRadio::indicator:checked {
    background: #0F8EA3;
    border: 2px solid #075A6A;
}

QLabel#segmentationBrushLabel {
    background: #FFF9E6;
    color: #7A4D00;
    border: 1px solid #F2D27C;
    border-radius: 8px;
    padding: 8px 10px;
    font-weight: 800;
}

QSlider#segmentationBrushSlider::groove:horizontal {
    height: 8px;
    background: #D7E7EF;
    border-radius: 4px;
}

QSlider#segmentationBrushSlider::handle:horizontal {
    background: #0F8EA3;
    border: 1px solid #075A6A;
    width: 20px;
    margin: -7px 0;
    border-radius: 10px;
}

QPushButton#segmentationActionButton {
    background: #0F8EA3;
    color: #FFFFFF;
    border: 1px solid #08798C;
    border-radius: 8px;
    padding: 8px 12px;
    font-weight: 800;
}

QPushButton#segmentationDangerButton {
    background: #F97316;
    color: #FFFFFF;
    border: 1px solid #C2410C;
    border-radius: 8px;
    padding: 8px 12px;
    font-weight: 800;
}

QPushButton#segmentationApplyButton {
    background: #16A34A;
    color: #FFFFFF;
    border: 1px solid #15803D;
    border-radius: 8px;
    padding: 8px 12px;
    font-weight: 800;
}

QPushButton#segmentationCancelButton {
    background: #64748B;
    color: #FFFFFF;
    border: 1px solid #475569;
    border-radius: 8px;
    padding: 8px 12px;
    font-weight: 800;
}

QWidget#segmentationCanvas {
    background: #111827;
    border: 2px solid #38BDF8;
    border-radius: 10px;
}

"""

