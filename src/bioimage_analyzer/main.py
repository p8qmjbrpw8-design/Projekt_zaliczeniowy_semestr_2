import sys

import traceback

import warnings


from PySide6.QtWidgets import QApplication, QMessageBox


from bioimage_analyzer.gui.main_window import MainWindow

from bioimage_analyzer.gui.styles import APP_STYLESHEET


def _show_unhandled_exception(exc_type, exc_value, exc_traceback) -> None:


    details = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))

    try:

        QMessageBox.critical(

            None,

            "Błąd aplikacji",

            "Wystąpił nieobsłużony błąd, ale aplikacja przechwyciła wyjątek.\n\n"

            f"{exc_value}\n\n"

            "Szczegóły techniczne zapisano w konsoli.",

        )

    except Exception:

        pass

    print(details)


def main() -> int:

    warnings.filterwarnings("ignore", category=FutureWarning)

    warnings.filterwarnings("ignore", category=DeprecationWarning)


    sys.excepthook = _show_unhandled_exception


    app = QApplication(sys.argv)

    app.setApplicationName("Analiza obrazów korzeniowych")

    app.setOrganizationName("BioImage Lab")


    try:

        app.setStyleSheet(APP_STYLESHEET)

    except Exception as exc:

        print(f"Nie udało się zastosować stylu aplikacji: {exc}")


    window = MainWindow()

    window.resize(1500, 950)

    window.show()


    return app.exec()

