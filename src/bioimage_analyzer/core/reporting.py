from __future__ import annotations


from dataclasses import asdict, is_dataclass

from datetime import datetime

from pathlib import Path

from tempfile import TemporaryDirectory

from typing import Dict


import cv2

import matplotlib.pyplot as plt

import numpy as np

import pandas as pd

from reportlab.lib import colors

from reportlab.lib.pagesizes import A4, landscape

from reportlab.lib.styles import getSampleStyleSheet

from reportlab.lib.units import cm

from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


from bioimage_analyzer.core.charts import save_auto_charts

from bioimage_analyzer.core.image_processing import write_image


KLUCZOWE_KOLUMNY_PODSUMOWANIA = [

    "nazwa_obrazu",

    "źródło_wyniku",

    "rozmiar_piksela_mm",

    "dpi_x",

    "dpi_y",

    "metoda_wyznaczenia_korzenia_głównego",

    "szyjka_korzeniowa_wiersz_px",

    "szyjka_korzeniowa_kolumna_px",

    "powierzchnia_obiektu_mm2",

    "całkowita_długość_korzeni_mm",

    "długość_szkieletu_mm",

    "długość_korzenia_głównego_mm",

    "udział_długości_korzenia_głównego_proc",

    "liczba_korzeni_bocznych",

    "łączna_długość_korzeni_bocznych_mm",

    "udział_długości_korzeni_bocznych_proc",

    "średnia_długość_korzenia_bocznego_mm",

    "stosunek_boczne_do_głównego",

    "średnica_korzenia_średnia_mm",

    "średnica_korzenia_głównego_średnia_mm",

    "średnica_korzeni_bocznych_średnia_mm",

    "objętość_korzeni_szacowana_mm3",

    "powierzchnia_boczna_korzeni_szacowana_mm2",

    "punkty_rozgałęzień",

    "punkty_końcowe",

    "liczba_kątów_rozgałęzień",

    "średni_kąt_rozgałęzień_stopnie",

    "głębokość_systemu_korzeniowego_mm",

    "szerokość_systemu_korzeniowego_mm",

    "stosunek_głębokość_szerokość",

    "krętość_korzenia_głównego",

    "kąt_korzenia_głównego_względem_pionu_stopnie",

    "asymetria_lewo_prawo",

]


NAZWY_USTAWIEŃ = {

    "threshold_method": "metoda_progowania",

    "manual_threshold": "próg_ręczny",

    "adaptive_block_size": "rozmiar_bloku_adaptacyjnego",

    "adaptive_c": "stała_C",

    "gaussian_kernel": "jądro_Gaussa",

    "min_object_area": "minimalna_powierzchnia_obiektu",

    "opening_size": "promień_otwarcia",

    "closing_size": "promień_domknięcia",

    "invert": "odwrócenie_maski",

    "pixel_size_mm": "rozmiar_piksela_mm",

}


def _settings_to_dict(settings) -> dict:

    if settings is None:

        return {}

    if is_dataclass(settings):

        data = asdict(settings)

    elif isinstance(settings, dict):

        data = dict(settings)

    else:

        data = {}

    return {NAZWY_USTAWIEŃ.get(k, k): v for k, v in data.items()}


def _format_value(value) -> str:

    if pd.isna(value):

        return ""

    if isinstance(value, float):

        return f"{value:.4f}"

    return str(value)


def _resize_image_for_report(image: np.ndarray, max_side: int = 1100) -> np.ndarray:


    if image is None:

        return image


    height, width = image.shape[:2]

    side = max(height, width)

    if side <= max_side:

        return image


    scale = max_side / float(side)

    new_width = max(1, int(width * scale))

    new_height = max(1, int(height * scale))

    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)


def _dataframe_to_table_data(df: pd.DataFrame, max_rows: int = 25, max_cols: int = 10) -> list[list[str]]:

    if df.empty:

        return [["Brak danych"]]


    visible = df.iloc[:max_rows, :max_cols].copy()

    data = [visible.columns.astype(str).tolist()]


    for _, row in visible.iterrows():

        data.append([_format_value(value) for value in row.tolist()])


    if len(df) > max_rows:

        data.append([f"... jeszcze {len(df) - max_rows} wierszy"] + [""] * (len(visible.columns) - 1))


    return data


def _make_table(data: list[list[str]], font_size: int = 7) -> Table:

    table = Table(data, repeatRows=1)

    table.setStyle(

        TableStyle(

            [

                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F2937")),

                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),

                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F9FAFB")),

                ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#111827")),

                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#D1D5DB")),

                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),

                ("FONTSIZE", (0, 0), (-1, -1), font_size),

                ("VALIGN", (0, 0), (-1, -1), "TOP"),

                ("LEFTPADDING", (0, 0), (-1, -1), 4),

                ("RIGHTPADDING", (0, 0), (-1, -1), 4),

            ]

        )

    )

    return table


def _summary_to_vertical_key_table(summary_df: pd.DataFrame, max_features: int = 32) -> list[list[str]]:

    if summary_df.empty:

        return [["Cecha", "Wartość"], ["Brak danych", ""]]


    selected_cols = [c for c in KLUCZOWE_KOLUMNY_PODSUMOWANIA if c in summary_df.columns]

    if not selected_cols:

        selected_cols = summary_df.columns.tolist()[:max_features]


    numeric = summary_df[selected_cols].apply(pd.to_numeric, errors="coerce")

    data = [["Cecha", "Średnia / wartość"]]


    for col in selected_cols[:max_features]:

        if col in numeric.columns and numeric[col].notna().any():

            value = numeric[col].mean()

        else:

            value = summary_df[col].iloc[0]

        data.append([str(col), _format_value(value)])


    return data


def _methodology_paragraphs(styles) -> list:

    return [

        Paragraph("Metodyka analizy", styles["Heading2"]),

        Paragraph(

            "Segmentacja profilu Rhizobox wykrywa jasne, cienkie struktury korzeni na ciemnym podłożu. "

            "Maska korzenia jest następnie skeletonizowana, a parametry geometryczne są liczone po przeliczeniu pikseli na jednostki rzeczywiste z DPI lub ręcznie ustawionej skali.",

            styles["Normal"],

        ),

        Spacer(1, 0.20 * cm),

        Paragraph(

            "Korzeń główny jest wyznaczany od automatycznie wykrytej szyjki korzeniowej do najgłębszego punktu końcowego szkieletu. "

            "Korzenie boczne są definiowane jako odgałęzienia szkieletu poza ścieżką korzenia głównego.",

            styles["Normal"],

        ),

        Spacer(1, 0.20 * cm),

        Paragraph(

            "Średnice są obliczane na podstawie transformacji odległości: średnica lokalna = 2 × odległość od szkieletu do brzegu maski. "

            "Objętość i powierzchnia boczna są wartościami szacunkowymi przy założeniu lokalnego cylindrycznego kształtu korzeni.",

            styles["Normal"],

        ),

        Spacer(1, 0.35 * cm),

    ]


def _save_metric_plot(path: Path, summary_df: pd.DataFrame) -> bool:

    if summary_df.empty:

        return False


    preferred = [

        "długość_szkieletu_mm",

        "długość_korzenia_głównego_mm",

        "łączna_długość_korzeni_bocznych_mm",

        "punkty_rozgałęzień",

        "średni_kąt_rozgałęzień_stopnie",

        "powierzchnia_obiektu_mm2",

    ]

    cols = [c for c in preferred if c in summary_df.columns]

    if not cols:

        return False


    values = summary_df[cols].apply(pd.to_numeric, errors="coerce").mean(numeric_only=True)

    values = values.dropna()


    if values.empty:

        return False


    plt.figure(figsize=(8, 4.5))

    values.plot(kind="bar")

    plt.ylabel("Średnia wartość")

    plt.title("Średnie wartości wybranych parametrów architektury korzeni")

    plt.xticks(rotation=35, ha="right")

    plt.tight_layout()

    plt.savefig(path, dpi=160)

    plt.close()


    return True


def generate_pdf_report(

    output_path: str | Path,

    summary_df: pd.DataFrame,

    regions_df: pd.DataFrame,

    settings=None,

    active_images: Dict[str, np.ndarray] | None = None,

) -> None:

    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)


    doc = SimpleDocTemplate(

        str(output_path),

        pagesize=landscape(A4),

        rightMargin=1.2 * cm,

        leftMargin=1.2 * cm,

        topMargin=1.0 * cm,

        bottomMargin=1.0 * cm,

    )


    styles = getSampleStyleSheet()

    story = []


    story.append(Paragraph("Analiza obrazów korzeniowych — raport naukowy analizy architektury korzeni", styles["Title"]))

    story.append(Paragraph(f"Data wygenerowania: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"]))

    story.append(Spacer(1, 0.35 * cm))


    story.extend(_methodology_paragraphs(styles))


    settings_dict = _settings_to_dict(settings)

    if settings_dict:

        story.append(Paragraph("Ustawienia analizy", styles["Heading2"]))

        settings_data = [["Parametr", "Wartość"]] + [[str(k), _format_value(v)] for k, v in settings_dict.items()]

        story.append(_make_table(settings_data, font_size=8))

        story.append(Spacer(1, 0.35 * cm))


    story.append(Paragraph("Najważniejsze parametry", styles["Heading2"]))

    story.append(_make_table(_summary_to_vertical_key_table(summary_df, max_features=34), font_size=7))

    story.append(Spacer(1, 0.35 * cm))


    story.append(Paragraph("Tabela podsumowująca", styles["Heading2"]))


    if not summary_df.empty:

        selected_cols = [c for c in KLUCZOWE_KOLUMNY_PODSUMOWANIA if c in summary_df.columns]

        if not selected_cols:

            selected_cols = summary_df.columns.tolist()[:12]

        summary_visible = summary_df[selected_cols]

    else:

        summary_visible = summary_df


    story.append(_make_table(_dataframe_to_table_data(summary_visible, max_rows=30, max_cols=14), font_size=6))

    story.append(Spacer(1, 0.35 * cm))


    with TemporaryDirectory() as tmp_dir:

        tmp = Path(tmp_dir)


        charts = save_auto_charts(tmp / "charts", summary_df)

        if charts:

            story.append(PageBreak())

            story.append(Paragraph("Wykresy wyników", styles["Heading2"]))

            for chart_title, chart_path in charts:

                story.append(Paragraph(chart_title, styles["Heading3"]))

                story.append(Image(str(chart_path), width=18 * cm, height=9 * cm))

                story.append(Spacer(1, 0.25 * cm))


        if active_images:

            story.append(PageBreak())

            story.append(Paragraph("Widoki aktywnej analizy", styles["Heading2"]))


            preferred_views = [

                "Oryginał",

                "Segmentacja — korzeń czarny, tło białe",

                "Podział przed analizą — główny niebieski, boczne pomarańczowe",

                "Maska oczyszczona",

                "Szkielet",

                "Korzeń główny — niebieski",

                "Korzenie boczne — pomarańczowe",

                "Maska rozgałęzień",

                "Architektura korzeni",

                "Nałożenie wyników",

            ]


            image_cells = []

            row = []

            for view_name in preferred_views:

                if view_name not in active_images:

                    continue


                image_path = tmp / f"{view_name.replace(' ', '_').lower()}.png"

                report_image = _resize_image_for_report(active_images[view_name], max_side=1100)

                write_image(image_path, report_image)


                cell = [

                    Paragraph(view_name, styles["Normal"]),

                    Image(str(image_path), width=8.5 * cm, height=6.0 * cm),

                ]

                row.append(cell)


                if len(row) == 3:

                    image_cells.append(row)

                    row = []


            if row:

                while len(row) < 3:

                    row.append("")

                image_cells.append(row)


            if image_cells:

                image_table = Table(image_cells)

                image_table.setStyle(

                    TableStyle(

                        [

                            ("VALIGN", (0, 0), (-1, -1), "TOP"),

                            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#E5E7EB")),

                            ("LEFTPADDING", (0, 0), (-1, -1), 6),

                            ("RIGHTPADDING", (0, 0), (-1, -1), 6),

                        ]

                    )

                )

                story.append(image_table)


        if not regions_df.empty:

            story.append(PageBreak())

            story.append(Paragraph("Wyniki na poziomie regionów", styles["Heading2"]))

            story.append(_make_table(_dataframe_to_table_data(regions_df, max_rows=35, max_cols=12), font_size=6))


        doc.build(story)

