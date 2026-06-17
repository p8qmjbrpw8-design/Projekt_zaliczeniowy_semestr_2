from __future__ import annotations


from pathlib import Path

from typing import Iterable


import matplotlib.pyplot as plt

import pandas as pd


def _numeric_mean(summary_df: pd.DataFrame, columns: Iterable[str]) -> pd.Series:

    available = [c for c in columns if c in summary_df.columns]

    if not available or summary_df.empty:

        return pd.Series(dtype=float)

    values = summary_df[available].apply(pd.to_numeric, errors="coerce").mean(numeric_only=True)

    return values.dropna()


def _save_bar_chart(

    path: Path,

    values: pd.Series,

    title: str,

    ylabel: str,

    xlabel_rotation: int = 25,

) -> bool:

    values = values.dropna()

    values = values[values != 0]

    if values.empty:

        return False


    path.parent.mkdir(parents=True, exist_ok=True)


    labels = [str(idx).replace("_", " ") for idx in values.index]

    plt.figure(figsize=(9, 4.8))

    plt.bar(labels, values.values)

    plt.ylabel(ylabel)

    plt.title(title)

    plt.xticks(rotation=xlabel_rotation, ha="right")

    plt.tight_layout()

    plt.savefig(path, dpi=170)

    plt.close()

    return True


def save_auto_charts(output_dir: str | Path, summary_df: pd.DataFrame) -> list[tuple[str, Path]]:


    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)


    charts: list[tuple[str, Path]] = []


    length_cols = {

        "całkowita_długość_korzeni_mm": "Całkowita długość",

        "długość_korzenia_głównego_mm": "Korzeń główny",

        "łączna_długość_korzeni_bocznych_mm": "Korzenie boczne",

        "głębokość_systemu_korzeniowego_mm": "Głębokość systemu",

        "szerokość_systemu_korzeniowego_mm": "Szerokość systemu",

    }

    values = _numeric_mean(summary_df, length_cols.keys())

    if not values.empty:

        values.index = [length_cols.get(idx, idx) for idx in values.index]

        path = output_dir / "01_dlugosci_i_wymiary.png"

        if _save_bar_chart(path, values, "Długości i wymiary systemu korzeniowego", "mm"):

            charts.append(("Długości i wymiary systemu korzeniowego", path))


    diameter_cols = {

        "średnica_korzenia_średnia_mm": "Średnica ogólna",

        "średnica_korzenia_głównego_średnia_mm": "Średnica głównego",

        "średnica_korzeni_bocznych_średnia_mm": "Średnica bocznych",

        "średnica_korzenia_mediana_mm": "Mediana średnicy",

        "średnica_korzenia_max_mm": "Maks. średnica",

    }

    values = _numeric_mean(summary_df, diameter_cols.keys())

    if not values.empty:

        values.index = [diameter_cols.get(idx, idx) for idx in values.index]

        path = output_dir / "02_srednice.png"

        if _save_bar_chart(path, values, "Średnice korzeni", "mm"):

            charts.append(("Średnice korzeni", path))


    architecture_cols = {

        "liczba_korzeni_bocznych": "Korzenie boczne",

        "punkty_rozgałęzień": "Rozgałęzienia",

        "punkty_końcowe": "Końcówki",

        "liczba_kątów_rozgałęzień": "Kąty rozgałęzień",

    }

    values = _numeric_mean(summary_df, architecture_cols.keys())

    if not values.empty:

        values.index = [architecture_cols.get(idx, idx) for idx in values.index]

        path = output_dir / "03_architektura_liczby.png"

        if _save_bar_chart(path, values, "Liczbowe cechy architektury korzeni", "liczba"):

            charts.append(("Liczbowe cechy architektury korzeni", path))


    depth_cols = {

        "długość_korzeni_0_25_głębokości_mm": "0–25%",

        "długość_korzeni_25_50_głębokości_mm": "25–50%",

        "długość_korzeni_50_75_głębokości_mm": "50–75%",

        "długość_korzeni_75_100_głębokości_mm": "75–100%",

    }

    values = _numeric_mean(summary_df, depth_cols.keys())

    if not values.empty:

        values.index = [depth_cols.get(idx, idx) for idx in values.index]

        path = output_dir / "04_profil_glebokosciowy_dlugosci.png"

        if _save_bar_chart(path, values, "Profil głębokościowy długości korzeni", "długość [mm]", xlabel_rotation=0):

            charts.append(("Profil głębokościowy długości korzeni", path))


    depth_diam_cols = {

        "średnica_korzeni_0_25_głębokości_mm": "0–25%",

        "średnica_korzeni_25_50_głębokości_mm": "25–50%",

        "średnica_korzeni_50_75_głębokości_mm": "50–75%",

        "średnica_korzeni_75_100_głębokości_mm": "75–100%",

    }

    values = _numeric_mean(summary_df, depth_diam_cols.keys())

    if not values.empty:

        values.index = [depth_diam_cols.get(idx, idx) for idx in values.index]

        path = output_dir / "05_profil_glebokosciowy_srednicy.png"

        if _save_bar_chart(path, values, "Profil głębokościowy średnicy korzeni", "średnica [mm]", xlabel_rotation=0):

            charts.append(("Profil głębokościowy średnicy korzeni", path))


    shape_cols = {

        "udział_długości_korzenia_głównego_proc": "Udział głównego",

        "udział_długości_korzeni_bocznych_proc": "Udział bocznych",

        "asymetria_lewo_prawo": "Asymetria L/P",

        "krętość_korzenia_głównego": "Krętość głównego",

        "prostoliniowość_korzenia_głównego": "Prostoliniowość",

    }

    values = _numeric_mean(summary_df, shape_cols.keys())

    if not values.empty:

        values.index = [shape_cols.get(idx, idx) for idx in values.index]

        path = output_dir / "06_indeksy_architektury.png"

        if _save_bar_chart(path, values, "Indeksy architektury korzeni", "wartość"):

            charts.append(("Indeksy architektury korzeni", path))


    return charts

