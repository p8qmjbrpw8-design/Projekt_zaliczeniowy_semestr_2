from __future__ import annotations


from dataclasses import dataclass, field

from math import acos, atan2, degrees, pi, sqrt

from typing import Dict, List, Tuple


import cv2

import numpy as np

import pandas as pd

from scipy import ndimage as ndi

from scipy.sparse import csr_matrix

from scipy.sparse.csgraph import dijkstra

from skimage import measure, morphology


@dataclass

class FeatureResult:

    summary: Dict[str, float | int | str]

    regions: pd.DataFrame

    masks: Dict[str, np.ndarray] = field(default_factory=dict)


@dataclass

class SkeletonGraph:

    coords: np.ndarray

    index_map: np.ndarray

    graph: csr_matrix


def _count_skeleton_neighbors(skeleton: np.ndarray) -> np.ndarray:

    skeleton_u8 = skeleton.astype(np.uint8)

    kernel = np.array(

        [[1, 1, 1],

         [1, 0, 1],

         [1, 1, 1]],

        dtype=np.uint8,

    )

    return cv2.filter2D(skeleton_u8, ddepth=-1, kernel=kernel)


def _safe_divide(a: float, b: float) -> float:

    return float(a / b) if b else 0.0


def _stats_from_values(values: np.ndarray | list[float], prefix: str, pixel_size_mm: float = 1.0) -> Dict[str, float | int]:

    arr = np.asarray(values, dtype=float)

    if arr.size == 0:

        return {

            f"{prefix}_średnia_px": 0.0,

            f"{prefix}_mediana_px": 0.0,

            f"{prefix}_min_px": 0.0,

            f"{prefix}_max_px": 0.0,

            f"{prefix}_odchylenie_std_px": 0.0,

            f"{prefix}_średnia_mm": 0.0,

            f"{prefix}_mediana_mm": 0.0,

            f"{prefix}_min_mm": 0.0,

            f"{prefix}_max_mm": 0.0,

            f"{prefix}_odchylenie_std_mm": 0.0,

        }


    return {

        f"{prefix}_średnia_px": float(np.mean(arr)),

        f"{prefix}_mediana_px": float(np.median(arr)),

        f"{prefix}_min_px": float(np.min(arr)),

        f"{prefix}_max_px": float(np.max(arr)),

        f"{prefix}_odchylenie_std_px": float(np.std(arr)),

        f"{prefix}_średnia_mm": float(np.mean(arr)) * pixel_size_mm,

        f"{prefix}_mediana_mm": float(np.median(arr)) * pixel_size_mm,

        f"{prefix}_min_mm": float(np.min(arr)) * pixel_size_mm,

        f"{prefix}_max_mm": float(np.max(arr)) * pixel_size_mm,

        f"{prefix}_odchylenie_std_mm": float(np.std(arr)) * pixel_size_mm,

    }


def _local_cylinder_metrics(

    radii_px: np.ndarray,

    pixel_size_mm: float,

    step_length_px: float = 1.0,

) -> Dict[str, float]:

    radii_px = np.asarray(radii_px, dtype=float)

    if radii_px.size == 0:

        return {

            "objętość_mm3": 0.0,

            "powierzchnia_boczna_mm2": 0.0,

        }


    radii_mm = radii_px * pixel_size_mm

    step_mm = float(step_length_px) * pixel_size_mm

    volume = float(np.sum(pi * radii_mm ** 2 * step_mm))

    lateral_surface = float(np.sum(2.0 * pi * radii_mm * step_mm))

    return {

        "objętość_mm3": volume,

        "powierzchnia_boczna_mm2": lateral_surface,

    }


def _main_root_geometry(main_root_mask: np.ndarray, pixel_size_mm: float, path_length_px: float | None = None) -> Dict[str, float]:

    coords = np.column_stack(np.nonzero(main_root_mask))

    if len(coords) < 2:

        return {

            "krętość_korzenia_głównego": 0.0,

            "prostoliniowość_korzenia_głównego": 0.0,

            "odległość_prosta_korzenia_głównego_px": 0.0,

            "odległość_prosta_korzenia_głównego_mm": 0.0,

            "kąt_korzenia_głównego_względem_pionu_stopnie": 0.0,

        }


    top_idx = int(np.argmin(coords[:, 0]))

    bottom_idx = int(np.argmax(coords[:, 0]))

    top = coords[top_idx]

    bottom = coords[bottom_idx]


    dy = float(bottom[0] - top[0])

    dx = float(bottom[1] - top[1])

    euclidean_px = float(sqrt(dx * dx + dy * dy))

    length_px = float(path_length_px) if path_length_px is not None else float(np.sum(main_root_mask))

    tortuosity = max(1.0, _safe_divide(length_px, euclidean_px)) if euclidean_px > 0 else 0.0

    straightness = _safe_divide(euclidean_px, length_px)

    angle_from_vertical = float(degrees(atan2(abs(dx), abs(dy)))) if (dx != 0 or dy != 0) else 0.0


    return {

        "krętość_korzenia_głównego": tortuosity,

        "prostoliniowość_korzenia_głównego": straightness,

        "odległość_prosta_korzenia_głównego_px": euclidean_px,

        "odległość_prosta_korzenia_głównego_mm": euclidean_px * pixel_size_mm,

        "kąt_korzenia_głównego_względem_pionu_stopnie": angle_from_vertical,

    }


def _root_asymmetry(binary_bool: np.ndarray, min_col: int, max_col: int) -> Dict[str, float | int]:

    cols = np.nonzero(binary_bool)[1]

    if cols.size == 0:

        return {

            "piksele_korzeni_lewa_strona": 0,

            "piksele_korzeni_prawa_strona": 0,

            "udział_korzeni_lewa_strona_proc": 0.0,

            "udział_korzeni_prawa_strona_proc": 0.0,

            "asymetria_lewo_prawo": 0.0,

        }


    mid_col = (float(min_col) + float(max_col)) / 2.0

    left = int(np.sum(cols < mid_col))

    right = int(np.sum(cols >= mid_col))

    total = left + right


    return {

        "piksele_korzeni_lewa_strona": left,

        "piksele_korzeni_prawa_strona": right,

        "udział_korzeni_lewa_strona_proc": _safe_divide(left * 100.0, total),

        "udział_korzeni_prawa_strona_proc": _safe_divide(right * 100.0, total),

        "asymetria_lewo_prawo": _safe_divide(abs(left - right), total),

    }


def _depth_distribution(

    binary_bool: np.ndarray,

    skeleton: np.ndarray,

    distance: np.ndarray,

    min_row: int,

    max_row: int,

    pixel_size_mm: float,

) -> Dict[str, float | int]:

    result: Dict[str, float | int] = {}

    total_area = int(np.sum(binary_bool))

    total_length = int(np.sum(skeleton))

    depth = max(1, int(max_row - min_row + 1))


    bands = [

        ("0_25", 0.00, 0.25, "górna_ćwiartka"),

        ("25_50", 0.25, 0.50, "druga_ćwiartka"),

        ("50_75", 0.50, 0.75, "trzecia_ćwiartka"),

        ("75_100", 0.75, 1.00, "dolna_ćwiartka"),

    ]


    for key, start, end, label in bands:

        r0 = int(min_row + start * depth)

        r1 = int(min_row + end * depth)

        if end >= 1.0:

            r1 = max_row + 1

        r0 = max(0, min(binary_bool.shape[0], r0))

        r1 = max(r0, min(binary_bool.shape[0], r1))


        area_band = int(np.sum(binary_bool[r0:r1, :]))

        length_band = int(np.sum(skeleton[r0:r1, :]))


        skel_band = skeleton[r0:r1, :]

        radii_band = distance[r0:r1, :][skel_band]

        mean_diameter_px = float(2.0 * np.mean(radii_band)) if radii_band.size else 0.0


        result[f"powierzchnia_korzeni_{key}_głębokości_px"] = area_band

        result[f"powierzchnia_korzeni_{key}_głębokości_mm2"] = area_band * pixel_size_mm ** 2

        result[f"udział_powierzchni_korzeni_{key}_głębokości_proc"] = _safe_divide(area_band * 100.0, total_area)

        result[f"długość_korzeni_{key}_głębokości_px"] = length_band

        result[f"długość_korzeni_{key}_głębokości_mm"] = length_band * pixel_size_mm

        result[f"udział_długości_korzeni_{key}_głębokości_proc"] = _safe_divide(length_band * 100.0, total_length)

        result[f"średnica_korzeni_{key}_głębokości_px"] = mean_diameter_px

        result[f"średnica_korzeni_{key}_głębokości_mm"] = mean_diameter_px * pixel_size_mm


    return result


def _max_lateral_deviation(lateral_mask: np.ndarray, main_root_mask: np.ndarray, pixel_size_mm: float) -> Dict[str, float]:

    lateral_coords = np.column_stack(np.nonzero(lateral_mask))

    main_coords = np.column_stack(np.nonzero(main_root_mask))


    if len(lateral_coords) == 0 or len(main_coords) == 0:

        return {

            "maksymalne_odchylenie_boczne_px": 0.0,

            "maksymalne_odchylenie_boczne_mm": 0.0,

        }


    main_center_col = float(np.median(main_coords[:, 1]))

    max_dev_px = float(np.max(np.abs(lateral_coords[:, 1] - main_center_col)))

    return {

        "maksymalne_odchylenie_boczne_px": max_dev_px,

        "maksymalne_odchylenie_boczne_mm": max_dev_px * pixel_size_mm,

    }


def _build_skeleton_graph(skeleton: np.ndarray, max_nodes: int = 8000) -> SkeletonGraph | None:

    coords = np.column_stack(np.nonzero(skeleton))

    node_count = len(coords)


    if node_count < 2 or node_count > max_nodes:

        return None


    index_map = -np.ones(skeleton.shape, dtype=np.int32)

    index_map[coords[:, 0], coords[:, 1]] = np.arange(node_count)


    rows: List[int] = []

    cols: List[int] = []

    data: List[float] = []


    neighbor_steps: List[Tuple[int, int, float]] = [

        (-1, -1, sqrt(2)), (-1, 0, 1.0), (-1, 1, sqrt(2)),

        (0, -1, 1.0),                    (0, 1, 1.0),

        (1, -1, sqrt(2)),  (1, 0, 1.0),  (1, 1, sqrt(2)),

    ]


    height, width = skeleton.shape


    for node_idx, (row, col) in enumerate(coords):

        for dr, dc, weight in neighbor_steps:

            rr = row + dr

            cc = col + dc

            if 0 <= rr < height and 0 <= cc < width:

                neighbor_idx = index_map[rr, cc]

                if neighbor_idx >= 0:

                    rows.append(node_idx)

                    cols.append(int(neighbor_idx))

                    data.append(weight)


    graph = csr_matrix((data, (rows, cols)), shape=(node_count, node_count))

    return SkeletonGraph(coords=coords, index_map=index_map, graph=graph)


def _reconstruct_path(predecessors: np.ndarray, source: int, target: int) -> List[int]:

    path = [int(target)]

    current = int(target)


    while current != int(source):

        current = int(predecessors[current])

        if current < 0:

            return []

        path.append(current)


        if len(path) > len(predecessors):

            return []


    path.reverse()

    return path


def _main_root_path_from_skeleton(

    skeleton: np.ndarray,

    endpoint_mask: np.ndarray,

    max_endpoints: int = 160,

) -> Tuple[float, np.ndarray]:

    graph_data = _build_skeleton_graph(skeleton)

    main_mask = np.zeros_like(skeleton, dtype=bool)


    if graph_data is None:

        return float(np.sum(skeleton)), main_mask


    endpoint_coords = np.column_stack(np.nonzero(endpoint_mask))

    if len(endpoint_coords) < 2:

        main_mask = skeleton.copy()

        return float(np.sum(skeleton)), main_mask


    if len(endpoint_coords) > max_endpoints:

        step = max(1, len(endpoint_coords) // max_endpoints)

        endpoint_coords = endpoint_coords[::step][:max_endpoints]


    endpoint_indices = graph_data.index_map[endpoint_coords[:, 0], endpoint_coords[:, 1]]

    endpoint_indices = endpoint_indices[endpoint_indices >= 0]


    if len(endpoint_indices) < 2:

        main_mask = skeleton.copy()

        return float(np.sum(skeleton)), main_mask


    best_source = int(endpoint_indices[0])

    best_target = int(endpoint_indices[1])

    best_distance = -1.0

    best_predecessors = None


    for source in endpoint_indices:

        distances, predecessors = dijkstra(

            graph_data.graph,

            directed=False,

            indices=int(source),

            return_predecessors=True,

        )

        endpoint_distances = distances[endpoint_indices]

        finite = np.isfinite(endpoint_distances)


        if not np.any(finite):

            continue


        local_endpoint_indices = endpoint_indices[finite]

        local_distances = endpoint_distances[finite]

        local_best_pos = int(np.argmax(local_distances))

        local_distance = float(local_distances[local_best_pos])


        if local_distance > best_distance:

            best_distance = local_distance

            best_source = int(source)

            best_target = int(local_endpoint_indices[local_best_pos])

            best_predecessors = predecessors


    if best_predecessors is None or best_distance <= 0:

        main_mask = skeleton.copy()

        return float(np.sum(skeleton)), main_mask


    path_indices = _reconstruct_path(best_predecessors, best_source, best_target)

    if not path_indices:

        main_mask = skeleton.copy()

        return best_distance, main_mask


    path_coords = graph_data.coords[path_indices]

    main_mask[path_coords[:, 0], path_coords[:, 1]] = True


    return best_distance, main_mask


def _detect_root_collar_from_skeleton(skeleton: np.ndarray) -> Tuple[int, int] | None:


    coords = np.column_stack(np.nonzero(skeleton))

    if len(coords) == 0:

        return None


    min_row = int(coords[:, 0].min())

    top_band = coords[coords[:, 0] <= min_row + 15]

    if len(top_band) == 0:

        top_band = coords[coords[:, 0] == min_row]


    global_median_col = float(np.median(coords[:, 1]))

    score = np.abs(top_band[:, 1] - global_median_col) + 0.20 * (top_band[:, 0] - min_row)

    best = top_band[int(np.argmin(score))]

    return int(best[0]), int(best[1])


def _nearest_skeleton_index(graph_data: SkeletonGraph, point: Tuple[int, int]) -> int:

    row, col = point

    if 0 <= row < graph_data.index_map.shape[0] and 0 <= col < graph_data.index_map.shape[1]:

        direct = int(graph_data.index_map[row, col])

        if direct >= 0:

            return direct


    distances = (graph_data.coords[:, 0] - row) ** 2 + (graph_data.coords[:, 1] - col) ** 2

    return int(np.argmin(distances))


def _main_root_path_from_collar_to_deepest(

    skeleton: np.ndarray,

    endpoint_mask: np.ndarray,

    root_collar: Tuple[int, int] | None,

) -> Tuple[float, np.ndarray, str]:


    graph_data = _build_skeleton_graph(skeleton)

    main_mask = np.zeros_like(skeleton, dtype=bool)


    if graph_data is None or root_collar is None:

        length, fallback_mask = _main_root_path_from_skeleton(skeleton, endpoint_mask)

        return length, fallback_mask, "fallback_najdłuższa_ścieżka"


    endpoint_coords = np.column_stack(np.nonzero(endpoint_mask))

    if len(endpoint_coords) == 0:

        main_mask = skeleton.copy()

        return float(np.sum(skeleton)), main_mask, "cały_szkielet_brak_endpointów"


    max_row = int(endpoint_coords[:, 0].max())

    deepest = endpoint_coords[endpoint_coords[:, 0] >= max_row - 3]

    median_col = float(np.median(graph_data.coords[:, 1]))

    deepest_score = np.abs(deepest[:, 1] - median_col)

    target_coord = deepest[int(np.argmin(deepest_score))]


    source_idx = _nearest_skeleton_index(graph_data, root_collar)

    target_idx = _nearest_skeleton_index(graph_data, (int(target_coord[0]), int(target_coord[1])))


    distances, predecessors = dijkstra(

        graph_data.graph,

        directed=False,

        indices=int(source_idx),

        return_predecessors=True,

    )


    if not np.isfinite(distances[target_idx]) or distances[target_idx] <= 0:

        length, fallback_mask = _main_root_path_from_skeleton(skeleton, endpoint_mask)

        return length, fallback_mask, "fallback_najdłuższa_ścieżka"


    path_indices = _reconstruct_path(predecessors, source_idx, target_idx)

    if not path_indices:

        length, fallback_mask = _main_root_path_from_skeleton(skeleton, endpoint_mask)

        return length, fallback_mask, "fallback_najdłuższa_ścieżka"


    path_coords = graph_data.coords[path_indices]

    main_mask[path_coords[:, 0], path_coords[:, 1]] = True

    return float(distances[target_idx]), main_mask, "szyjka_do_najgłębszego_końca"


def _dilate_skeleton_mask(mask: np.ndarray, radius: int = 2) -> np.ndarray:

    if radius <= 0:

        return mask.astype(bool)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))

    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def _neighbor_points(mask: np.ndarray, row: int, col: int) -> List[Tuple[int, int]]:

    height, width = mask.shape

    points: List[Tuple[int, int]] = []


    for dr in (-1, 0, 1):

        for dc in (-1, 0, 1):

            if dr == 0 and dc == 0:

                continue

            rr = row + dr

            cc = col + dc

            if 0 <= rr < height and 0 <= cc < width and mask[rr, cc]:

                points.append((rr, cc))


    return points


def _trace_vector(

    skeleton: np.ndarray,

    start: Tuple[int, int],

    neighbor: Tuple[int, int],

    max_steps: int = 25,

) -> Tuple[float, float]:

    previous = start

    current = neighbor


    for _ in range(max_steps):

        options = [p for p in _neighbor_points(skeleton, current[0], current[1]) if p != previous]

        if len(options) != 1:

            break

        previous, current = current, options[0]


    dy = float(current[0] - start[0])

    dx = float(current[1] - start[1])

    return dx, dy


def _angle_between_vectors(v1: Tuple[float, float], v2: Tuple[float, float]) -> float:

    x1, y1 = v1

    x2, y2 = v2


    norm1 = sqrt(x1 * x1 + y1 * y1)

    norm2 = sqrt(x2 * x2 + y2 * y2)


    if norm1 == 0 or norm2 == 0:

        return 0.0


    cos_value = (x1 * x2 + y1 * y2) / (norm1 * norm2)

    cos_value = max(-1.0, min(1.0, cos_value))

    return float(degrees(acos(cos_value)))


def _branch_angles_deg(

    skeleton: np.ndarray,

    branch_mask: np.ndarray,

    max_components: int = 1000,

) -> List[float]:

    if not np.any(branch_mask):

        return []


    labels = measure.label(branch_mask, connectivity=2)

    regions = measure.regionprops(labels)


    angles: List[float] = []


    for region in regions[:max_components]:

        center_row, center_col = region.centroid

        center = (int(round(center_row)), int(round(center_col)))


        component_mask = labels == region.label

        dilated = ndi.binary_dilation(component_mask, structure=np.ones((3, 3), dtype=bool))

        boundary = skeleton & dilated & (~component_mask)

        boundary_points = [tuple(p) for p in np.column_stack(np.nonzero(boundary))]


        if len(boundary_points) < 3:

            boundary_points = _neighbor_points(skeleton, center[0], center[1])


        vectors = []

        for point in boundary_points:

            vector = _trace_vector(skeleton, center, point)

            if vector != (0.0, 0.0):

                vectors.append(vector)


        if len(vectors) < 2:

            continue


        for i in range(len(vectors)):

            for j in range(i + 1, len(vectors)):

                angle = _angle_between_vectors(vectors[i], vectors[j])

                if 5.0 <= angle <= 180.0:

                    angles.append(angle)


    return angles


def _largest_region_orientation_deg(regions) -> float:

    if not regions:

        return 0.0

    largest = max(regions, key=lambda r: r.area)

    return float(np.degrees(largest.orientation))


def _empty_summary(image_name: str, pixel_size_mm: float) -> Dict[str, float | int | str]:

    zero_summary: Dict[str, float | int | str] = {

        "nazwa_obrazu": image_name,

        "rozmiar_piksela_mm": pixel_size_mm,

        "metoda_wyznaczenia_korzenia_głównego": "brak_maski",

    }


    zero_keys = [

        "powierzchnia_obiektu_px",

        "powierzchnia_obiektu_mm2",

        "długość_szkieletu_px",

        "długość_szkieletu_mm",

        "całkowita_długość_korzeni_px",

        "całkowita_długość_korzeni_mm",

        "szacowana_długość_korzenia_głównego_px",

        "szacowana_długość_korzenia_głównego_mm",

        "długość_korzenia_głównego_px",

        "długość_korzenia_głównego_mm",

        "udział_długości_korzenia_głównego_proc",

        "liczba_korzeni_bocznych",

        "łączna_długość_korzeni_bocznych_px",

        "łączna_długość_korzeni_bocznych_mm",

        "średnia_długość_korzenia_bocznego_px",

        "średnia_długość_korzenia_bocznego_mm",

        "mediana_długości_korzenia_bocznego_px",

        "mediana_długości_korzenia_bocznego_mm",

        "minimalna_długość_korzenia_bocznego_px",

        "minimalna_długość_korzenia_bocznego_mm",

        "maksymalna_długość_korzenia_bocznego_px",

        "maksymalna_długość_korzenia_bocznego_mm",

        "odchylenie_std_długości_korzenia_bocznego_px",

        "odchylenie_std_długości_korzenia_bocznego_mm",

        "udział_długości_korzeni_bocznych_proc",

        "stosunek_boczne_do_głównego",

        "punkty_rozgałęzień",

        "punkty_końcowe",

        "liczba_kątów_rozgałęzień",

        "średni_kąt_rozgałęzień_stopnie",

        "mediana_kąta_rozgałęzień_stopnie",

        "minimalny_kąt_rozgałęzień_stopnie",

        "maksymalny_kąt_rozgałęzień_stopnie",

        "odchylenie_std_kąta_rozgałęzień_stopnie",

        "liczba_komponentów",

        "średnia_szerokość_korzenia_px",

        "średnia_szerokość_korzenia_mm",

        "średnica_korzenia_średnia_px",

        "średnica_korzenia_średnia_mm",

        "średnica_korzenia_mediana_px",

        "średnica_korzenia_mediana_mm",

        "średnica_korzenia_min_px",

        "średnica_korzenia_min_mm",

        "średnica_korzenia_max_px",

        "średnica_korzenia_max_mm",

        "średnica_korzenia_odchylenie_std_px",

        "średnica_korzenia_odchylenie_std_mm",

        "średnica_korzenia_głównego_średnia_px",

        "średnica_korzenia_głównego_średnia_mm",

        "średnica_korzenia_głównego_mediana_px",

        "średnica_korzenia_głównego_mediana_mm",

        "średnica_korzenia_głównego_min_px",

        "średnica_korzenia_głównego_min_mm",

        "średnica_korzenia_głównego_max_px",

        "średnica_korzenia_głównego_max_mm",

        "średnica_korzeni_bocznych_średnia_px",

        "średnica_korzeni_bocznych_średnia_mm",

        "średnica_korzeni_bocznych_mediana_px",

        "średnica_korzeni_bocznych_mediana_mm",

        "średnica_korzeni_bocznych_min_px",

        "średnica_korzeni_bocznych_min_mm",

        "średnica_korzeni_bocznych_max_px",

        "średnica_korzeni_bocznych_max_mm",

        "stosunek_średnicy_boczne_do_głównego",

        "objętość_korzeni_szacowana_mm3",

        "objętość_korzenia_głównego_szacowana_mm3",

        "objętość_korzeni_bocznych_szacowana_mm3",

        "powierzchnia_boczna_korzeni_szacowana_mm2",

        "powierzchnia_boczna_korzenia_głównego_szacowana_mm2",

        "powierzchnia_boczna_korzeni_bocznych_szacowana_mm2",

        "całkowity_obwód_px",

        "całkowity_obwód_mm",

        "głębokość_systemu_korzeniowego_px",

        "głębokość_systemu_korzeniowego_mm",

        "szerokość_systemu_korzeniowego_px",

        "szerokość_systemu_korzeniowego_mm",

        "stosunek_głębokość_szerokość",

        "pole_otoczki_wypukłej_px",

        "pole_otoczki_wypukłej_mm2",

        "gęstość_systemu_korzeniowego",

        "zagęszczenie_powierzchniowe_korzeni_proc",

        "gęstość_długości_korzeni_mm_na_mm2",

        "gęstość_rozgałęzień_na_100px",

        "gęstość_rozgałęzień_na_10mm",

        "gęstość_zakończeń_na_100px",

        "gęstość_zakończeń_na_10mm",

        "stosunek_szkielet_powierzchnia",

        "centroid_wiersz_px",

        "centroid_kolumna_px",

        "centroid_wiersz_mm",

        "centroid_kolumna_mm",

        "piksele_korzeni_lewa_strona",

        "piksele_korzeni_prawa_strona",

        "udział_korzeni_lewa_strona_proc",

        "udział_korzeni_prawa_strona_proc",

        "asymetria_lewo_prawo",

        "indeks_złożoności_architektury",

        "złożoność_rozgałęzieniowa_na_mm",

        "krętość_korzenia_głównego",

        "prostoliniowość_korzenia_głównego",

        "odległość_prosta_korzenia_głównego_px",

        "odległość_prosta_korzenia_głównego_mm",

        "kąt_korzenia_głównego_względem_pionu_stopnie",

        "maksymalne_odchylenie_boczne_px",

        "maksymalne_odchylenie_boczne_mm",

        "szyjka_korzeniowa_wiersz_px",

        "szyjka_korzeniowa_kolumna_px",

        "szyjka_korzeniowa_wiersz_mm",

        "szyjka_korzeniowa_kolumna_mm",

        "orientacja_największego_komponentu_stopnie",

    ]


    for key in zero_keys:

        zero_summary[key] = 0.0


    for band in ["0_25", "25_50", "50_75", "75_100"]:

        for metric in [

            "powierzchnia_korzeni",

            "powierzchnia_korzeni",

            "udział_powierzchni_korzeni",

            "długość_korzeni",

            "długość_korzeni",

            "udział_długości_korzeni",

            "średnica_korzeni",

            "średnica_korzeni",

        ]:

            pass


        zero_summary[f"powierzchnia_korzeni_{band}_głębokości_px"] = 0.0

        zero_summary[f"powierzchnia_korzeni_{band}_głębokości_mm2"] = 0.0

        zero_summary[f"udział_powierzchni_korzeni_{band}_głębokości_proc"] = 0.0

        zero_summary[f"długość_korzeni_{band}_głębokości_px"] = 0.0

        zero_summary[f"długość_korzeni_{band}_głębokości_mm"] = 0.0

        zero_summary[f"udział_długości_korzeni_{band}_głębokości_proc"] = 0.0

        zero_summary[f"średnica_korzeni_{band}_głębokości_px"] = 0.0

        zero_summary[f"średnica_korzeni_{band}_głębokości_mm"] = 0.0


    return zero_summary


def extract_root_features(

    binary: np.ndarray,

    image_name: str = "",

    pixel_size_mm: float = 1.0,

) -> FeatureResult:

    if binary.ndim != 2:

        raise ValueError("Binary image must be a 2D array.")


    binary_bool = binary.astype(bool)


    if not np.any(binary_bool):

        return FeatureResult(

            summary=_empty_summary(image_name, pixel_size_mm),

            regions=pd.DataFrame(),

            masks={

                "main_root_mask": np.zeros_like(binary_bool, dtype=bool),

                "lateral_root_mask": np.zeros_like(binary_bool, dtype=bool),

                "branch_points_mask": np.zeros_like(binary_bool, dtype=bool),

                "root_collar_mask": np.zeros_like(binary_bool, dtype=bool),

            },

        )


    skeleton = morphology.skeletonize(binary_bool)

    neighbor_count = _count_skeleton_neighbors(skeleton)


    branch_mask = skeleton & (neighbor_count >= 3)

    endpoint_mask = skeleton & (neighbor_count == 1)


    branch_points = int(np.sum(branch_mask))

    end_points = int(np.sum(endpoint_mask))

    skeleton_length_px = int(np.sum(skeleton))


    root_collar = _detect_root_collar_from_skeleton(skeleton)

    main_root_length_px, main_root_mask, main_root_method = _main_root_path_from_collar_to_deepest(

        skeleton,

        endpoint_mask,

        root_collar,

    )


    root_collar_mask = np.zeros_like(skeleton, dtype=bool)

    if root_collar is not None:

        root_collar_mask[root_collar[0], root_collar[1]] = True

        root_collar_mask = _dilate_skeleton_mask(root_collar_mask, radius=4)


    lateral_mask = skeleton & (~_dilate_skeleton_mask(main_root_mask, radius=1))

    lateral_labels = measure.label(lateral_mask, connectivity=2)

    lateral_regions = measure.regionprops(lateral_labels)

    lateral_lengths = [float(region.area) for region in lateral_regions if region.area >= 2]


    lateral_root_count = len(lateral_lengths)

    total_lateral_length_px = float(np.sum(lateral_lengths)) if lateral_lengths else 0.0

    mean_lateral_length_px = float(np.mean(lateral_lengths)) if lateral_lengths else 0.0

    median_lateral_length_px = float(np.median(lateral_lengths)) if lateral_lengths else 0.0

    min_lateral_length_px = float(np.min(lateral_lengths)) if lateral_lengths else 0.0

    max_lateral_length_px = float(np.max(lateral_lengths)) if lateral_lengths else 0.0

    std_lateral_length_px = float(np.std(lateral_lengths)) if lateral_lengths else 0.0


    branch_angles = _branch_angles_deg(skeleton, branch_mask)


    distance = ndi.distance_transform_edt(binary_bool)

    skeleton_radii = distance[skeleton]

    skeleton_diameters_px = 2.0 * skeleton_radii

    mean_width_px = float(np.mean(skeleton_diameters_px)) if skeleton_diameters_px.size else 0.0


    main_root_radii = distance[main_root_mask]

    lateral_radii = distance[lateral_mask]

    main_root_diameters_px = 2.0 * main_root_radii

    lateral_root_diameters_px = 2.0 * lateral_radii


    all_diameter_stats = _stats_from_values(skeleton_diameters_px, "średnica_korzenia", pixel_size_mm)

    main_diameter_stats = _stats_from_values(main_root_diameters_px, "średnica_korzenia_głównego", pixel_size_mm)

    lateral_diameter_stats = _stats_from_values(lateral_root_diameters_px, "średnica_korzeni_bocznych", pixel_size_mm)


    all_cylinder_metrics = _local_cylinder_metrics(skeleton_radii, pixel_size_mm)

    main_cylinder_metrics = _local_cylinder_metrics(main_root_radii, pixel_size_mm)

    lateral_cylinder_metrics = _local_cylinder_metrics(lateral_radii, pixel_size_mm)


    labels = measure.label(binary_bool, connectivity=2)

    regions = measure.regionprops(labels)


    rows: List[Dict[str, float | int | str]] = []

    total_area = int(np.sum(binary_bool))

    total_perimeter = 0.0


    rows_nonzero, cols_nonzero = np.nonzero(binary_bool)

    min_row = int(rows_nonzero.min())

    max_row = int(rows_nonzero.max())

    min_col = int(cols_nonzero.min())

    max_col = int(cols_nonzero.max())


    root_depth_px = int(max_row - min_row + 1)

    root_width_px = int(max_col - min_col + 1)


    hull = morphology.convex_hull_image(binary_bool)

    convex_hull_area_px = int(np.sum(hull))


    largest_region_label = None

    if regions:

        largest_region_label = max(regions, key=lambda r: r.area).label


    for idx, region in enumerate(regions, start=1):

        if len(regions) == 1:

            region_name = "System korzeniowy"

        elif region.label == largest_region_label:

            region_name = "Główny obiekt korzenia"

        else:

            region_name = f"Dodatkowy fragment korzenia {idx}"


        r_min_row, r_min_col, r_max_row, r_max_col = region.bbox

        perimeter = float(region.perimeter)

        total_perimeter += perimeter


        region_depth = r_max_row - r_min_row

        region_width = r_max_col - r_min_col


        major_axis = float(getattr(region, "axis_major_length", getattr(region, "major_axis_length", 0.0)))

        minor_axis = float(getattr(region, "axis_minor_length", getattr(region, "minor_axis_length", 0.0)))


        region_mask = labels == region.label

        region_skeleton = skeleton & region_mask

        region_diameters_px = 2.0 * distance[region_skeleton]

        region_mean_diameter_px = float(np.mean(region_diameters_px)) if region_diameters_px.size else 0.0

        region_median_diameter_px = float(np.median(region_diameters_px)) if region_diameters_px.size else 0.0

        region_min_diameter_px = float(np.min(region_diameters_px)) if region_diameters_px.size else 0.0

        region_max_diameter_px = float(np.max(region_diameters_px)) if region_diameters_px.size else 0.0


        rows.append(

            {

                "nazwa_obrazu": image_name,

                "nazwa_regionu": region_name,

                "powierzchnia_px": float(region.area),

                "powierzchnia_mm2": float(region.area) * pixel_size_mm ** 2,

                "obwód_px": perimeter,

                "obwód_mm": perimeter * pixel_size_mm,

                "ekscentryczność": float(region.eccentricity),

                "solidność": float(region.solidity),

                "wypełnienie_bbox": float(region.extent),

                "orientacja_stopnie": float(np.degrees(region.orientation)),

                "długość_osi_głównej_px": major_axis,

                "długość_osi_głównej_mm": major_axis * pixel_size_mm,

                "długość_osi_mniejszej_px": minor_axis,

                "długość_osi_mniejszej_mm": minor_axis * pixel_size_mm,

                "średnica_regionu_średnia_px": region_mean_diameter_px,

                "średnica_regionu_średnia_mm": region_mean_diameter_px * pixel_size_mm,

                "średnica_regionu_mediana_px": region_median_diameter_px,

                "średnica_regionu_mediana_mm": region_median_diameter_px * pixel_size_mm,

                "średnica_regionu_min_px": region_min_diameter_px,

                "średnica_regionu_min_mm": region_min_diameter_px * pixel_size_mm,

                "średnica_regionu_max_px": region_max_diameter_px,

                "średnica_regionu_max_mm": region_max_diameter_px * pixel_size_mm,

                "głębokość_regionu_px": region_depth,

                "głębokość_regionu_mm": region_depth * pixel_size_mm,

                "szerokość_regionu_px": region_width,

                "szerokość_regionu_mm": region_width * pixel_size_mm,

                "stosunek_głębokość_szerokość_regionu": _safe_divide(region_depth, region_width),

                "bbox_min_wiersz": r_min_row,

                "bbox_min_kolumna": r_min_col,

                "bbox_max_wiersz": r_max_row,

                "bbox_max_kolumna": r_max_col,

                "centroid_wiersz": float(region.centroid[0]),

                "centroid_kolumna": float(region.centroid[1]),

            }

        )


    branch_density_per_100px = _safe_divide(branch_points * 100.0, skeleton_length_px)

    endpoint_density_per_100px = _safe_divide(end_points * 100.0, skeleton_length_px)

    branch_density_per_10mm = _safe_divide(branch_points * 10.0, skeleton_length_px * pixel_size_mm)


    if branch_angles:

        branch_angle_count = len(branch_angles)

        mean_branch_angle_deg = float(np.mean(branch_angles))

        median_branch_angle_deg = float(np.median(branch_angles))

        min_branch_angle_deg = float(np.min(branch_angles))

        max_branch_angle_deg = float(np.max(branch_angles))

        std_branch_angle_deg = float(np.std(branch_angles))

    else:

        branch_angle_count = 0

        mean_branch_angle_deg = 0.0

        median_branch_angle_deg = 0.0

        min_branch_angle_deg = 0.0

        max_branch_angle_deg = 0.0

        std_branch_angle_deg = 0.0


    total_root_length_px = float(skeleton_length_px)

    total_root_length_mm = total_root_length_px * pixel_size_mm

    main_root_length_mm = main_root_length_px * pixel_size_mm

    total_lateral_length_mm = total_lateral_length_px * pixel_size_mm


    lateral_length_share_percent = _safe_divide(total_lateral_length_px * 100.0, total_root_length_px)

    main_length_share_percent = _safe_divide(main_root_length_px * 100.0, total_root_length_px)


    root_length_density_mm_per_mm2 = _safe_divide(total_root_length_mm, convex_hull_area_px * pixel_size_mm ** 2)

    root_area_density_percent = _safe_divide(total_area * 100.0, convex_hull_area_px)


    centroid_row = float(np.mean(rows_nonzero))

    centroid_col = float(np.mean(cols_nonzero))

    centroid_row_mm = centroid_row * pixel_size_mm

    centroid_col_mm = centroid_col * pixel_size_mm


    architecture_complexity_index = (

        branch_points

        + end_points

        + _safe_divide(total_lateral_length_px, main_root_length_px)

    )

    branching_complexity_per_mm = _safe_divide(branch_points + end_points, total_root_length_mm)


    main_geometry = _main_root_geometry(main_root_mask, pixel_size_mm, main_root_length_px)

    asymmetry_metrics = _root_asymmetry(binary_bool, min_col, max_col)

    depth_metrics = _depth_distribution(binary_bool, skeleton, distance, min_row, max_row, pixel_size_mm)

    lateral_deviation_metrics = _max_lateral_deviation(lateral_mask, main_root_mask, pixel_size_mm)


    summary: Dict[str, float | int | str] = {

        "nazwa_obrazu": image_name,

        "rozmiar_piksela_mm": pixel_size_mm,

        "powierzchnia_obiektu_px": total_area,

        "powierzchnia_obiektu_mm2": float(total_area) * pixel_size_mm ** 2,

        "długość_szkieletu_px": skeleton_length_px,

        "długość_szkieletu_mm": float(skeleton_length_px) * pixel_size_mm,

        "szacowana_długość_korzenia_głównego_px": main_root_length_px,

        "szacowana_długość_korzenia_głównego_mm": main_root_length_px * pixel_size_mm,

        "długość_korzenia_głównego_px": main_root_length_px,

        "długość_korzenia_głównego_mm": main_root_length_px * pixel_size_mm,

        "metoda_wyznaczenia_korzenia_głównego": main_root_method,

        "szyjka_korzeniowa_wiersz_px": int(root_collar[0]) if root_collar is not None else 0,

        "szyjka_korzeniowa_kolumna_px": int(root_collar[1]) if root_collar is not None else 0,

        "szyjka_korzeniowa_wiersz_mm": (int(root_collar[0]) * pixel_size_mm) if root_collar is not None else 0.0,

        "szyjka_korzeniowa_kolumna_mm": (int(root_collar[1]) * pixel_size_mm) if root_collar is not None else 0.0,

        "liczba_korzeni_bocznych": lateral_root_count,

        "łączna_długość_korzeni_bocznych_px": total_lateral_length_px,

        "łączna_długość_korzeni_bocznych_mm": total_lateral_length_px * pixel_size_mm,

        "średnia_długość_korzenia_bocznego_px": mean_lateral_length_px,

        "średnia_długość_korzenia_bocznego_mm": mean_lateral_length_px * pixel_size_mm,

        "stosunek_boczne_do_głównego": _safe_divide(total_lateral_length_px, main_root_length_px),

        "punkty_rozgałęzień": branch_points,

        "punkty_końcowe": end_points,

        "liczba_kątów_rozgałęzień": branch_angle_count,

        "średni_kąt_rozgałęzień_stopnie": mean_branch_angle_deg,

        "mediana_kąta_rozgałęzień_stopnie": median_branch_angle_deg,

        "minimalny_kąt_rozgałęzień_stopnie": min_branch_angle_deg,

        "maksymalny_kąt_rozgałęzień_stopnie": max_branch_angle_deg,

        "odchylenie_std_kąta_rozgałęzień_stopnie": std_branch_angle_deg,

        "liczba_komponentów": int(labels.max()),

        "średnia_szerokość_korzenia_px": mean_width_px,

        "średnia_szerokość_korzenia_mm": mean_width_px * pixel_size_mm,


        "średnica_korzenia_średnia_px": all_diameter_stats["średnica_korzenia_średnia_px"],

        "średnica_korzenia_średnia_mm": all_diameter_stats["średnica_korzenia_średnia_mm"],

        "średnica_korzenia_mediana_px": all_diameter_stats["średnica_korzenia_mediana_px"],

        "średnica_korzenia_mediana_mm": all_diameter_stats["średnica_korzenia_mediana_mm"],

        "średnica_korzenia_min_px": all_diameter_stats["średnica_korzenia_min_px"],

        "średnica_korzenia_min_mm": all_diameter_stats["średnica_korzenia_min_mm"],

        "średnica_korzenia_max_px": all_diameter_stats["średnica_korzenia_max_px"],

        "średnica_korzenia_max_mm": all_diameter_stats["średnica_korzenia_max_mm"],

        "średnica_korzenia_odchylenie_std_px": all_diameter_stats["średnica_korzenia_odchylenie_std_px"],

        "średnica_korzenia_odchylenie_std_mm": all_diameter_stats["średnica_korzenia_odchylenie_std_mm"],


        "średnica_korzenia_głównego_średnia_px": main_diameter_stats["średnica_korzenia_głównego_średnia_px"],

        "średnica_korzenia_głównego_średnia_mm": main_diameter_stats["średnica_korzenia_głównego_średnia_mm"],

        "średnica_korzenia_głównego_mediana_px": main_diameter_stats["średnica_korzenia_głównego_mediana_px"],

        "średnica_korzenia_głównego_mediana_mm": main_diameter_stats["średnica_korzenia_głównego_mediana_mm"],

        "średnica_korzenia_głównego_min_px": main_diameter_stats["średnica_korzenia_głównego_min_px"],

        "średnica_korzenia_głównego_min_mm": main_diameter_stats["średnica_korzenia_głównego_min_mm"],

        "średnica_korzenia_głównego_max_px": main_diameter_stats["średnica_korzenia_głównego_max_px"],

        "średnica_korzenia_głównego_max_mm": main_diameter_stats["średnica_korzenia_głównego_max_mm"],


        "średnica_korzeni_bocznych_średnia_px": lateral_diameter_stats["średnica_korzeni_bocznych_średnia_px"],

        "średnica_korzeni_bocznych_średnia_mm": lateral_diameter_stats["średnica_korzeni_bocznych_średnia_mm"],

        "średnica_korzeni_bocznych_mediana_px": lateral_diameter_stats["średnica_korzeni_bocznych_mediana_px"],

        "średnica_korzeni_bocznych_mediana_mm": lateral_diameter_stats["średnica_korzeni_bocznych_mediana_mm"],

        "średnica_korzeni_bocznych_min_px": lateral_diameter_stats["średnica_korzeni_bocznych_min_px"],

        "średnica_korzeni_bocznych_min_mm": lateral_diameter_stats["średnica_korzeni_bocznych_min_mm"],

        "średnica_korzeni_bocznych_max_px": lateral_diameter_stats["średnica_korzeni_bocznych_max_px"],

        "średnica_korzeni_bocznych_max_mm": lateral_diameter_stats["średnica_korzeni_bocznych_max_mm"],


        "stosunek_średnicy_boczne_do_głównego": _safe_divide(

            lateral_diameter_stats["średnica_korzeni_bocznych_średnia_px"],

            main_diameter_stats["średnica_korzenia_głównego_średnia_px"],

        ),


        "całkowita_długość_korzeni_px": total_root_length_px,

        "całkowita_długość_korzeni_mm": total_root_length_mm,

        "udział_długości_korzenia_głównego_proc": main_length_share_percent,

        "udział_długości_korzeni_bocznych_proc": lateral_length_share_percent,


        "mediana_długości_korzenia_bocznego_px": median_lateral_length_px,

        "mediana_długości_korzenia_bocznego_mm": median_lateral_length_px * pixel_size_mm,

        "minimalna_długość_korzenia_bocznego_px": min_lateral_length_px,

        "minimalna_długość_korzenia_bocznego_mm": min_lateral_length_px * pixel_size_mm,

        "maksymalna_długość_korzenia_bocznego_px": max_lateral_length_px,

        "maksymalna_długość_korzenia_bocznego_mm": max_lateral_length_px * pixel_size_mm,

        "odchylenie_std_długości_korzenia_bocznego_px": std_lateral_length_px,

        "odchylenie_std_długości_korzenia_bocznego_mm": std_lateral_length_px * pixel_size_mm,


        "objętość_korzeni_szacowana_mm3": all_cylinder_metrics["objętość_mm3"],

        "objętość_korzenia_głównego_szacowana_mm3": main_cylinder_metrics["objętość_mm3"],

        "objętość_korzeni_bocznych_szacowana_mm3": lateral_cylinder_metrics["objętość_mm3"],

        "powierzchnia_boczna_korzeni_szacowana_mm2": all_cylinder_metrics["powierzchnia_boczna_mm2"],

        "powierzchnia_boczna_korzenia_głównego_szacowana_mm2": main_cylinder_metrics["powierzchnia_boczna_mm2"],

        "powierzchnia_boczna_korzeni_bocznych_szacowana_mm2": lateral_cylinder_metrics["powierzchnia_boczna_mm2"],


        "całkowity_obwód_px": total_perimeter,

        "całkowity_obwód_mm": total_perimeter * pixel_size_mm,

        "głębokość_systemu_korzeniowego_px": root_depth_px,

        "głębokość_systemu_korzeniowego_mm": root_depth_px * pixel_size_mm,

        "szerokość_systemu_korzeniowego_px": root_width_px,

        "szerokość_systemu_korzeniowego_mm": root_width_px * pixel_size_mm,

        "stosunek_głębokość_szerokość": _safe_divide(root_depth_px, root_width_px),

        "pole_otoczki_wypukłej_px": convex_hull_area_px,

        "pole_otoczki_wypukłej_mm2": convex_hull_area_px * pixel_size_mm ** 2,

        "gęstość_systemu_korzeniowego": _safe_divide(total_area, convex_hull_area_px),

        "zagęszczenie_powierzchniowe_korzeni_proc": root_area_density_percent,

        "gęstość_długości_korzeni_mm_na_mm2": root_length_density_mm_per_mm2,

        "gęstość_rozgałęzień_na_100px": branch_density_per_100px,

        "gęstość_rozgałęzień_na_10mm": branch_density_per_10mm,

        "gęstość_zakończeń_na_100px": endpoint_density_per_100px,

        "gęstość_zakończeń_na_10mm": _safe_divide(end_points * 10.0, total_root_length_mm),

        "stosunek_szkielet_powierzchnia": _safe_divide(skeleton_length_px, total_area),

        "centroid_wiersz_px": centroid_row,

        "centroid_kolumna_px": centroid_col,

        "centroid_wiersz_mm": centroid_row_mm,

        "centroid_kolumna_mm": centroid_col_mm,

        "indeks_złożoności_architektury": architecture_complexity_index,

        "złożoność_rozgałęzieniowa_na_mm": branching_complexity_per_mm,

        "orientacja_największego_komponentu_stopnie": _largest_region_orientation_deg(regions),

    }

    summary.update(main_geometry)

    summary.update(asymmetry_metrics)

    summary.update(depth_metrics)

    summary.update(lateral_deviation_metrics)


    masks = {

        "main_root_mask": main_root_mask,

        "lateral_root_mask": lateral_mask,

        "branch_points_mask": branch_mask,

        "endpoints_mask": endpoint_mask,

        "root_collar_mask": root_collar_mask,

    }


    return FeatureResult(summary=summary, regions=pd.DataFrame(rows), masks=masks)

