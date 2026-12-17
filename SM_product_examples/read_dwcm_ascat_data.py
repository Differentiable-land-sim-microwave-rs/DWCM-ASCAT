"""Read and plot a DWCM-ASCAT daily product. Based on Haojie Zhang's reader."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import shapefile


def read_day(path):
    with h5py.File(path, "r") as file:
        if "date" in file:
            value = np.asarray(file["date"][()]).reshape(-1)[0]
            date = value.decode("ascii") if isinstance(value, bytes) else str(value)
        else:
            timestamp = int(np.asarray(file["time"][()]).reshape(-1)[0])
            date = datetime.fromtimestamp(timestamp, timezone.utc).date().isoformat()
        fields = {name: file[name][:] for name in
                  ("longitude", "latitude", "SM", "VC", "obs_count", "qa_flag")}
    if fields["SM"].ndim != 2 or any(a.shape != fields["SM"].shape for a in fields.values()):
        raise ValueError("The daily fields must share a two-dimensional grid.")
    return date, fields


def read_lines(path):
    with shapefile.Reader(str(path)) as reader:
        return [shape.points[a:b] for shape in reader.iterShapes()
                for a, b in zip(shape.parts, [*shape.parts[1:], len(shape.points)])
                if b - a >= 2]


def draw_lines(ax, borders):
    for segments, width in zip(borders, (0.45, 0.65)):
        ax.add_collection(LineCollection(segments, colors="#4b5963", linewidths=width, zorder=5))


def plot_day(path, output, qa_values, borders):
    date, data = read_day(path)
    lon, lat = data["longitude"], data["latitude"]
    sm, vc, count, qa = (data[name] for name in ("SM", "VC", "obs_count", "qa_flag"))
    valid = np.isfinite(sm) & np.isin(qa, [1, 2, 3]) & (count > 0)
    selected = valid & np.isin(qa, qa_values)
    vc_selected = selected & np.isfinite(vc)
    qa_cmap = ListedColormap(["#2b8b62", "#e4bc5b", "#c25a4b"])
    qa_norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], qa_cmap.N)
    panels = [
        ("Surface soil moisture", np.where(selected, sm, np.nan), "viridis",
         {"vmin": 0, "vmax": 0.6}, "m³/m³"),
        ("Effective vegetation optical depth", np.where(vc_selected, vc, np.nan), "YlGn",
         {"vmin": 0, "vmax": 1.15}, "Dimensionless"),
        ("Contributing observations", np.where(valid, count, np.nan), "Blues",
         {"vmin": 0, "vmax": max(1, int(count[valid].max()) if valid.any() else 0)},
         "Observations per grid cell"),
        ("Quality class", np.where(valid, qa, np.nan), qa_cmap, {"norm": qa_norm}, ""),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for i, (ax, (title, values, cmap, scale, units)) in enumerate(zip(axes.flat, panels)):
        mesh = ax.pcolormesh(lon, lat, values, cmap=cmap, shading="auto", rasterized=True, **scale)
        ax.set(xlim=(73, 135.3), ylim=(17.5, 54.5), xlabel="Longitude (°E)",
               ylabel="Latitude (°N)", xticks=[75, 90, 105, 120, 135], yticks=[20, 30, 40, 50])
        ax.set_aspect(1 / np.cos(np.deg2rad(36)))
        ax.set_title(f"({chr(97+i)}) {title}", loc="left", fontsize=10, weight="bold")
        if borders:
            draw_lines(ax, borders)
            inset = ax.inset_axes([.82, .04, .16, .27])
            draw_lines(inset, borders)
            inset.set(xlim=(105, 124.5), ylim=(2, 25.5), xticks=[], yticks=[], facecolor="#f8fbfd")
            inset.set_title("South China Sea\nIslands", fontsize=4.7, pad=1.2)
        bar = fig.colorbar(mesh, ax=ax, orientation="horizontal", shrink=.77, pad=.09, aspect=35)
        if i == 3:
            bar.set_ticks([1, 2, 3], labels=["Best", "Acceptable", "Low reliability"])
        else:
            bar.set_label(units, fontsize=8.5)
        bar.ax.tick_params(labelsize=8)

    orbit = {"asc": "ascending", "des": "descending", "fused": "fused ASC+DES"}
    direction = next((label for name, label in orbit.items() if f"daily_{name}_" in path.stem), "")
    fig.suptitle(f"DWCM ASCAT daily product   {date} UTC" + (f"   ({direction})" if direction else ""),
                 x=.015, ha="left", fontsize=12)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=240, facecolor="white")
    plt.close(fig)
    print(f"{date} | valid SM {valid.sum()} | plotted SM {selected.sum()} | plotted VC {vc_selected.sum()}")
    print(output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_file = Path(__file__).resolve().parent / "fused" / "ASCAT_daily_fused_20200701.h5"
    parser.add_argument("file", type=Path, nargs="?",
                        default=default_file if default_file.is_file() else None,
                        help="Daily ASCAT HDF5 file")
    parser.add_argument("--output", type=Path, default=Path("daily_product_example.png"))
    parser.add_argument("--qa", choices=("best", "standard", "valid"), default="standard")
    parser.add_argument("--province-shp", type=Path, help="Province outlines in WGS84")
    parser.add_argument("--boundary-shp", type=Path, help="Boundary lines in WGS84")
    args = parser.parse_args()
    if args.file is None:
        parser.error("Supply a daily ASCAT HDF5 file.")
    paths = (args.province_shp, args.boundary_shp)
    if bool(paths[0]) != bool(paths[1]):
        parser.error("Supply both boundary shapefiles.")
    borders = tuple(read_lines(path) for path in paths) if all(paths) else ()
    modes = {"best": (1,), "standard": (1, 2), "valid": (1, 2, 3)}
    plot_day(args.file, args.output, modes[args.qa], borders)


if __name__ == "__main__":
    main()
