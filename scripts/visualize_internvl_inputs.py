import argparse
import csv
import html
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=6, image_size=448, use_thumbnail=True):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        },
        key=lambda x: x[0] * x[1],
    )
    cols, rows = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )
    target_width = image_size * cols
    target_height = image_size * rows
    resized_img = image.resize((target_width, target_height))
    blocks = cols * rows

    tiles = []
    for index in range(blocks):
        col = index % cols
        row = index // cols
        box = (
            col * image_size,
            row * image_size,
            (col + 1) * image_size,
            (row + 1) * image_size,
        )
        tiles.append((f"t{index:02d}", resized_img.crop(box)))
    if use_thumbnail and blocks != 1:
        tiles.append((f"t{blocks:02d}thumb", image.resize((image_size, image_size))))
    return tiles, (cols, rows)


def fit_image(image, max_w, max_h, fill=(255, 255, 255)):
    scale = min(max_w / image.width, max_h / image.height)
    new_size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    resized = image.resize(new_size)
    canvas = Image.new("RGB", (max_w, max_h), fill)
    x = (max_w - resized.width) // 2
    y = (max_h - resized.height) // 2
    canvas.paste(resized, (x, y))
    return canvas


def draw_label(draw, xy, text, font, fill=(20, 20, 20)):
    x, y = xy
    draw.text((x, y), text, fill=fill, font=font)


def draw_tile(canvas, tile, x, y, size, label, font):
    canvas.paste(tile.resize((size, size)), (x, y))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((x, y, x + size - 1, y + size - 1), outline=(40, 40, 40), width=1)
    draw.rectangle((x, y, x + 82, y + 22), fill=(255, 255, 255))
    draw.text((x + 5, y + 4), label, fill=(0, 0, 0), font=font)


def make_sheet(image_path, output_path, image_size, max_num, use_thumbnail, visual_tokens_per_tile):
    original = ImageOps.exif_transpose(Image.open(image_path).convert("RGB"))
    static_image = original.resize((image_size, image_size))
    dynamic_tiles, (cols, rows) = dynamic_preprocess(
        original,
        max_num=max_num,
        image_size=image_size,
        use_thumbnail=use_thumbnail,
    )

    font = ImageFont.load_default()
    margin = 24
    header_h = 76
    label_h = 24
    original_w = 360
    original_h = 448
    static_w = 448
    tile_size = 168
    gap = 12
    tile_cols = min(4, max(1, len(dynamic_tiles)))
    tile_rows = math.ceil(len(dynamic_tiles) / tile_cols)
    dynamic_w = tile_cols * tile_size + (tile_cols - 1) * gap
    dynamic_h = tile_rows * (tile_size + label_h) + (tile_rows - 1) * gap

    width = margin * 4 + original_w + static_w + max(dynamic_w, 360)
    height = max(header_h + original_h + label_h, header_h + dynamic_h) + margin
    canvas = Image.new("RGB", (width, height), (246, 247, 249))
    draw = ImageDraw.Draw(canvas)

    rel_name = str(image_path)
    draw_label(draw, (margin, 18), rel_name, font)
    meta = (
        f"orig={original.width}x{original.height} | static=1x{image_size}x{image_size} "
        f"({visual_tokens_per_tile} visual tokens) | dynamic=max_num={max_num}, grid={cols}x{rows}, "
        f"patches={len(dynamic_tiles)}, visual_tokens={len(dynamic_tiles) * visual_tokens_per_tile}"
    )
    draw_label(draw, (margin, 42), meta, font)

    x0 = margin
    y0 = header_h
    draw_label(draw, (x0, y0 - label_h), "Original, aspect preserved for display", font)
    original_preview = fit_image(original, original_w, original_h)
    canvas.paste(original_preview, (x0, y0))
    draw.rectangle((x0, y0, x0 + original_w - 1, y0 + original_h - 1), outline=(60, 60, 60), width=1)

    x1 = x0 + original_w + margin
    draw_label(draw, (x1, y0 - label_h), f"Static resize -> {image_size}x{image_size}", font)
    canvas.paste(static_image.resize((static_w, static_w)), (x1, y0))
    draw.rectangle((x1, y0, x1 + static_w - 1, y0 + static_w - 1), outline=(60, 60, 60), width=1)

    x2 = x1 + static_w + margin
    draw_label(draw, (x2, y0 - label_h), f"Dynamic tiles, order fed to InternVL ({cols}x{rows} + thumbnail)", font)
    for idx, (label, tile) in enumerate(dynamic_tiles):
        col = idx % tile_cols
        row = idx // tile_cols
        tx = x2 + col * (tile_size + gap)
        ty = y0 + row * (tile_size + label_h + gap)
        draw_tile(canvas, tile, tx, ty, tile_size, label, font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=92)
    return {
        "image": str(image_path),
        "sheet": str(output_path),
        "orig_width": original.width,
        "orig_height": original.height,
        "static_num_patches": 1,
        "static_tensor_shape": f"1,3,{image_size},{image_size}",
        "static_visual_tokens": visual_tokens_per_tile,
        "dynamic_grid_cols": cols,
        "dynamic_grid_rows": rows,
        "dynamic_num_patches": len(dynamic_tiles),
        "dynamic_tensor_shape": f"{len(dynamic_tiles)},3,{image_size},{image_size}",
        "dynamic_visual_tokens": len(dynamic_tiles) * visual_tokens_per_tile,
        "dynamic_tile_names": " ".join(label for label, _ in dynamic_tiles),
    }


def write_index(out_dir, rows):
    index_path = out_dir / "index.html"
    links = []
    for row in rows:
        sheet = Path(row["sheet"])
        rel_sheet = sheet.relative_to(out_dir)
        title = html.escape(row["image"])
        meta = (
            f"static tokens={row['static_visual_tokens']} | "
            f"dynamic patches={row['dynamic_num_patches']} | "
            f"dynamic tokens={row['dynamic_visual_tokens']}"
        )
        links.append(
            f"<section><h3>{title}</h3><p>{html.escape(meta)}</p>"
            f"<img src='{html.escape(str(rel_sheet))}' loading='lazy'></section>"
        )
    body = "\n".join(links)
    index_path.write_text(
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>InternVL Vision Input Visualization</title>"
        "<style>body{font-family:sans-serif;background:#f6f7f9;margin:24px;}"
        "section{margin:0 0 32px;padding:16px;background:white;border:1px solid #ddd;}"
        "img{max-width:100%;height:auto;display:block;}h3{font-size:14px;margin:0 0 6px;}"
        "p{margin:0 0 12px;color:#555;font-size:13px;}</style></head><body>"
        "<h1>InternVL Static Resize vs Dynamic Tiling</h1>"
        f"<p>Total sheets: {len(rows)}</p>{body}</body></html>",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="dataset/real_case")
    parser.add_argument("--out_dir", default="results/vision_inputs_real_case_static_vs_dynamic_max6")
    parser.add_argument("--image_size", type=int, default=448)
    parser.add_argument("--max_num", type=int, default=6)
    parser.add_argument("--no_thumbnail", action="store_true")
    parser.add_argument("--visual_tokens_per_tile", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    sheet_dir = out_dir / "sheets"
    labels = json.load(open(data_dir / "labels.json", encoding="utf-8"))
    if args.limit:
        labels = labels[: args.limit]

    rows = []
    for idx, item in enumerate(labels, 1):
        image_path = data_dir / item["image"]
        if not image_path.exists():
            print(f"[WARN] missing {image_path}")
            continue
        safe_name = image_path.stem.replace("/", "_")
        output_path = sheet_dir / f"{idx:04d}_{safe_name}.jpg"
        row = make_sheet(
            image_path=image_path,
            output_path=output_path,
            image_size=args.image_size,
            max_num=args.max_num,
            use_thumbnail=not args.no_thumbnail,
            visual_tokens_per_tile=args.visual_tokens_per_tile,
        )
        rows.append(row)
        if idx % 20 == 0:
            print(f"processed {idx}/{len(labels)}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_index(out_dir, rows)

    print(f"saved sheets: {sheet_dir}")
    print(f"saved summary: {csv_path}")
    print(f"saved index: {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
