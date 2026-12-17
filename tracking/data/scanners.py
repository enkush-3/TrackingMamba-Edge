"""Dataset-specific read-only scanners for MOT17, MOT20, LaSOT Person, and GOT-10k."""

import configparser
from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Optional

import cv2

logger = logging.getLogger(__name__)


@dataclass
class RawTrack:
    """Raw single-object person trajectory extracted from a dataset sequence."""

    track_uid: str
    source: str
    sequence_id: str
    img_dir: str  # Relative to data_dir (forward slashes)
    img_fmt: str  # Format template taking 1-indexed int frame_id, e.g. "{:06d}.jpg"
    img_width: int
    img_height: int
    fps: int
    frames: list[int]
    boxes: list[list[float]]  # [x, y, w, h]
    visibility: list[float]


def _rel_posix(path: Path, base: Path) -> str:
    return Path(os.path.relpath(path, base)).as_posix()


def _parse_seqinfo(seqinfo_path: Path) -> dict[str, str]:
    parser = configparser.ConfigParser()
    parser.read(seqinfo_path, encoding="utf-8")
    if "Sequence" not in parser:
        raise ValueError(f"Missing [Sequence] section in {seqinfo_path}")
    return dict(parser["Sequence"])


def _probe_image_size(img_dir: Path, img_ext: str = ".jpg") -> tuple[int, int]:
    candidates = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() == img_ext.lower())
    if not candidates:
        candidates = sorted(p for p in img_dir.iterdir() if p.is_file())
    if not candidates:
        raise FileNotFoundError(f"No image frames found in {img_dir}")
    img = cv2.imread(str(candidates[0]))
    if img is None:
        raise RuntimeError(f"Failed to read probe image {candidates[0]}")
    h, w = img.shape[:2]
    return int(w), int(h)


def scan_mot(data_dir: Path, raw_subdir: str, source_name: str, folder_name: str) -> list[RawTrack]:
    """Scan MOT17 or MOT20 raw sequences and extract pedestrian tracks (conf==1, class_id==1)."""
    root = data_dir / raw_subdir / folder_name
    if not root.is_dir():
        logger.warning("Dataset source '%s' directory not found at %s; skipping.", source_name, root)
        return []

    tracks: list[RawTrack] = []
    seq_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    for seq_dir in seq_dirs:
        seqinfo_path = seq_dir / "seqinfo.ini"
        gt_path = seq_dir / "gt" / "gt.txt"
        if not seqinfo_path.is_file() or not gt_path.is_file():
            logger.warning("Skipping incomplete %s sequence directory: %s", source_name, seq_dir.name)
            continue

        info = _parse_seqinfo(seqinfo_path)
        seq_id = info.get("name", seq_dir.name).strip()
        im_dir_name = info.get("imdir", "img1").strip()
        im_ext = info.get("imext", ".jpg").strip()
        im_w = int(info.get("imwidth", 0))
        im_h = int(info.get("imheight", 0))
        fps = int(float(info.get("framerate", 30)))

        img_dir = seq_dir / im_dir_name
        if not img_dir.is_dir():
            logger.warning("Missing image dir %s for %s; skipping.", img_dir, seq_id)
            continue
        if im_w <= 0 or im_h <= 0:
            im_w, im_h = _probe_image_size(img_dir, im_ext)

        # Group pedestrian annotations by track_id
        by_tid: dict[int, list[tuple[int, list[float], float]]] = {}
        with gt_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split(",")
                if len(parts) < 9:
                    continue
                frame_id = int(float(parts[0]))
                track_id = int(float(parts[1]))
                x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                conf = int(float(parts[6]))
                class_id = int(float(parts[7]))
                vis = float(parts[8])
                # MOTChallenge standard: conf==1 (active) & class_id==1 (Pedestrian)
                if conf != 1 or class_id != 1:
                    continue
                by_tid.setdefault(track_id, []).append((frame_id, [x, y, w, h], vis))

        rel_img_dir = _rel_posix(img_dir, data_dir)
        img_fmt = f"{{:06d}}{im_ext}"
        for tid in sorted(by_tid):
            records = sorted(by_tid[tid], key=lambda item: item[0])
            tracks.append(
                RawTrack(
                    track_uid=f"{source_name}/{seq_id}/tid_{tid:04d}",
                    source=source_name,
                    sequence_id=seq_id,
                    img_dir=rel_img_dir,
                    img_fmt=img_fmt,
                    img_width=im_w,
                    img_height=im_h,
                    fps=fps,
                    frames=[r[0] for r in records],
                    boxes=[r[1] for r in records],
                    visibility=[r[2] for r in records],
                )
            )

    logger.info("Scanned %s | seqs=%d | raw_tracks=%d", source_name, len(seq_dirs), len(tracks))
    return tracks


def _read_binary_flags(path: Path, expected_len: int) -> list[int]:
    if not path.is_file():
        return [0] * expected_len
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return [0] * expected_len
    tokens = [tok.strip() for tok in text.replace("\n", ",").split(",") if tok.strip()]
    flags = [int(float(tok)) for tok in tokens]
    if len(flags) < expected_len:
        flags.extend([0] * (expected_len - len(flags)))
    return flags[:expected_len]


def scan_lasot_person(data_dir: Path, raw_subdir: str) -> list[RawTrack]:
    """Scan LaSOT Person sequences under `raw/Person/` (or `raw/lasot_person/`)."""
    root: Optional[Path] = None
    for name in ("Person", "lasot_person", "LaSOT_Person"):
        probe = data_dir / raw_subdir / name
        if probe.is_dir():
            root = probe
            break

    if root is None:
        logger.warning(
            "Dataset source 'lasot_person' not found under %s/{Person,lasot_person}; skipping.",
            data_dir / raw_subdir,
        )
        return []

    tracks: list[RawTrack] = []
    seq_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    for seq_dir in seq_dirs:
        gt_path = seq_dir / "groundtruth.txt"
        img_dir = seq_dir / "img"
        if not gt_path.is_file() or not img_dir.is_dir():
            logger.warning("Skipping incomplete LaSOT sequence: %s", seq_dir.name)
            continue

        boxes: list[list[float]] = []
        with gt_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                sep = "," if "," in raw else None
                parts = raw.split(sep) if sep else raw.split()
                if len(parts) < 4:
                    continue
                boxes.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])])

        n_frames = len(boxes)
        if n_frames == 0:
            continue

        full_occ = _read_binary_flags(seq_dir / "full_occlusion.txt", n_frames)
        out_view = _read_binary_flags(seq_dir / "out_of_view.txt", n_frames)
        visibility = [0.0 if (full_occ[i] == 1 or out_view[i] == 1) else 1.0 for i in range(n_frames)]

        im_w, im_h = _probe_image_size(img_dir, ".jpg")
        tracks.append(
            RawTrack(
                track_uid=f"lasot_person/{seq_dir.name}/tid_0001",
                source="lasot_person",
                sequence_id=seq_dir.name,
                img_dir=_rel_posix(img_dir, data_dir),
                img_fmt="{:08d}.jpg",
                img_width=im_w,
                img_height=im_h,
                fps=30,
                frames=list(range(1, n_frames + 1)),
                boxes=boxes,
                visibility=visibility,
            )
        )

    logger.info("Scanned lasot_person | seqs=%d | raw_tracks=%d", len(seq_dirs), len(tracks))
    return tracks


def scan_got10k(data_dir: Path, raw_subdir: str) -> list[RawTrack]:
    """Scan GOT-10k person sequences if present under `raw/GOT-10k` or `raw/got10k`."""
    root: Optional[Path] = None
    for candidate in (
        data_dir / raw_subdir / "GOT-10k" / "train",
        data_dir / raw_subdir / "GOT-10k",
        data_dir / raw_subdir / "got10k" / "train",
        data_dir / raw_subdir / "got10k",
    ):
        if candidate.is_dir():
            root = candidate
            break

    if root is None:
        logger.warning(
            "Dataset source 'got10k' not found under %s/{GOT-10k,got10k}; skipping cleanly.",
            data_dir / raw_subdir,
        )
        return []

    tracks: list[RawTrack] = []
    seq_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    for seq_dir in seq_dirs:
        meta_path = seq_dir / "meta_info.ini"
        gt_path = seq_dir / "groundtruth.txt"
        if not meta_path.is_file() or not gt_path.is_file():
            continue

        meta_text = meta_path.read_text(encoding="utf-8", errors="ignore").lower()
        if "person" not in meta_text:
            continue

        boxes: list[list[float]] = []
        with gt_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split(",")
                if len(parts) >= 4:
                    boxes.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])])
        n_frames = len(boxes)
        if n_frames == 0:
            continue

        absence = _read_binary_flags(seq_dir / "absence.label", n_frames)
        cover_path = seq_dir / "cover.label"
        if cover_path.is_file():
            cover = _read_binary_flags(cover_path, n_frames)
            visibility = [0.0 if absence[i] == 1 else max(0.0, min(1.0, cover[i] / 8.0)) for i in range(n_frames)]
        else:
            visibility = [0.0 if absence[i] == 1 else 1.0 for i in range(n_frames)]

        im_w, im_h = _probe_image_size(seq_dir, ".jpg")
        tracks.append(
            RawTrack(
                track_uid=f"got10k/{seq_dir.name}/tid_0001",
                source="got10k",
                sequence_id=seq_dir.name,
                img_dir=_rel_posix(seq_dir, data_dir),
                img_fmt="{:08d}.jpg",
                img_width=im_w,
                img_height=im_h,
                fps=10,
                frames=list(range(1, n_frames + 1)),
                boxes=boxes,
                visibility=visibility,
            )
        )

    logger.info("Scanned got10k | matched_person_tracks=%d", len(tracks))
    return tracks


def scan_source(data_dir: Path, raw_subdir: str, source_name: str) -> list[RawTrack]:
    """Dispatch dataset scanner by normalized source name."""
    key = source_name.strip().lower()
    if key == "mot17":
        return scan_mot(data_dir, raw_subdir, source_name="mot17", folder_name="MOT17")
    if key == "mot20":
        return scan_mot(data_dir, raw_subdir, source_name="mot20", folder_name="MOT20")
    if key in ("lasot_person", "person"):
        return scan_lasot_person(data_dir, raw_subdir)
    if key == "got10k":
        return scan_got10k(data_dir, raw_subdir)
    raise ValueError(f"Unsupported dataset source '{source_name}'. Supported: mot17, mot20, lasot_person, got10k")
