"""Resumable downloader and extractor for RUGD and RELLIS-3D (2D RGB + ID labels).

Downloads only the 2D semantic segmentation components needed for off-road
traversability training (skipping 50+ GB of raw LiDAR bags):

1. RUGD (official http://rugd.vision/data/):
   - RUGD_annotations.zip (~59 MB)
   - RUGD_frames-with-annotations.zip (~5.3 GB)

2. RELLIS-3D (official Hugging Face bucket linked from unmannedlab/RELLIS-3D):
   - Rellis_3D_ontology.zip (~18 KB)
   - Rellis_3D_image_split.zip (~45 KB)
   - Rellis_3D_pylon_camera_node_label_id.zip (~94 MB)
   - Rellis_3D_pylon_camera_node.zip (~10.8 GB)

Usage:
    python -m offroad_ml.datasets.download_datasets --datasets rugd rellis3d
    python -m offroad_ml.datasets.download_datasets --verify-only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import requests
from tqdm import tqdm


class DownloadBlockedError(RuntimeError):
    """Raised when a remote endpoint blocks automated download (quota/login/CAPTCHA)."""


@dataclass(frozen=True)
class ArchiveSpec:
    dataset: str
    filename: str
    url: str
    description: str
    extract_subdir: str = ""
    min_expected_bytes: int = 1024


DATASET_ARCHIVES: Dict[str, Tuple[ArchiveSpec, ...]] = {
    "rugd": (
        ArchiveSpec(
            dataset="rugd",
            filename="RUGD_annotations.zip",
            url="http://rugd.vision/data/RUGD_annotations.zip",
            description="RUGD RGB pixel-wise annotations & colormap (~59 MB)",
            min_expected_bytes=50_000_000,
        ),
        ArchiveSpec(
            dataset="rugd",
            filename="RUGD_frames-with-annotations.zip",
            url="http://rugd.vision/data/RUGD_frames-with-annotations.zip",
            description="RUGD raw RGB video frames matching annotations (~5.3 GB)",
            min_expected_bytes=5_000_000_000,
        ),
    ),
    "rellis3d": (
        ArchiveSpec(
            dataset="rellis3d",
            filename="Rellis_3D_ontology.zip",
            url="https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/Rellis_3D_ontology.zip",
            description="RELLIS-3D official ontology.yaml & ontology.csv (~18 KB)",
            min_expected_bytes=10_000,
        ),
        ArchiveSpec(
            dataset="rellis3d",
            filename="Rellis_3D_image_split.zip",
            url="https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/Rellis_3D_image_split.zip",
            description="RELLIS-3D official image train/val/test split lists (~45 KB)",
            min_expected_bytes=20_000,
        ),
        ArchiveSpec(
            dataset="rellis3d",
            filename="Rellis_3D_pylon_camera_node_label_id.zip",
            url="https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/Rellis_3D_pylon_camera_node_label_id.zip",
            description="RELLIS-3D 2D semantic ID label PNGs (~94 MB)",
            min_expected_bytes=80_000_000,
        ),
        ArchiveSpec(
            dataset="rellis3d",
            filename="Rellis_3D_pylon_camera_node.zip",
            url="https://huggingface.co/buckets/maskjp/RELLIS3D/resolve/Rellis_3D_pylon_camera_node.zip",
            description="RELLIS-3D 2D Basler RGB camera frames (~10.8 GB)",
            min_expected_bytes=10_000_000_000,
        ),
    ),
}


def default_data_root() -> Path:
    """Locate `<repo>/datasets` relative to this module."""
    env = os.environ.get("OFFROAD_DATASETS_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    # offroad_traversability_ml/offroad_ml/datasets/download_datasets.py -> repo root
    pkg_parent = Path(__file__).resolve().parents[3]
    return pkg_parent / "datasets"


def _remote_content_length(url: str, timeout: float = 30.0) -> Optional[int]:
    try:
        resp = requests.head(url, allow_redirects=True, timeout=timeout)
        if resp.status_code == 200 and "content-length" in resp.headers:
            return int(resp.headers["content-length"])
    except requests.RequestException:
        return None
    return None


def _check_not_blocked_response(resp: requests.Response, url: str) -> None:
    if resp.status_code in (401, 403, 429):
        raise DownloadBlockedError(
            f"HTTP {resp.status_code} from {url} — remote host refused or rate-limited download. "
            "Manual download may be required."
        )
    if resp.status_code not in (200, 206):
        raise RuntimeError(f"Unexpected HTTP {resp.status_code} from {url}")
    ctype = resp.headers.get("content-type", "").lower()
    if "text/html" in ctype:
        raise DownloadBlockedError(
            f"Received HTML page (content-type={ctype}) instead of zip archive from {url} "
            "(likely a login wall, quota error, or anti-bot gate)."
        )


def _is_valid_zip_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 22:
        return False
    return zipfile.is_zipfile(path)


def download_file_resumable(
    spec: ArchiveSpec,
    dest_dir: Path,
    *,
    chunk_size: int = 4 * 1024 * 1024,
    max_retries: int = 4,
    timeout: float = 60.0,
) -> Path:
    """Download an archive with HTTP Range resume and zip header verification."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / spec.filename
    remote_size = _remote_content_length(spec.url, timeout=timeout)

    if dest_path.is_file():
        local_size = dest_path.stat().st_size
        if remote_size is not None and local_size == remote_size and _is_valid_zip_file(dest_path):
            print(f"[skip] {spec.filename} already complete ({local_size / 1e6:.1f} MB)")
            return dest_path
        if remote_size is None and local_size >= spec.min_expected_bytes and _is_valid_zip_file(dest_path):
            print(f"[skip] {spec.filename} present and valid zip ({local_size / 1e6:.1f} MB)")
            return dest_path

    for attempt in range(1, max_retries + 1):
        existing = dest_path.stat().st_size if dest_path.is_file() else 0
        headers: Dict[str, str] = {"User-Agent": "offroad-traversability-ml/0.1"}
        mode = "wb"
        if existing > 0 and (remote_size is None or existing < remote_size):
            headers["Range"] = f"bytes={existing}-"
            mode = "ab"
        elif existing > 0 and remote_size is not None and existing > remote_size:
            dest_path.unlink()
            existing = 0

        try:
            with requests.get(
                spec.url,
                headers=headers,
                stream=True,
                allow_redirects=True,
                timeout=timeout,
            ) as resp:
                _check_not_blocked_response(resp, spec.url)
                if resp.status_code == 200 and existing > 0:
                    # Server ignored Range header; restart cleanly.
                    existing = 0
                    mode = "wb"

                content_len = resp.headers.get("content-length")
                total = existing + int(content_len) if content_len else remote_size
                with open(dest_path, mode) as fh, tqdm(
                    total=total,
                    initial=existing,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=spec.filename,
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if chunk:
                            fh.write(chunk)
                            pbar.update(len(chunk))

            if not _is_valid_zip_file(dest_path):
                raise RuntimeError(f"Downloaded file {dest_path} is not a valid zip archive.")
            if remote_size is not None and dest_path.stat().st_size != remote_size:
                raise RuntimeError(
                    f"Incomplete download for {spec.filename}: "
                    f"{dest_path.stat().st_size} != expected {remote_size} bytes."
                )
            return dest_path
        except DownloadBlockedError:
            raise
        except Exception as exc:  # noqa: BLE001
            if attempt >= max_retries:
                raise RuntimeError(
                    f"Failed downloading {spec.filename} from {spec.url} after {max_retries} attempts: {exc}"
                ) from exc
            backoff = min(30, 2**attempt)
            print(f"[retry {attempt}/{max_retries}] {spec.filename}: {exc} (sleeping {backoff}s)")
            time.sleep(backoff)

    raise AssertionError("Unreachable")


def extract_archive(zip_path: Path, target_dir: Path, *, force: bool = False) -> Path:
    """Idempotently extract ``zip_path`` into ``target_dir`` with a completion marker."""
    marker = target_dir / f".{zip_path.stem}.extracted_ok"
    if marker.is_file() and not force:
        print(f"[skip-extract] {zip_path.name} already extracted ({marker.name})")
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        for info in tqdm(members, desc=f"Extracting {zip_path.name}", unit="files"):
            # Guard against zip-slip path traversal
            out_path = (target_dir / info.filename).resolve()
            if not str(out_path).startswith(str(target_dir.resolve())):
                raise RuntimeError(f"Unsafe zip member path: {info.filename}")
            zf.extract(info, target_dir)

    marker.write_text(
        json.dumps(
            {
                "archive": zip_path.name,
                "size_bytes": zip_path.stat().st_size,
                "extracted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            indent=2,
        )
    )
    return target_dir


def verify_rugd(dataset_dir: Path) -> Dict[str, object]:
    """Verify extracted RUGD image/annotation pairs."""
    frames_root = dataset_dir / "RUGD_frames-with-annotations"
    ann_root = dataset_dir / "RUGD_annotations"
    colormap = ann_root / "RUGD_annotation-colormap.txt"

    ann_files = sorted(ann_root.rglob("*.png")) if ann_root.is_dir() else []
    frame_files = sorted(frames_root.rglob("*.png")) if frames_root.is_dir() else []

    matched = 0
    per_seq: Dict[str, int] = {}
    if frames_root.is_dir() and ann_root.is_dir():
        for ann in ann_files:
            rel = ann.relative_to(ann_root)
            if (frames_root / rel).is_file():
                matched += 1
                seq = rel.parts[0]
                per_seq[seq] = per_seq.get(seq, 0) + 1

    return {
        "dataset": "rugd",
        "dir": str(dataset_dir),
        "colormap_exists": colormap.is_file(),
        "num_frames": len(frame_files),
        "num_annotations": len(ann_files),
        "num_matched_pairs": matched,
        "num_sequences": len(per_seq),
        "per_sequence": dict(sorted(per_seq.items())),
    }


def verify_rellis3d(dataset_dir: Path) -> Dict[str, object]:
    """Verify extracted RELLIS-3D 2D RGB images, ID labels, ontology, and official splits."""
    rellis_root = dataset_dir / "Rellis-3D"
    if not rellis_root.is_dir():
        rellis_root = dataset_dir

    ontology_yaml = dataset_dir / "Rellis_3D_ontology" / "ontology.yaml"
    split_counts: Dict[str, Dict[str, int]] = {}
    for split_name in ("train", "val", "test"):
        lst = dataset_dir / f"{split_name}.lst"
        if not lst.is_file():
            lst = rellis_root / f"{split_name}.lst"
        if not lst.is_file():
            split_counts[split_name] = {"listed": 0, "matched": 0}
            continue
        listed = 0
        matched = 0
        for line in lst.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            listed += 1
            img_p = rellis_root / parts[0]
            lbl_p = rellis_root / parts[1]
            if img_p.is_file() and lbl_p.is_file():
                matched += 1
        split_counts[split_name] = {"listed": listed, "matched": matched}

    total_rgb = len(list(rellis_root.glob("*/pylon_camera_node/*.jpg")))
    total_lbl = len(list(rellis_root.glob("*/pylon_camera_node_label_id/*.png")))
    return {
        "dataset": "rellis3d",
        "dir": str(dataset_dir),
        "ontology_exists": ontology_yaml.is_file(),
        "num_rgb_images": total_rgb,
        "num_label_id_masks": total_lbl,
        "splits": split_counts,
        "total_matched_split_pairs": sum(v["matched"] for v in split_counts.values()),
    }


def download_and_prepare(
    datasets: Sequence[str],
    data_root: Path,
    *,
    skip_extract: bool = False,
    verify_only: bool = False,
    cleanup_zips: bool = False,
) -> Dict[str, Dict[str, object]]:
    """Download, extract, and verify the requested datasets."""
    results: Dict[str, Dict[str, object]] = {}
    for ds in datasets:
        ds_key = ds.lower()
        if ds_key not in DATASET_ARCHIVES:
            raise ValueError(f"Unknown dataset '{ds}'. Supported: {sorted(DATASET_ARCHIVES)}")
        ds_dir = data_root / ds_key
        ds_dir.mkdir(parents=True, exist_ok=True)
        errors: List[Dict[str, str]] = []

        if not verify_only:
            for spec in DATASET_ARCHIVES[ds_key]:
                try:
                    zip_path = download_file_resumable(spec, ds_dir)
                    if not skip_extract:
                        extract_dir = ds_dir / spec.extract_subdir if spec.extract_subdir else ds_dir
                        extract_archive(zip_path, extract_dir)
                        if cleanup_zips:
                            zip_path.unlink(missing_ok=True)
                except Exception as exc:  # noqa: BLE001
                    errors.append({"file": spec.filename, "url": spec.url, "error": str(exc)})
                    print(f"[ERROR] {ds_key}/{spec.filename}: {exc}", file=sys.stderr)

        summary = verify_rugd(ds_dir) if ds_key == "rugd" else verify_rellis3d(ds_dir)
        if errors:
            summary["errors"] = errors
        results[ds_key] = summary
    return results


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resumable downloader for RUGD and RELLIS-3D 2D RGB + semantic masks."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["rugd", "rellis3d"],
        choices=sorted(DATASET_ARCHIVES.keys()),
        help="Datasets to download and extract.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=default_data_root(),
        help="Root directory for dataset storage (default: <repo>/datasets).",
    )
    parser.add_argument("--skip-extract", action="store_true", help="Download zips without extracting.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing extracted data.")
    parser.add_argument(
        "--cleanup-zips",
        action="store_true",
        help="Delete .zip archives after successful extraction to save disk space.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    results = download_and_prepare(
        args.datasets,
        args.data_root,
        skip_extract=args.skip_extract,
        verify_only=args.verify_only,
        cleanup_zips=args.cleanup_zips,
    )
    print(json.dumps(results, indent=2))
    has_errors = any(bool(r.get("errors")) for r in results.values())
    return 1 if has_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
