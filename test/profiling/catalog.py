#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Manifest-driven model catalog, filter helpers and HardwareConfig presets.

Loads ``test/onnx_models/manifest.json`` (or an explicit ``--manifest`` path),
resolves model ONNX files, and builds :class:`litenpu.common.HardwareConfig`
objects for the two standard profiling geometries:

``baseline`` (primary)
    16/16/16 tiles, ``simd_k=8``, ``lanes_n=8``, 128-bit DMA (8x8 verification array).
``sensitivity`` (previous report config)
    16/32/32 tiles, ``simd_k=16``, ``lanes_n=16``, 256-bit DMA.

Feature masks default to each model manifest's minimum ``feature_mask`` and can be
overridden explicitly (for example ``--features FULL``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterable

from litenpu.common import (
    HWFeature,
    HardwareConfig,
    get_build_dir,
)


# Paths -------------------------------------------------------------------------------------------

def repo_root() -> Path:
    """Return the repository root without hardcoding an absolute path."""
    return Path(__file__).resolve().parents[2]


def default_manifest_path() -> Path:
    return repo_root() / "test" / "onnx_models" / "manifest.json"


def _rel_to_repo(path: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root()).as_posix()
    except ValueError:
        return path.as_posix()


# Hardware Configuration Presets ------------------------------------------------------------------

#: Geometry-only presets; features are resolved from the model manifest or an explicit override.
CONFIG_PRESETS: dict[str, dict[str, int]] = {
    "baseline": {
        "tile_m": 16,
        "tile_n": 16,
        "tile_k": 16,
        "simd_k": 8,
        "lanes_n": 8,
        "dma_bus_width": 128,
    },
    "sensitivity": {
        "tile_m": 16,
        "tile_n": 32,
        "tile_k": 32,
        "simd_k": 16,
        "lanes_n": 16,
        "dma_bus_width": 256,
    },
}

CONFIG_ALIASES: dict[str, str] = {
    "default": "baseline",
    "verification": "baseline",
    "verif": "baseline",
    "report": "sensitivity",
    "previous_report": "sensitivity",
    "prev_report": "sensitivity",
    "tile16_32_32": "sensitivity",
}


def normalize_config_name(config_name: str) -> str:
    key = str(config_name or "baseline").strip().lower().replace("-", "_")
    key = CONFIG_ALIASES.get(key, key)
    if key not in CONFIG_PRESETS:
        raise ValueError(
            f"Unknown HW config preset {config_name!r}; valid presets: "
            f"{sorted(CONFIG_PRESETS)} (aliases: {sorted(CONFIG_ALIASES)})."
        )
    return key


# Model Entry & Manifest Loading ------------------------------------------------------------------

@dataclass(frozen=True)
class ModelEntry:
    """One manifest model record with its resolved ONNX path."""

    name: str
    category: str
    family: str
    file: str
    onnx_path: Path
    feature_requirement: str
    feature_mask: int
    reference: str = ""
    input_shape: tuple[int, ...] = ()
    proxy_builder: str = ""
    doc_row: str = ""
    notes: str = ""
    manifest_fields: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def features(self) -> HWFeature:
        return HWFeature.parse(int(self.feature_mask))

    @property
    def features_expr(self) -> str:
        return self.feature_requirement or HWFeature.format_expr(self.features)

    @property
    def onnx_exists(self) -> bool:
        return self.onnx_path.is_file()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "family": self.family,
            "file": self.file,
            "onnx_path": _rel_to_repo(self.onnx_path),
            "onnx_exists": self.onnx_exists,
            "feature_requirement": self.feature_requirement,
            "feature_mask": int(self.feature_mask),
            "reference": self.reference,
            "input_shape": list(self.input_shape),
            "proxy_builder": self.proxy_builder,
            "doc_row": self.doc_row,
            "notes": self.notes,
        }


def load_manifest(manifest_path: str | Path | None = None) -> tuple[dict[str, Any], Path]:
    path = Path(manifest_path).expanduser() if manifest_path is not None else default_manifest_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Model manifest not found: {path}. Run `python3 test/onnx_models/download_models.py` "
            "to generate the local ONNX proxy models."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if "models" not in data or not isinstance(data["models"], list):
        raise ValueError(f"Invalid manifest format (missing 'models' list): {path}")
    return data, path


def load_models(manifest_path: str | Path | None = None) -> list[ModelEntry]:
    data, path = load_manifest(manifest_path)
    base_dir = path.parent
    entries: list[ModelEntry] = []
    for raw in data["models"]:
        onnx_path = (base_dir / str(raw["file"])).resolve()
        entries.append(
            ModelEntry(
                name=str(raw["name"]),
                category=str(raw.get("category", "")),
                family=str(raw.get("family", "")),
                file=str(raw["file"]),
                onnx_path=onnx_path,
                feature_requirement=str(raw.get("feature_requirement", "")),
                feature_mask=int(raw.get("feature_mask", 0)),
                reference=str(raw.get("reference", "")),
                input_shape=tuple(int(v) for v in raw.get("input_shape", [])),
                proxy_builder=str(raw.get("proxy_builder", "")),
                doc_row=str(raw.get("doc_row", "")),
                notes=str(raw.get("notes", "")),
                manifest_fields=dict(raw),
            )
        )
    return entries


def _split_values(values: str | Iterable[str] | None) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        raw = [values]
    else:
        raw = list(values)
    out: list[str] = []
    for item in raw:
        for part in str(item).split(","):
            part = part.strip()
            if part and part not in out:
                out.append(part)
    return out


def select_models(
    *,
    models: str | Iterable[str] | None = None,
    families: str | Iterable[str] | None = None,
    categories: str | Iterable[str] | None = None,
    all_models: bool = False,
    manifest_path: str | Path | None = None,
) -> list[ModelEntry]:
    """Filter manifest entries by name, family and/or category.

    Returns all entries when no filter is provided (``all_models=True`` is accepted
    for explicit CLI clarity). Unknown model names raise ``ValueError``; unknown
    families/categories raise ``ValueError`` so typos never silently produce empty runs.
    """
    entries = load_models(manifest_path)
    model_names = _split_values(models)
    family_names = _split_values(families)
    category_names = _split_values(categories)

    if model_names:
        by_name = {e.name: e for e in entries}
        unknown = [n for n in model_names if n not in by_name]
        if unknown:
            raise ValueError(
                f"Unknown model(s): {', '.join(unknown)}. "
                "Use --list-models to inspect available names."
            )
        selected = [by_name[n] for n in model_names]
    else:
        selected = list(entries)

    if family_names:
        wanted = {f.lower() for f in family_names}
        avail = {e.family.lower() for e in entries}
        unknown = sorted(wanted - avail)
        if unknown:
            raise ValueError(
                f"Unknown famil(ies): {', '.join(unknown)}. "
                "Use --list-families to inspect available values."
            )
        selected = [e for e in selected if e.family.lower() in wanted]

    if category_names:
        wanted = {c.upper() for c in category_names}
        avail = {e.category.upper() for e in entries}
        unknown = sorted(wanted - avail)
        if unknown:
            raise ValueError(
                f"Unknown categor(ies): {', '.join(unknown)}. "
                "Use --list-categories to inspect available values."
            )
        selected = [e for e in selected if e.category.upper() in wanted]

    if model_names:
        # Preserve the user-supplied model order.
        order = {n: i for i, n in enumerate(model_names)}
        selected.sort(key=lambda e: order[e.name])
    return selected


def list_families(manifest_path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    entries = load_models(manifest_path)
    out: dict[str, dict[str, Any]] = {}
    for entry in entries:
        bucket = out.setdefault(
            entry.family,
            {"models": [], "categories": [], "count": 0},
        )
        bucket["models"].append(entry.name)
        if entry.category not in bucket["categories"]:
            bucket["categories"].append(entry.category)
        bucket["count"] += 1
    for bucket in out.values():
        bucket["models"] = sorted(bucket["models"])
        bucket["categories"] = sorted(bucket["categories"])
    return dict(sorted(out.items()))


def list_categories(manifest_path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    entries = load_models(manifest_path)
    out: dict[str, dict[str, Any]] = {}
    for entry in entries:
        bucket = out.setdefault(
            entry.category,
            {
                "feature_requirement": entry.feature_requirement,
                "feature_mask": int(entry.feature_mask),
                "models": [],
                "count": 0,
            },
        )
        bucket["models"].append(entry.name)
        bucket["feature_requirement"] = entry.feature_requirement
        bucket["feature_mask"] = int(entry.feature_mask)
        bucket["count"] += 1
    for bucket in out.values():
        bucket["models"] = sorted(bucket["models"])
    return dict(sorted(out.items(), key=lambda kv: (kv[1]["feature_mask"], kv[0])))


def get_model(name: str, manifest_path: str | Path | None = None) -> ModelEntry:
    matches = select_models(models=[name], manifest_path=manifest_path)
    return matches[0]


def materialize_onnx(entry: ModelEntry, cache_dir: str | Path | None = None) -> Path:
    """Regenerate a missing ONNX proxy under ``build/profiling/_onnx_cache`` via its builder."""
    if entry.onnx_exists:
        return entry.onnx_path
    if not entry.proxy_builder:
        raise FileNotFoundError(f"ONNX file missing for {entry.name}: {entry.onnx_path}")
    import onnx

    cache_root = (
        Path(cache_dir)
        if cache_dir is not None
        else get_build_dir("profiling", "_onnx_cache")
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    out_path = (cache_root / entry.category / f"{entry.name}.onnx").resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    builder_name = entry.proxy_builder.split(".")[-1]
    from test.model_matrix import builders

    build_fn = getattr(builders, builder_name)
    proto = build_fn()
    onnx.save(proto, str(out_path))
    return out_path


def resolve_onnx_path(
    entry: ModelEntry,
    *,
    auto_materialize: bool = True,
    cache_dir: str | Path | None = None,
) -> Path:
    if entry.onnx_exists:
        return entry.onnx_path
    if not auto_materialize:
        raise FileNotFoundError(
            f"ONNX file missing for model '{entry.name}': {_rel_to_repo(entry.onnx_path)}. "
            "Run `python3 test/onnx_models/download_models.py`."
        )
    return materialize_onnx(entry, cache_dir=cache_dir)


# Feature Mask & HardwareConfig Resolution --------------------------------------------------------

def resolve_features(
    entry: ModelEntry,
    features: HWFeature | int | str | None = None,
) -> tuple[HWFeature, str]:
    """Resolve the feature mask for a model.

    ``None``, ``"manifest"`` or ``"model"`` selects the model's manifest mask.
    Otherwise the value is parsed by :meth:`HWFeature.parse` (``FULL``, ``CNN``,
    ``0xB``, ``POINTWISE+TRANSFORMER``, ...).
    """
    if features is None:
        return entry.features, "manifest"
    if isinstance(features, str) and features.strip().lower() in ("manifest", "model", "default"):
        return entry.features, "manifest"
    parsed = HWFeature.parse(features) if not isinstance(features, HWFeature) else features
    return parsed, "explicit"


def build_hw_config(
    entry: ModelEntry,
    *,
    config: str = "baseline",
    features: HWFeature | int | str | None = None,
    onchip_arena_bytes: int = 0,
    l2_size_kb: int = 0,
) -> tuple[HardwareConfig, dict[str, Any]]:
    """Build a validated :class:`HardwareConfig` and a JSON-friendly config descriptor."""
    cfg_name = normalize_config_name(config)
    geom = CONFIG_PRESETS[cfg_name]
    feats, feat_source = resolve_features(entry, features)
    l2_kb = int(l2_size_kb)
    if l2_kb < 0:
        raise ValueError(f"l2_size_kb must be >= 0, got {l2_size_kb!r}")
    cfg = HardwareConfig(
        features=feats,
        tile_m=int(geom["tile_m"]),
        tile_n=int(geom["tile_n"]),
        tile_k=int(geom["tile_k"]),
        simd_k=int(geom["simd_k"]),
        lanes_n=int(geom["lanes_n"]),
        dma_bus_width=int(geom["dma_bus_width"]),
        onchip_arena_bytes=int(onchip_arena_bytes),
    )
    cfg.validate()
    desc = {
        "preset": cfg_name,
        "features": cfg.features_expr,
        "feature_mask": int(cfg.feature_mask),
        "features_source": feat_source,
        "manifest_feature_requirement": entry.feature_requirement,
        "manifest_feature_mask": int(entry.feature_mask),
        "tile_m": int(cfg.tile_m),
        "tile_n": int(cfg.tile_n),
        "tile_k": int(cfg.tile_k),
        "simd_k": int(cfg.simd_k),
        "lanes_n": int(cfg.lanes_n),
        "dma_bus_width": int(cfg.dma_bus_width),
        "dma_bytes": int(cfg.dma_bus_width // 8),
        "onchip_arena_bytes": int(cfg.onchip_arena_bytes),
        "onchip_arena_kb": int(cfg.onchip_arena_kb),
        "l2_size_kb": l2_kb,
        "l2_size_bytes": l2_kb * 1024,
        "l2_cache_configured": bool(l2_kb > 0),
        "supported_dtypes": [d.name for d in cfg.supported_dtypes],
    }
    return cfg, desc


def hw_config_to_dict(cfg: HardwareConfig, *, config_name: str = "custom") -> dict[str, Any]:
    return {
        "preset": normalize_config_name(config_name) if config_name in CONFIG_PRESETS or config_name in CONFIG_ALIASES else config_name,
        "features": cfg.features_expr,
        "feature_mask": int(cfg.feature_mask),
        "tile_m": int(cfg.tile_m),
        "tile_n": int(cfg.tile_n),
        "tile_k": int(cfg.tile_k),
        "simd_k": int(cfg.simd_k),
        "lanes_n": int(cfg.lanes_n),
        "dma_bus_width": int(cfg.dma_bus_width),
        "dma_bytes": int(cfg.dma_bus_width // 8),
        "onchip_arena_bytes": int(cfg.onchip_arena_bytes),
        "onchip_arena_kb": int(cfg.onchip_arena_kb),
        "supported_dtypes": [d.name for d in cfg.supported_dtypes],
    }


__all__ = [
    "CONFIG_PRESETS",
    "CONFIG_ALIASES",
    "ModelEntry",
    "repo_root",
    "default_manifest_path",
    "normalize_config_name",
    "load_manifest",
    "load_models",
    "select_models",
    "list_families",
    "list_categories",
    "get_model",
    "resolve_onnx_path",
    "materialize_onnx",
    "resolve_features",
    "build_hw_config",
    "hw_config_to_dict",
]
