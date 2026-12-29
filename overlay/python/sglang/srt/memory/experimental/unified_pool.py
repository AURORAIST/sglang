"""Optional MEM arena. UnifiedExtentPool below is an offline COW simulator only."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable



class UnifiedPool:
    @staticmethod
    def _positive(name: str, default: int) -> int:
        value = int(os.environ.get(name, str(default)))
        if value < 1:
            raise ValueError(f"{name} must be positive")
        return value

    @staticmethod
    def unified_pool_enabled() -> bool:
        """Cheap launch-time gate used by an experiment or a future adapter."""
        return UnifiedPoolConfig.from_env().enabled

    @staticmethod
    def pool_factory(config):
        """Bind once at worker startup. Preserve the native dense slot ABI."""
        from math import prod
        import torch
        from ..runtime.state import StatePool

        if not config.enabled:
            return StatePool

        class ArenaStatePool(StatePool):
            # StatePool owns all slot generations, pins, publication and retirement.
            # A logical session is a concatenation of its per-layer spans. Within
            # each layer, physical rows must remain dense for packed_query_slots.
            def _make_storage(self, count, shapes, device):
                self.paging = config
                widths = {k: prod(shape) for k, shape in shapes.items()}
                self.arena = torch.zeros(count * sum(widths.values()),
                                         dtype=torch.float32, device=device)
                self._spans = {}
                storage = {}
                offset = 0
                for layer, width in widths.items():
                    self._spans[layer] = offset, width
                    storage[layer] = self.arena.narrow(0, offset, count * width).view(
                        count, *shapes[layer])
                    offset += count * width
                return storage

            def _ranges(self, slot, target=None):
                # Map logical pages to (arena element offset, length). A page
                # crossing a layer boundary is represented by multiple slices.
                unit = (config.logical_page_bytes if config.mem_mode == "paged"
                        else config.extent_bytes) // 4
                extent = config.extent_bytes // 4
                logical = 0
                for base, width in self._spans.values():
                    pos = base + slot * width
                    dst = base + (slot if target is None else target) * width
                    left = width
                    while left:
                        n = min(left, unit - logical % unit, extent - pos % extent,
                                extent - dst % extent)
                        yield logical // unit, pos, dst, n
                        dst += n
                        logical += n
                        pos += n
                        left -= n

            def page_table(self, handle):
                """Immutable mapping snapshot in bytes. Revalidate before reuse."""
                slot = self.validate(handle)
                return tuple((page, start * 4, length * 4)
                             for page, start, _, length in self._ranges(slot))

            def copy_slot(self, source, destination):
                # Dense writers can touch every page. Materialize the entire
                # candidate before writing and never alias its published source.
                # Split by logical page/extent, preserving identical layer offsets.
                for _, src, dst, n in self._ranges(source, destination):
                    self.arena.narrow(0, dst, n).copy_(self.arena.narrow(0, src, n))

            def snapshot(self):
                return dict(super().snapshot(), unified_pool=True,
                            mem_mode=config.mem_mode,
                            page_bytes=config.logical_page_bytes,
                            extent_bytes=config.extent_bytes)

        return ArenaStatePool

_positive = UnifiedPool._positive
pool_factory = UnifiedPool.pool_factory
unified_pool_enabled = UnifiedPool.unified_pool_enabled



@dataclass(frozen=True)
class UnifiedPoolConfig:
    enabled: bool = False
    logical_page_bytes: int = 1 << 20
    extent_bytes: int = 16 << 20
    mem_mode: str = "extent"

    @classmethod
    def from_env(cls) -> "UnifiedPoolConfig":
        raw = os.environ.get("MEMT_UNIFIED_POOL", "0")
        if raw not in {"0", "1"}:
            raise ValueError("MEMT_UNIFIED_POOL must be 0 or 1")
        if raw == "0":
            return cls()
        mode = os.environ.get("MEMT_UNIFIED_MEM_MODE", "extent").lower()
        if mode not in {"extent", "paged"}:
            raise ValueError("MEMT_UNIFIED_MEM_MODE must be extent or paged")
        logical = _positive("MEMT_UNIFIED_PAGE_BYTES", 1 << 20)
        extent = _positive("MEMT_UNIFIED_EXTENT_BYTES", 16 << 20)
        if logical % 4 or extent < logical or extent % logical:
            raise ValueError("FP32 pages require 4-byte alignment and whole pages per extent")
        return cls(raw == "1", logical, extent, mode)

    @property
    def pages_per_extent(self) -> int:
        return self.extent_bytes // self.logical_page_bytes


@dataclass(frozen=True)
class PhysicalPage:
    page_id: int
    extent_id: int
    offset: int


@dataclass(frozen=True)
class PageRoot:
    owner: str
    version: int
    pages: tuple[PhysicalPage, ...]


class UnifiedExtentPool:
    """Version-safe page table backed by fixed physical extents.

    It manages ownership and capacity only.  A caller still owns the tensor
    backing and must copy page contents through its normal execution path.
    This separation is intentional so the default StatePool remains untouched.
    """

    def __init__(self, extent_count: int, config: UnifiedPoolConfig | None = None):
        if type(extent_count) is not int or extent_count < 1:
            raise ValueError("extent_count must be positive")
        self.config = config or UnifiedPoolConfig.from_env()
        self.extent_count = extent_count
        self._free = list(range(extent_count * self.config.pages_per_extent))
        self._refs: dict[int, int] = {}
        self._roots: dict[tuple[str, int], PageRoot] = {}
        self._published: dict[str, PageRoot] = {}

    def _take(self, count: int) -> tuple[PhysicalPage, ...]:
        if count < 0 or len(self._free) < count:
            raise MemoryError("unified physical page capacity exhausted")
        ids = tuple(self._free.pop() for _ in range(count))
        ppe = self.config.pages_per_extent
        pages = tuple(PhysicalPage(i, i // ppe, i % ppe) for i in ids)
        for page in pages:
            self._refs[page.page_id] = 1
        return pages

    def allocate(self, owner: str, version: int, logical_pages: int, *, role: str) -> PageRoot:
        if not owner or type(version) is not int or version < 0 or logical_pages < 1:
            raise ValueError("invalid unified root")
        if role not in {"published", "candidate"}:
            raise ValueError("role must be published or candidate")
        if role == "published" and owner in self._published:
            raise ValueError("published root already exists")
        if (owner, version) in self._roots:
            raise ValueError("duplicate root")
        root = PageRoot(owner, version, self._take(logical_pages))
        self._roots[(owner, version)] = root
        return root

    def fork(self, source: PageRoot, version: int, write_pages: Iterable[int]) -> PageRoot:
        self._check_root(source)
        if type(version) is not int or version <= source.version:
            raise ValueError("candidate version must advance")
        changed = set(write_pages)
        if any(type(i) is not int or i < 0 or i >= len(source.pages) for i in changed):
            raise ValueError("write page index out of range")
        if (source.owner, version) in self._roots:
            raise ValueError("duplicate root")
        pages = list(source.pages)
        replacements = self._take(len(changed))
        # The candidate root initially references every source page.  Drop
        # the candidate's reference for write pages after allocating their
        # replacements.  This keeps the source root valid until publish.
        for page in pages:
            self._refs[page.page_id] += 1
        for index, replacement in zip(sorted(changed), replacements):
            self._release_page(pages[index])
            pages[index] = replacement
        root = PageRoot(source.owner, version, tuple(pages))
        self._roots[(root.owner, root.version)] = root
        return root

    def publish(self, candidate: PageRoot, *, expected: PageRoot | None = None) -> PageRoot:
        self._check_root(candidate)
        current = self._published.get(candidate.owner)
        if current is not expected:
            raise ValueError("published root changed before commit")
        if current is not None and candidate.version <= current.version:
            raise ValueError("published version must advance")
        self._published[candidate.owner] = candidate
        if current is not None:
            self.release(current)
        return candidate

    def release(self, root: PageRoot) -> None:
        self._check_root(root)
        if self._published.get(root.owner) is root:
            raise ValueError("cannot release the published root")
        for page in root.pages:
            self._release_page(page)
        self._roots.pop((root.owner, root.version), None)

    def _release_page(self, page: PhysicalPage) -> None:
        refs = self._refs[page.page_id] - 1
        if refs:
            self._refs[page.page_id] = refs
        else:
            del self._refs[page.page_id]
            self._free.append(page.page_id)

    def _check_root(self, root: PageRoot) -> None:
        if self._roots.get((root.owner, root.version)) is not root:
            raise ValueError("stale unified root")

    def published(self, owner: str) -> PageRoot | None:
        return self._published.get(owner)

    def snapshot(self) -> dict[str, int | bool]:
        return {
            "enabled": self.config.enabled,
            "total_pages": self.extent_count * self.config.pages_per_extent,
            "free_pages": len(self._free),
            "roots": len(self._roots),
            "shared_pages": sum(refs > 1 for refs in self._refs.values()),
        }




