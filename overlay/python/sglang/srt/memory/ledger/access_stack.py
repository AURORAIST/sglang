"""Order-statistic LRU stack for the online counterfactual replay.

Keys increase with access time. A deterministic treap provides recency-rank
queries in logarithmic time without touching global random state.
"""

from __future__ import annotations

import zlib


class _Node:
    __slots__ = ("key", "session", "priority", "left", "right", "size")

    def __init__(self, key, session, priority):
        self.key = key
        self.session = session
        self.priority = priority
        self.left = None
        self.right = None
        self.size = 1



class AccessStackOps:
    @staticmethod
    def _size(node):
        return node.size if node is not None else 0

    @staticmethod
    def _update(node):
        if node is not None:
            node.size = 1 + _size(node.left) + _size(node.right)

    @staticmethod
    def _merge(left, right):
        if left is None:
            return right
        if right is None:
            return left
        if left.priority > right.priority:
            left.right = _merge(left.right, right)
            _update(left)
            return left
        right.left = _merge(left, right.left)
        _update(right)
        return right

    @staticmethod
    def _split(root, key):
        """Split into keys strictly below ``key`` and keys at or above it."""
        if root is None:
            return None, None
        if root.key < key:
            left, right = _split(root.right, key)
            root.right = left
            _update(root)
            return root, right
        left, right = _split(root.left, key)
        root.left = right
        _update(root)
        return left, root

    @staticmethod
    def _insert(root, node):
        if root is None:
            return node
        if node.priority > root.priority:
            node.left, node.right = _split(root, node.key)
            _update(node)
            return node
        if node.key < root.key:
            root.left = _insert(root.left, node)
        else:
            root.right = _insert(root.right, node)
        _update(root)
        return root

    @staticmethod
    def _erase(root, key):
        if root is None:
            return None
        if key == root.key:
            return _merge(root.left, root.right)
        if key < root.key:
            root.left = _erase(root.left, key)
        else:
            root.right = _erase(root.right, key)
        _update(root)
        return root

    @staticmethod
    def _rank(root, key):
        result = 0
        node = root
        while node is not None:
            if key <= node.key:
                node = node.left
            else:
                result += 1 + _size(node.left)
                node = node.right
        return result

_erase = AccessStackOps._erase
_insert = AccessStackOps._insert
_merge = AccessStackOps._merge
_rank = AccessStackOps._rank
_size = AccessStackOps._size
_split = AccessStackOps._split
_update = AccessStackOps._update















class AccessStack:
    """One tenant's session recency order with logarithmic rank queries."""

    def __init__(self):
        self._root = None
        self._sequence = 0
        self._keys = {}

    def __len__(self):
        return len(self._keys)

    def __contains__(self, session):
        return session in self._keys

    def touch(self, session):
        previous = self._keys.get(session)
        if previous is not None:
            self._root = _erase(self._root, previous)
        key = self._sequence
        self._sequence += 1
        self._keys[session] = key
        priority = zlib.crc32(f"{session}|{key}".encode())
        self._root = _insert(self._root, _Node(key, session, priority))

    def within(self, session, quota):
        if quota < 0:
            raise ValueError("quota must be non-negative")
        key = self._keys.get(session)
        if key is None:
            return False
        rank_from_recent = len(self) - 1 - _rank(self._root, key)
        return rank_from_recent < quota
