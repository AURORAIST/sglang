"""Order-statistic treap backing one tenant's counterfactual access stack.

The question the stack answers is: *if this tenant alone had ``K`` slots, which
of its sessions would be resident right now?* Answering it needs the tenant's own
recency order plus a rank test, in logarithmic time, for every access of every
tenant -- a linear scan over a list would make the counterfactual cost more than
the simulation it explains.

A treap is the smallest structure with both properties: a binary search tree on
the access sequence number gives recency, and a subtree size on every node gives
``rank`` and ``k-th``. Priorities come from a deterministic checksum so a run is
reproducible and no global random state is touched.

Invariant: keys are unique access sequence numbers, increasing in time. ``rank``
counts keys smaller than a given one, so the most recent access has the largest
key and the smallest rank-from-recent.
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


def _size(node):
    return node.size if node is not None else 0


def _update(node):
    if node is not None:
        node.size = 1 + _size(node.left) + _size(node.right)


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


def _split(root, key):
    """Split into keys ``< key`` and keys ``>= key``."""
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


def _rank(root, key):
    """Number of keys strictly smaller than ``key``."""
    result = 0
    node = root
    while node is not None:
        if key <= node.key:
            node = node.left
        else:
            result += 1 + _size(node.left)
            node = node.right
    return result


def _kth(root, index):
    node = root
    while node is not None:
        left = _size(node.left)
        if index < left:
            node = node.left
        elif index == left:
            return node
        else:
            index -= left + 1
            node = node.right
    return None


def _priority(session, key):
    return zlib.crc32(f"{session}|{key}".encode())


class AccessStack:
    """Recency order of one tenant's sessions, with rank queries."""

    def __init__(self):
        self._root = None
        self._sequence = 0
        self._keys = {}

    def __len__(self):
        return len(self._keys)

    def __contains__(self, session):
        return session in self._keys

    def touch(self, session):
        """Record an access: the session becomes the most recent one."""
        previous = self._keys.get(session)
        if previous is not None:
            self._root = _erase(self._root, previous)
        key = self._sequence
        self._sequence += 1
        self._keys[session] = key
        self._root = _insert(
            self._root, _Node(key, session, _priority(session, key))
        )
        return key

    def remove(self, session):
        key = self._keys.pop(session, None)
        if key is None:
            return False
        self._root = _erase(self._root, key)
        return True

    def rank_from_recent(self, session):
        """0 for the most recently touched session."""
        key = self._keys.get(session)
        if key is None:
            raise KeyError(session)
        return len(self) - 1 - _rank(self._root, key)

    def within(self, session, quota):
        """Whether the session survives an LRU cut at ``quota`` resident slots."""
        if quota < 0:
            raise ValueError("quota must be non-negative")
        if session not in self._keys:
            return False
        return self.rank_from_recent(session) < quota

    def recent(self, index):
        """The ``index``-th most recently touched session, or ``None``."""
        if not 0 <= index < len(self):
            return None
        node = _kth(self._root, len(self) - 1 - index)
        return None if node is None else node.session

    def order(self):
        """Sessions from most to least recent; for tests and reporting only."""
        return [self.recent(index) for index in range(len(self))]

    def depth(self):
        """Tree height; a sanity check that priorities keep it logarithmic."""

        def walk(node):
            if node is None:
                return 0
            return 1 + max(walk(node.left), walk(node.right))

        return walk(self._root)
