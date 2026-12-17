from types import SimpleNamespace

import numpy
import pytest

tract_obb = pytest.importorskip(
    "tract_querier.tract_math.tract_obb", reason="needs #143 on NumPy >= 2.4",
    exc_type=ImportError
)


def obb_node(level, center, left=None, right=None):
    return SimpleNamespace(
        level=level, center=numpy.asarray(center, dtype=float),
        left=left, right=right
    )


def small_obb_tree():
    # root (level 0) has a leaf at level 1 and an inner node whose
    # two leaves are at level 2, the deepest level.
    shallow_leaf = obb_node(1, [0, 0, 0])
    deep_leaves = [obb_node(2, [10, 0, 0]), obb_node(2, [20, 0, 0])]
    inner = obb_node(1, [15, 0, 0], *deep_leaves)
    root = obb_node(0, [10, 0, 0], shallow_leaf, inner)
    return [root, shallow_leaf, inner] + deep_leaves, shallow_leaf, deep_leaves


def test_prototype_tract_negative_minimum_level():
    obb_tree, shallow_leaf, deep_leaves = small_obb_tree()
    deep_centers = numpy.array([leaf.center for leaf in deep_leaves])
    all_centers = numpy.vstack((shallow_leaf.center, deep_centers))
    tracts = [
        # close to every leaf, but not exactly on the deep ones
        numpy.vstack((shallow_leaf.center, deep_centers + .1)),
        # exactly on the deep leaves, far from the shallow one
        numpy.vstack((deep_centers, deep_centers[-1] * 2)),
    ]

    index, centers = tract_obb.prototype_tract(
        tracts, obb_tree=obb_tree, minimum_level=-1,
        return_leave_centers=True
    )
    numpy.testing.assert_array_equal(centers, deep_centers)
    assert index == 1

    index, centers = tract_obb.prototype_tract(
        tracts, obb_tree=obb_tree, minimum_level=0,
        return_leave_centers=True
    )
    numpy.testing.assert_array_equal(centers, all_centers)
    assert index == 0
