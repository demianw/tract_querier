#!/usr/bin/env python
# -*- coding: utf-8 -*-

import re

from tract_querier.tests import datasets


def test_help_option(script_runner):
    ret = script_runner.run(["tract_math", "--help"])
    assert ret.success


def test_tract_math_count(script_runner):
    test_data = datasets.TestDataSet()
    tract_file = test_data.files["tract_file"]
    ret = script_runner.run(["tract_math", tract_file, "count"])
    assert re.search('[^0-9]6783[^0-9]', ret.stdout) is not None
    assert ret.success


def test_tract_tract_confidence_assigns_every_tract_to_a_bin(tmp_path):
    import numpy
    from tract_querier.tractography import Tractography
    from tract_querier.tract_math import operations

    # Straight tracts with unit steps: integer lengths, several on bin edges
    points = range(4, 11)
    tracts = [
        numpy.c_[numpy.arange(n, dtype=float), numpy.zeros(n), numpy.zeros(n)]
        for n in points
    ]
    fa = [numpy.full((n, 1), .5) for n in points]
    tractography = Tractography(
        tracts, {'fa': fa}, affine=numpy.eye(4),
        image_dims=numpy.array([max(points)] * 3)
    )
    bins = 3
    operations['tract_tract_confidence'](
        tractography, str(bins), 'fa', str(tmp_path / 'out.trk')
    )

    lengths = numpy.array([len(t) - 1 for t in tracts])
    _, edges = numpy.histogram(lengths, bins=bins)
    tprob = numpy.array([p[0, 0] for p in tractography.tracts_data()['tprob']])
    tprob_bin = numpy.array(
        [b[0, 0] for b in tractography.tracts_data()['tprob_bin']]
    )
    assert (tprob > 0).all()
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (low <= lengths) & (
            (lengths < high) | ((high == edges[-1]) & (lengths == high))
        )
        numpy.testing.assert_allclose(tprob[in_bin].sum(), 1)
        numpy.testing.assert_array_equal(tprob_bin[in_bin], low)
