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


def test_per_tract_scalar_mean_two_point_tract():
    import numpy
    from tract_querier.tractography import Tractography
    from tract_querier.tract_math import tensor_operations

    tracts = [
        numpy.array([[0., 0., 0.], [2., 0., 0.]]),
        numpy.array([[0., 0., 0.], [1., 0., 0.], [3., 0., 0.]]),
    ]
    fa = [numpy.array([[.1], [.3]]), numpy.array([[.2], [.4], [.6]])]
    measures = tensor_operations.compute_all_measures(
        Tractography(tracts, {'fa': fa}),
        ['per tract distance weighted mean %s',
         'per tract distance weighted std %s'],
        scalars=['fa']
    )

    segment_lengths = [
        numpy.linalg.norm(numpy.diff(t, axis=0), axis=1) for t in tracts
    ]
    per_tract = [
        numpy.average(f[1:, 0], weights=s) for f, s in zip(fa, segment_lengths)
    ]
    expected = numpy.average(
        per_tract, weights=[s.sum() for s in segment_lengths]
    )
    numpy.testing.assert_allclose(
        measures['per tract distance weighted mean fa'], expected
    )
