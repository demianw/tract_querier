#!/usr/bin/env python
# -*- coding: utf-8 -*-

import re

import numpy

from tract_querier.tests import datasets
from tract_querier.tract_math import tensor_operations
from tract_querier.tractography import Tractography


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
    tracts = [
        numpy.array([[0., 0., 0.], [2., 0., 0.]]),
        numpy.array([[0., 0., 0.], [1., 0., 0.], [3., 0., 0.]]),
    ]
    fa = [numpy.array([[.1], [.3]]), numpy.array([[.2], [.4], [.6]])]
    # The std key must be requested too: compute_all_measures calls
    # desired_keys_list.index on it when expanding the per-scalar keys.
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
    # On this branch the "std" key holds the weighted variance of the
    # per-tract means (no sqrt); #145 changes that.
    expected_var = numpy.average(
        (numpy.array(per_tract) - expected) ** 2,
        weights=[s.sum() for s in segment_lengths]
    )
    numpy.testing.assert_allclose(
        measures['per tract distance weighted std fa'], expected_var
    )
