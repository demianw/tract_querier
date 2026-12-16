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


def test_tract_tract_confidence_non_negative_log_probabilities(tmp_path):
    import numpy
    from tract_querier.tractography import Tractography
    from tract_querier.tract_math import operations

    # Straight tracts with unit steps; with 3 bins the two middle tracts
    # lie strictly inside the middle bin. Their qty is >= 1, so their
    # summed log-probabilities are not negative.
    points = [3, 6, 6, 9]
    qty = [.5, 1., 2., .5]
    tracts = [
        numpy.c_[numpy.arange(n, dtype=float), numpy.zeros((n, 2))]
        for n in points
    ]
    tractography = Tractography(
        tracts, {'qty': [numpy.full((n, 1), q) for n, q in zip(points, qty)]},
        affine=numpy.eye(4), image_dims=numpy.array([max(points)] * 3)
    )
    operations['tract_tract_confidence'](
        tractography, '3', 'qty', str(tmp_path / 'out.trk')
    )

    tprob = [p[0, 0] for p in tractography.tracts_data()['tprob']][1:3]
    tract_likelihood = numpy.array(
        [q ** n for n, q in zip(points, qty)][1:3]
    )
    numpy.testing.assert_allclose(
        tprob, tract_likelihood / tract_likelihood.sum()
    )
