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


def _middle_bin_tract_confidence(tmp_path, qty):
    import numpy
    from tract_querier.tractography import Tractography
    from tract_querier.tract_math import operations

    # Straight tracts with unit steps; with 3 bins the two middle tracts
    # lie strictly inside the middle bin.
    points = [3, 6, 6, 9]
    tracts = [
        numpy.c_[numpy.arange(n, dtype=float), numpy.zeros((n, 2))]
        for n in points
    ]
    tractography = Tractography(
        tracts, {'qty': qty}, affine=numpy.eye(4),
        image_dims=numpy.array([max(points)] * 3)
    )
    operations['tract_tract_confidence'](
        tractography, '3', 'qty', str(tmp_path / 'out.trk')
    )
    return numpy.array(
        [p[0, 0] for p in tractography.tracts_data()['tprob']][1:3]
    )


def test_tract_tract_confidence_normal_bin(tmp_path):
    import numpy

    qty = [numpy.full((n, 1), q) for n, q in zip([3, 6, 6, 9], [.5, .5, .25, .5])]
    tprob = _middle_bin_tract_confidence(tmp_path, qty)

    # Log-sum-exp normalisation as computed before the fix
    tract_log_prob = numpy.array([numpy.log(q).sum() for q in qty[1:3]])
    lp_a0 = tract_log_prob[tract_log_prob < 0].max()
    tract_log_prob_total = numpy.log(
        numpy.exp(tract_log_prob - lp_a0).sum()) + lp_a0
    numpy.testing.assert_allclose(
        tprob, numpy.exp(tract_log_prob - tract_log_prob_total)
    )


def test_tract_tract_confidence_zero_quantity_sums_to_one(tmp_path):
    import numpy

    # A zero in qty makes the summed log-probability -inf (-1.8e308 after
    # nan_to_num) for both tracts of the middle bin.
    qty = [numpy.full((n, 1), .5) for n in [3, 6, 6, 9]]
    qty[1][0] = qty[2][0] = 0
    tprob = _middle_bin_tract_confidence(tmp_path, qty)

    assert numpy.isfinite(tprob).all()
    numpy.testing.assert_allclose(tprob.sum(), 1)
