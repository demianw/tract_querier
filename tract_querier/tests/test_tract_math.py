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


def test_scalar_compute_most_names_missing_scalar_and_file():
    import numpy
    import pytest
    from tract_querier.tractography import Tractography
    from tract_querier.tract_math import operations

    def tractography(scalars):
        tracts = [
            numpy.c_[numpy.arange(n, dtype=float), numpy.zeros((n, 2))]
            for n in (4, 6)
        ]
        return Tractography(tracts, {
            s: [numpy.full((len(t), 1), .5) for t in tracts] for s in scalars
        })

    with pytest.raises(ValueError, match="second.trk .*'md'"):
        operations['scalar_compute_most']([
            ('first.trk', tractography(['fa', 'md'])),
            ('second.trk', tractography(['fa']))
        ], 'all')
