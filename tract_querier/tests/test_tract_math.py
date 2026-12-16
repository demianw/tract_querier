#!/usr/bin/env python
# -*- coding: utf-8 -*-

import re

import numpy

from tract_querier.tests import datasets
from tract_querier.tract_math.tensor_operations import compute_all_measures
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


def test_compute_all_measures_mean_or_std_only():
    tractography = Tractography(
        [numpy.array([[0., 0., 0.], [1., 0., 0.], [3., 0., 0.]]),
         numpy.array([[0., 0., 0.], [2., 0., 0.], [3., 0., 0.]])],
        {'fa': [numpy.array([[.2], [.4], [.6]]),
                numpy.array([[.1], [.3], [.5]])]}
    )
    both = compute_all_measures(
        tractography,
        ['per tract distance weighted mean %s',
         'per tract distance weighted std %s'],
        scalars=['fa']
    )
    for measure in ('mean', 'std'):
        measures = compute_all_measures(
            tractography, ['per tract distance weighted %s %%s' % measure],
            scalars=['fa']
        )
        key = 'per tract distance weighted %s fa' % measure
        assert measures == {key: both[key]}
