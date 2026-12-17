#!/usr/bin/env python
# -*- coding: utf-8 -*-

import re

import numpy
import pytest

from tract_querier.tests import datasets
from tract_querier.tract_math import operations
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


def test_scalar_per_tract_mean_std_names_missing_scalar_and_file():
    tracts = [numpy.c_[numpy.arange(n, dtype=float), numpy.zeros((n, 2))] for n in (4, 6)]
    tractography = Tractography(tracts, {'fa': [numpy.full((len(t), 1), .5) for t in tracts]})

    with pytest.raises(ValueError, match="second.trk .*'fa'"):
        operations['scalar_per_tract_mean_std'](
            [('first.trk', tractography), ('second.trk', Tractography(tracts))], 'fa')


def test_scalar_tract_mean_std_names_missing_scalar():
    tracts = [numpy.c_[numpy.arange(n, dtype=float), numpy.zeros((n, 2))] for n in (4, 6)]

    with pytest.raises(ValueError, match="'md'"):
        operations['scalar_tract_mean_std'](Tractography(tracts), 'md')


@pytest.mark.parametrize(
    'operation', ['scalar_tract_median', 'scalar_mean_std', 'scalar_median'])
def test_scalar_operations_name_missing_scalar(operation):
    tracts = [numpy.c_[numpy.arange(n, dtype=float), numpy.zeros((n, 2))] for n in (4, 6)]

    with pytest.raises(ValueError, match="'md'"):
        operations[operation](Tractography(tracts), 'md')
