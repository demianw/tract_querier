#!/usr/bin/env python
# -*- coding: utf-8 -*-

import csv
import re

import numpy
import pytest

from tract_querier.tensor import scalar_measures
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


@pytest.mark.parametrize('with_tensor', [(True, False), (False, True)])
def test_scalar_compute_most_tractographies_with_and_without_tensor(
    with_tensor, capsys
):
    eigenvalues = numpy.array([3., 1., 1.])

    def tractography(has_tensor):
        tracts = [
            numpy.c_[numpy.arange(n, dtype=float), numpy.zeros(n), numpy.zeros(n)]
            for n in (4, 6)
        ]
        data = {'fa': [numpy.full((len(t), 1), .5) for t in tracts]}
        if has_tensor:
            data['tensor1'] = [
                numpy.tile(numpy.diag(eigenvalues).ravel(), (len(t), 1))
                for t in tracts
            ]
        return Tractography(tracts, data)

    def run(flags):
        operations['scalar_compute_most'](
            [(str(i), tractography(h)) for i, h in enumerate(flags)], 'fa'
        )
        return capsys.readouterr().out.strip().splitlines()

    lines = run(with_tensor)
    rows = list(csv.DictReader(lines, dialect='excel-tab'))
    # The column order does not depend on the order of the files
    assert run(with_tensor[::-1])[0] == lines[0]

    assert [row['tract file #'] for row in rows] == ['0', '1']
    fa_tensor = scalar_measures.fractional_anisotropy_from_eigenvalues(eigenvalues)
    for row, has_tensor in zip(rows, with_tensor):
        assert float(row['per tract distance weighted mean fa']) == .5
        tensor_fa = float(row['per tract distance weighted mean FA_tensor1'])
        if has_tensor:
            numpy.testing.assert_allclose(tensor_fa, fa_tensor, rtol=1e-6)
        else:
            assert numpy.isnan(tensor_fa)
