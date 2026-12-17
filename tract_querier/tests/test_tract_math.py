#!/usr/bin/env python
# -*- coding: utf-8 -*-

import csv
import re

import numpy
import pytest

from tract_querier.tensor import scalar_measures
from tract_querier.tract_math import tensor_operations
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


@pytest.mark.parametrize('file_tensors', [
    (('tensor1',), ()),
    ((), ('tensor1',)),
    (('tensor1',), ('tensor2',)),
    (('tensor2',), ('tensor1',)),
])
def test_scalar_compute_most_tractographies_with_and_without_tensor(
    file_tensors, capsys
):
    eigenvalues = numpy.array([3., 1., 1.])
    measure_names = ['FA', 'MD', 'AX', 'RD', 'GA']

    def tractography(tensors):
        tracts = [
            numpy.c_[numpy.arange(n, dtype=float), numpy.zeros(n), numpy.zeros(n)]
            for n in (4, 6)
        ]
        data = {'fa': [numpy.full((len(t), 1), .5) for t in tracts]}
        for tensor in tensors:
            data[tensor] = [
                numpy.tile(numpy.diag(eigenvalues).ravel(), (len(t), 1))
                for t in tracts
            ]
        return Tractography(tracts, data)

    def run(order):
        operations['scalar_compute_most'](
            [(str(i), tractography(file_tensors[i])) for i in order], 'fa'
        )
        return capsys.readouterr().out.strip().splitlines()

    # The header is the one of a single tract carrying all the scalars,
    # whatever the order of the files
    present = [t for t in ('tensor1', 'tensor2') if any(t in f for f in file_tensors)]
    reference = tractography(present)
    for tensor in present:
        reference = tensor_operations.decorate_tract_with_measures(reference, tensor)
    expected_header = ['tract file #'] + list(tensor_operations.compute_all_measures(
        reference,
        ['per tract distance weighted mean %s',
         'per tract distance weighted std %s',
         'tract volume', 'length mean (mm)', 'length std (mm^2)',
         'number of tracts'],
        scalars=['fa'] + [
            '%s_%s' % (m, t) for t in present for m in measure_names],
        resolution=1.
    ).keys())

    lines = run([0, 1])
    assert lines[0].split('\t') == expected_header
    assert run([1, 0])[0].split('\t') == expected_header

    rows = list(csv.DictReader(lines, dialect='excel-tab'))
    assert [row['tract file #'] for row in rows] == ['0', '1']
    fa_tensor = scalar_measures.fractional_anisotropy_from_eigenvalues(eigenvalues)
    for row, tensors in zip(rows, file_tensors):
        assert float(row['per tract distance weighted mean fa']) == .5
        for tensor in present:
            tensor_fa = float(row['per tract distance weighted mean FA_' + tensor])
            if tensor in tensors:
                numpy.testing.assert_allclose(tensor_fa, fa_tensor, rtol=1e-6)
            else:
                assert numpy.isnan(tensor_fa)


@pytest.mark.parametrize('order', [(0, 1), (1, 0)])
def test_scalar_compute_most_all_uses_union_of_scalars(order, capsys):
    file_scalars = [('fa', 'md'), ('fa',)]

    def tractography(scalars):
        tracts = [
            numpy.c_[numpy.arange(n, dtype=float), numpy.zeros(n), numpy.zeros(n)]
            for n in (4, 6)
        ]
        return Tractography(tracts, {
            s: [numpy.full((len(t), 1), .5) for t in tracts] for s in scalars})

    operations['scalar_compute_most'](
        [(str(i), tractography(file_scalars[i])) for i in order], 'all')
    lines = capsys.readouterr().out.strip().splitlines()
    rows = list(csv.DictReader(lines, dialect='excel-tab'))
    assert [row['tract file #'] for row in rows] == ['0', '1']
    assert lines[0].split('\t')[1:3] == [
        'per tract distance weighted mean fa', 'per tract distance weighted mean md']
    for row, i in zip(rows, order):
        assert float(row['per tract distance weighted mean fa']) == .5
        for template in ('mean', 'std'):
            md = float(row['per tract distance weighted %s md' % template])
            assert numpy.isnan(md) == (i == 1)


def test_scalar_compute_most_all_header_independent_of_file_order(capsys):
    def tractography(scalar):
        tracts = [numpy.c_[numpy.arange(4, dtype=float), numpy.zeros(4), numpy.zeros(4)]]
        return Tractography(tracts, {scalar: [numpy.full((4, 1), .5)]})

    headers = []
    for names in (('a', 'b'), ('b', 'a')):
        files = {'a': tractography('fa'), 'b': tractography('md')}
        operations['scalar_compute_most']([(n, files[n]) for n in names], 'all')
        headers.append(capsys.readouterr().out.strip().splitlines()[0])
    assert headers[0] == headers[1]
    assert 'weighted mean fa' in headers[0] and 'weighted mean md' in headers[0]
