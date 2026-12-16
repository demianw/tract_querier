#!/usr/bin/env python
# -*- coding: utf-8 -*-

import re

import pytest

from tract_querier.tests import datasets


def test_help_option(script_runner):
    ret = script_runner.run(["tract_math", "--help"])
    assert ret.success


def test_tract_math_skips_active_array_names(script_runner, tmp_path):
    import numpy as np
    from tract_querier.tractography import Tractography
    vtkInterface = pytest.importorskip('tract_querier.tractography.vtkInterface')

    rng = np.random.default_rng(0)
    lengths = (5, 7)
    tract_file = str(tmp_path / 'tracts.vtk')
    vtkInterface.tractography_to_vtk_file(tract_file, Tractography(
        [rng.random((n, 3)) for n in lengths],
        {'FA': [rng.random((n, 1)) for n in lengths], 'ActiveScalars': 'FA'}
    ))

    for operation in (["tract_dump"], ["scalar_compute_most", "all"]):
        ret = script_runner.run(["tract_math", tract_file] + operation)
        assert ret.success, ret.stderr


def test_tract_math_count(script_runner):
    test_data = datasets.TestDataSet()
    tract_file = test_data.files["tract_file"]
    ret = script_runner.run(["tract_math", tract_file, "count"])
    assert re.search('[^0-9]6783[^0-9]', ret.stdout) is not None
    assert ret.success
