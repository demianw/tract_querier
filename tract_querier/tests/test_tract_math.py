#!/usr/bin/env python
# -*- coding: utf-8 -*-

import re

import nibabel
import numpy

from tract_querier.tests import datasets
from tract_querier.tract_math import tract_operations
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


def test_tract_mask_rounds_to_nearest_voxel():
    image = nibabel.Nifti1Image(numpy.zeros((4, 4, 4)), numpy.eye(4))
    # The 2.5 tie is deliberate: np.round rounds half to even, as compute_tract_label_indices does.
    tractography = Tractography([numpy.array([[.7, 1.2, 2.6], [2.4, 2.5, .3]])])
    expected = numpy.zeros((4, 4, 4))
    expected[1, 1, 3] = expected[2, 2, 0] = 1

    mask = tract_operations.tract_mask(image, tractography)
    numpy.testing.assert_array_equal(mask, expected)
    probability_map = tract_operations.tract_probability_map(image, tractography)
    numpy.testing.assert_array_equal(probability_map, expected)
