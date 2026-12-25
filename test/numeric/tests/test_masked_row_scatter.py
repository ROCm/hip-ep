#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Image features scattered over the placeholder tokens of an embedding."""

import numpy as np
import pytest
from onnx import TensorProto, helper

from framework.onnx_utils import make_model_from_nodes

SEQ = 7
HIDDEN = 16
IMAGE_TOKEN = 9


def make_masked_scatter_model(features_shape):
    data = helper.make_tensor_value_info(
        "data", TensorProto.FLOAT16, ["batch", "seq", HIDDEN]
    )
    ids = helper.make_tensor_value_info("ids", TensorProto.INT64, ["ids_batch", "seq"])
    features = helper.make_tensor_value_info(
        "features", TensorProto.FLOAT16, features_shape
    )
    out = helper.make_tensor_value_info(
        "out", TensorProto.FLOAT16, ["batch", "seq", HIDDEN]
    )
    initializers = [
        helper.make_tensor("token", TensorProto.INT64, [], [IMAGE_TOKEN]),
        helper.make_tensor("minus1", TensorProto.INT64, [1], [-1]),
        helper.make_tensor("zero", TensorProto.INT64, [], [0]),
        helper.make_tensor("zero1", TensorProto.INT64, [1], [0]),
    ]
    nodes = [
        helper.make_node("Equal", ["ids", "token"], ["mask"]),
        helper.make_node("Unsqueeze", ["mask", "minus1"], ["mask3"]),
        helper.make_node("Shape", ["data"], ["data_shape"]),
        helper.make_node("Expand", ["mask3", "data_shape"], ["elements"]),
        helper.make_node("NonZero", ["elements"], ["coords"]),
        helper.make_node("Transpose", ["coords"], ["indices"], perm=[1, 0]),
        helper.make_node("Reshape", ["features", "minus1"], ["flat"]),
        helper.make_node("Shape", ["indices"], ["indices_shape"]),
        helper.make_node("Gather", ["indices_shape", "zero"], ["n"]),
        helper.make_node("Unsqueeze", ["n", "zero1"], ["n1"]),
        helper.make_node("Slice", ["flat", "zero1", "n1", "zero1"], ["updates"]),
        helper.make_node("ScatterND", ["data", "indices", "updates"], ["out"]),
    ]
    return make_model_from_nodes(
        nodes, [data, ids, features], [out], initializers, opset=18
    )


def run_and_check(model_runner, model, data, ids, features):
    expected = data.copy()
    mask = np.broadcast_to(ids == IMAGE_TOKEN, data.shape[:2])
    expected[mask] = features.reshape(-1, HIDDEN)[: mask.sum()]
    actual, cpu = model_runner.run_sample(model, [data, ids, features])
    np.testing.assert_array_equal(cpu[0], expected)
    np.testing.assert_array_equal(actual[0], expected)


def make_data(batch):
    shape = (batch, SEQ, HIDDEN)
    return -np.arange(1, np.prod(shape) + 1, dtype=np.float16).reshape(shape)


def make_features(rows):
    shape = (rows, HIDDEN)
    return np.arange(1, np.prod(shape) + 1, dtype=np.float16).reshape(shape)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("selected", ["none", "one", "some", "all"])
@pytest.mark.parametrize("extra_rows", [0, 3])
def test_masked_row_scatter(model_runner, batch, selected, extra_rows):
    ids = np.zeros(batch * SEQ, dtype=np.int64)
    ids[
        {"none": [], "one": [-2], "some": slice(1, None, 2), "all": slice(None)}[
            selected
        ]
    ] = IMAGE_TOKEN
    features = make_features(np.count_nonzero(ids) + extra_rows)
    run_and_check(
        model_runner,
        make_masked_scatter_model(["rows", HIDDEN]),
        make_data(batch),
        ids.reshape(batch, SEQ),
        features,
    )


def test_masked_row_scatter_rank3_features(model_runner):
    ids = np.zeros((2, SEQ), dtype=np.int64)
    ids[0, 1:4] = IMAGE_TOKEN
    ids[1, 2:5] = IMAGE_TOKEN
    run_and_check(
        model_runner,
        make_masked_scatter_model(["images", "tokens", HIDDEN]),
        make_data(2),
        ids,
        make_features(6).reshape(2, 3, HIDDEN),
    )


def test_masked_row_scatter_broadcast_mask(model_runner):
    """One row of ids selects the same tokens in every batch of data."""
    ids = np.zeros((1, SEQ), dtype=np.int64)
    ids[0, [1, 4]] = IMAGE_TOKEN
    run_and_check(
        model_runner,
        make_masked_scatter_model(["rows", HIDDEN]),
        make_data(2),
        ids,
        make_features(4),
    )
