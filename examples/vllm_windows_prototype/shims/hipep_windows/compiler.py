#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""hip-ep's vLLM compiler for a library without the dynamic index_select."""

import torch
import torch.nn.functional as F
from pytorch_hip.vllm.compiler import HipepCompiler


class WindowsCompiler(HipepCompiler):
    def compile(self, graph, example_inputs, compiler_config, compile_range, key=None):
        # index_select(0, positions) is the lookup embedding(positions, table).
        for node in list(graph.graph.nodes):
            if node.target in ("index_select", torch.index_select) and node.args[1] == 0:
                with graph.graph.inserting_before(node):
                    lookup = graph.graph.call_function(
                        F.embedding, (node.args[2], node.args[0])
                    )
                lookup.meta = dict(node.meta)
                node.replace_all_uses_with(lookup)
                graph.graph.erase_node(node)
        graph.recompile()
        return super().compile(
            graph, example_inputs, compiler_config, compile_range, key
        )
