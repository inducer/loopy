from __future__ import annotations


__copyright__ = "Copyright (C) 2012 Andreas Kloeckner"

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

from typing import TYPE_CHECKING, cast

import numpy as np
from constantdict import constantdict

from loopy.diagnostic import LoopyError
from loopy.kernel.function_interface import ScalarCallable
from loopy.types import NumpyType


if TYPE_CHECKING:
    from pymbolic import ArithmeticExpression

    from loopy.translation_unit import CallablesTable


class MakeTupleCallable(ScalarCallable):
    def with_types(self, arg_id_to_dtype, callables_table):
        new_arg_id_to_dtype = constantdict(arg_id_to_dtype).mutate()
        for i in range(len(arg_id_to_dtype)):
            if i in arg_id_to_dtype and arg_id_to_dtype[i] is not None:
                new_arg_id_to_dtype[-i-1] = new_arg_id_to_dtype[i]

        return (self.copy(arg_id_to_dtype=new_arg_id_to_dtype.finish(),
                          name_in_target="loopy_make_tuple"),
                callables_table)

    def with_descrs(self, arg_id_to_descr, callables_table):
        from loopy.kernel.function_interface import ValueArgDescriptor
        new_arg_id_to_descr = {(id, ValueArgDescriptor()):
            (-id-1, ValueArgDescriptor()) for id in arg_id_to_descr}

        return (
                self.copy(arg_id_to_descr=constantdict(new_arg_id_to_descr)),
                callables_table)


class IndexOfCallable(ScalarCallable):
    def with_types(self, arg_id_to_dtype, callables_table):
        new_arg_id_to_dtype = {i: dtype
                               for i, dtype in arg_id_to_dtype.items()
                               if dtype is not None}
        new_arg_id_to_dtype[-1] = NumpyType(np.int32)

        return (self.copy(arg_id_to_dtype=constantdict(new_arg_id_to_dtype)),
                callables_table)

    def emit_call(self, expression_to_code_mapper, expression, target):
        from pymbolic.primitives import Subscript

        if len(expression.parameters) != 1:
            raise LoopyError("%s takes exactly one argument" % self.name)
        arg, = expression.parameters
        if not isinstance(arg, Subscript):
            raise LoopyError(
                    "argument to %s must be a subscript" % self.name)

        ary = expression_to_code_mapper.find_array(arg)

        from loopy.kernel.data import is_image_arg
        if is_image_arg(ary):
            raise LoopyError("%s does not support images" % self.name)

        from loopy.kernel.array import lower_array_access
        from loopy.kernel.layout import (
            LinearCoordinate,
            ScalarLane,
            VectorCoordinate,
            VectorLayout,
            layout_find,
        )
        codegen_state = expression_to_code_mapper.codegen_state
        lowered = lower_array_access(expression_to_code_mapper.kernel,
                ary, tuple(cast("tuple[ArithmeticExpression, ...]",
                                arg.index_tuple)),
                codegen_state.implemented_domain,
                codegen_state.vectorization_info,
                var_subst_map=codegen_state.var_subst_map)

        coord = lowered.coordinate
        lane = None
        if isinstance(coord, VectorCoordinate):
            if isinstance(coord.selection, ScalarLane):
                lane = coord.selection.lane
            coord = coord.child
        if not isinstance(coord, LinearCoordinate):
            raise LoopyError(f"{self.name}: unsupported layout of '{ary.name}'")

        if self.name == "indexof":
            return coord.element_index
        elif self.name == "indexof_vec":
            vec = layout_find(ary.array.layout, VectorLayout)
            if vec is None or lane is None:
                return coord.element_index
            else:
                return coord.element_index*vec.length + lane

        else:
            raise RuntimeError("should not get here")

    def emit_call_insn(self, insn, target, expression_to_code_mapper):
        return self.emit_call(
                expression_to_code_mapper,
                insn.expression,
                target), True


def get_loopy_callables() -> CallablesTable:
    """
    Returns a mapping from function ids to corresponding
    :class:`loopy.kernel.function_interface.InKernelCallable` for functions
    whose interface is provided by :mod:`loopy`. Callables that fall in this
    category are --

    - reductions leading to function calls like ``argmin``, ``argmax``.
    - callables that have a predefined meaning in :mod:`loopy` like
      ``make_tuple``, ``indexof``, ``indexof_vec``.
    """
    return constantdict({
            "make_tuple": MakeTupleCallable(name="make_tuple"),
            "indexof": IndexOfCallable(name="indexof"),
            "indexof_vec": IndexOfCallable(name="indexof_vec"),
            })


# vim: foldmethod=marker
