//
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//

#ifndef HIP_DIALECT_GGML_IR_GGMLENUMS_TD
#define HIP_DIALECT_GGML_IR_GGMLENUMS_TD

include "mlir/IR/EnumAttr.td"

/// One value of a GGML enumeration, and what the dialect calls it.
///
/// GGML's number is not the dialect's -- `GGML_PREC_F32` is ten and the
/// dialect's `f32` is one -- so each case says both: `ggmlValue` is the number
/// GGML stores in `op_params`, `ggml` the enumerator that number is.
class Ggml_EnumCase<string symbol, int value, string spelling, string ggml,
                    int ggmlValue_>
    : I32EnumAttrCase<symbol, value, spelling> {
  string ggmlEnumerator = ggml;
  int ggmlValue = ggmlValue_;
}

/// A dialect enumeration the capture reads out of GGML. `ggmlSpelling` is
/// the function that names a value; one this does not list is refused.
class Ggml_GgmlEnum<string name, string summary, list<Ggml_EnumCase> cases,
                    string spelling>
    : I32EnumAttr<name, summary, cases> {
  string ggmlSpelling = spelling;
}

/// The least precision an operation may accumulate its results in
/// (ggml_prec_set_acc): f32 requires F32; each other one allows itself and
/// every precision GGML ranks above it. Every ggml_prec is one, as GGML takes
/// any of them.
def Ggml_ComputePrecisionDefault :
    Ggml_EnumCase<"Default", 0, "default", "GGML_PREC_UNDEFINED", 0>;
def Ggml_ComputePrecisionF32 : Ggml_EnumCase<"F32", 1, "f32", "GGML_PREC_F32", 10>;
def Ggml_ComputePrecisionBF16 :
    Ggml_EnumCase<"BF16", 2, "bf16", "GGML_PREC_BF16", 15>;
def Ggml_ComputePrecisionF16 : Ggml_EnumCase<"F16", 3, "f16", "GGML_PREC_F16", 20>;
def Ggml_ComputePrecisionQ8 : Ggml_EnumCase<"Q8", 4, "q8", "GGML_PREC_Q8", 30>;
def Ggml_ComputePrecisionQ4 : Ggml_EnumCase<"Q4", 5, "q4", "GGML_PREC_Q4", 40>;

def Ggml_ComputePrecision : Ggml_GgmlEnum<
    "ComputePrecision", "requested computation precision",
    [Ggml_ComputePrecisionDefault, Ggml_ComputePrecisionF32,
     Ggml_ComputePrecisionBF16, Ggml_ComputePrecisionF16,
     Ggml_ComputePrecisionQ8, Ggml_ComputePrecisionQ4],
    "compute_precision_name"> {
  let cppNamespace = "::mlir::ggml";
  let genSpecializedAttr = 0;
}

/// The least precision an operation may convert a source's data to before
/// it reads it (ggml_prec_set_src): f32 keeps F32, bf16 allows BF16, f16
/// F16 (or BF16), q8 8-bit quantizations, q4 also 4-bit ones.
def Ggml_SourcePrecisionDefault :
    Ggml_EnumCase<"Default", 0, "default", "GGML_PREC_UNDEFINED", 0>;
def Ggml_SourcePrecisionF32 : Ggml_EnumCase<"F32", 1, "f32", "GGML_PREC_F32", 10>;
def Ggml_SourcePrecisionBF16 :
    Ggml_EnumCase<"BF16", 2, "bf16", "GGML_PREC_BF16", 15>;
def Ggml_SourcePrecisionF16 : Ggml_EnumCase<"F16", 3, "f16", "GGML_PREC_F16", 20>;
def Ggml_SourcePrecisionQ8 : Ggml_EnumCase<"Q8", 4, "q8", "GGML_PREC_Q8", 30>;
def Ggml_SourcePrecisionQ4 : Ggml_EnumCase<"Q4", 5, "q4", "GGML_PREC_Q4", 40>;

def Ggml_SourcePrecision : Ggml_GgmlEnum<
    "SourcePrecision", "least precision a source may be converted to",
    [Ggml_SourcePrecisionDefault, Ggml_SourcePrecisionF32,
     Ggml_SourcePrecisionBF16, Ggml_SourcePrecisionF16, Ggml_SourcePrecisionQ8,
     Ggml_SourcePrecisionQ4],
    "source_precision_name"> {
  let cppNamespace = "::mlir::ggml";
  let genSpecializedAttr = 0;
}

def Ggml_RopeModeNormal : Ggml_EnumCase<"Normal", 0, "normal", "GGML_ROPE_TYPE_NORMAL", 0>;
def Ggml_RopeModeNeox : Ggml_EnumCase<"Neox", 1, "neox", "GGML_ROPE_TYPE_NEOX", 2>;
def Ggml_RopeModeMrope : Ggml_EnumCase<"Mrope", 2, "mrope", "GGML_ROPE_TYPE_MROPE", 8>;
def Ggml_RopeModeVision : Ggml_EnumCase<"Vision", 3, "vision", "GGML_ROPE_TYPE_VISION", 24>;
def Ggml_RopeModeImrope : Ggml_EnumCase<"Imrope", 4, "imrope", "GGML_ROPE_TYPE_IMROPE", 40>;

def Ggml_RopeMode : Ggml_GgmlEnum<
    "RopeMode", "rotary embedding layout",
    [Ggml_RopeModeNormal, Ggml_RopeModeNeox, Ggml_RopeModeMrope,
     Ggml_RopeModeVision, Ggml_RopeModeImrope], "rope_mode_name"> {
  let cppNamespace = "::mlir::ggml";
  let genSpecializedAttr = 0;
}

def Ggml_GluKindReglu : Ggml_EnumCase<"Reglu", 0, "reglu", "GGML_GLU_OP_REGLU", 0>;
def Ggml_GluKindGeglu : Ggml_EnumCase<"Geglu", 1, "geglu", "GGML_GLU_OP_GEGLU", 1>;
def Ggml_GluKindSwiglu : Ggml_EnumCase<"Swiglu", 2, "swiglu", "GGML_GLU_OP_SWIGLU", 2>;
def Ggml_GluKindSwigluOai :
    Ggml_EnumCase<"SwigluOai", 3, "swiglu_oai", "GGML_GLU_OP_SWIGLU_OAI", 3>;
def Ggml_GluKindGegluErf :
    Ggml_EnumCase<"GegluErf", 4, "geglu_erf", "GGML_GLU_OP_GEGLU_ERF", 4>;
def Ggml_GluKindGegluQuick :
    Ggml_EnumCase<"GegluQuick", 5, "geglu_quick", "GGML_GLU_OP_GEGLU_QUICK", 5>;

def Ggml_GluKind : Ggml_GgmlEnum<
    "GluKind", "gated linear-unit activation",
    [Ggml_GluKindReglu, Ggml_GluKindGeglu, Ggml_GluKindSwiglu,
     Ggml_GluKindSwigluOai, Ggml_GluKindGegluErf,
     Ggml_GluKindGegluQuick], "glu_kind_name"> {
  let cppNamespace = "::mlir::ggml";
  let genSpecializedAttr = 0;
}

def Ggml_SortOrderAscending :
    Ggml_EnumCase<"Ascending", 0, "ascending", "GGML_SORT_ORDER_ASC", 0>;
def Ggml_SortOrderDescending :
    Ggml_EnumCase<"Descending", 1, "descending", "GGML_SORT_ORDER_DESC", 1>;

def Ggml_SortOrder : Ggml_GgmlEnum<
    "SortOrder", "ordering of indices produced by a sort",
    [Ggml_SortOrderAscending, Ggml_SortOrderDescending], "sort_order_name"> {
  let cppNamespace = "::mlir::ggml";
  let genSpecializedAttr = 0;
}

def Ggml_UnaryKindAbs :
    Ggml_EnumCase<"Abs", 0, "abs", "GGML_UNARY_OP_ABS", 0>;
def Ggml_UnaryKindSign :
    Ggml_EnumCase<"Sign", 1, "sign", "GGML_UNARY_OP_SGN", 1>;
def Ggml_UnaryKindNegate :
    Ggml_EnumCase<"Negate", 2, "negate", "GGML_UNARY_OP_NEG", 2>;
def Ggml_UnaryKindStep :
    Ggml_EnumCase<"Step", 3, "step", "GGML_UNARY_OP_STEP", 3>;
def Ggml_UnaryKindTanh :
    Ggml_EnumCase<"Tanh", 4, "tanh", "GGML_UNARY_OP_TANH", 4>;
def Ggml_UnaryKindElu :
    Ggml_EnumCase<"Elu", 5, "elu", "GGML_UNARY_OP_ELU", 5>;
def Ggml_UnaryKindRelu :
    Ggml_EnumCase<"Relu", 6, "relu", "GGML_UNARY_OP_RELU", 6>;
def Ggml_UnaryKindSigmoid :
    Ggml_EnumCase<"Sigmoid", 7, "sigmoid", "GGML_UNARY_OP_SIGMOID", 7>;
def Ggml_UnaryKindGelu :
    Ggml_EnumCase<"Gelu", 8, "gelu", "GGML_UNARY_OP_GELU", 8>;
def Ggml_UnaryKindGeluQuick :
    Ggml_EnumCase<"GeluQuick", 9, "gelu_quick", "GGML_UNARY_OP_GELU_QUICK", 9>;
def Ggml_UnaryKindSilu :
    Ggml_EnumCase<"Silu", 10, "silu", "GGML_UNARY_OP_SILU", 10>;
def Ggml_UnaryKindHardSwish :
    Ggml_EnumCase<"HardSwish", 11, "hard_swish", "GGML_UNARY_OP_HARDSWISH", 11>;
def Ggml_UnaryKindHardSigmoid :
    Ggml_EnumCase<"HardSigmoid", 12, "hard_sigmoid", "GGML_UNARY_OP_HARDSIGMOID", 12>;
def Ggml_UnaryKindExp :
    Ggml_EnumCase<"Exp", 13, "exp", "GGML_UNARY_OP_EXP", 13>;
def Ggml_UnaryKindExpm1 :
    Ggml_EnumCase<"Expm1", 14, "expm1", "GGML_UNARY_OP_EXPM1", 14>;
def Ggml_UnaryKindSoftplus :
    Ggml_EnumCase<"Softplus", 15, "softplus", "GGML_UNARY_OP_SOFTPLUS", 15>;
def Ggml_UnaryKindGeluErf :
    Ggml_EnumCase<"GeluErf", 16, "gelu_erf", "GGML_UNARY_OP_GELU_ERF", 16>;
def Ggml_UnaryKindFloor :
    Ggml_EnumCase<"Floor", 18, "floor", "GGML_UNARY_OP_FLOOR", 18>;
def Ggml_UnaryKindCeil :
    Ggml_EnumCase<"Ceil", 19, "ceil", "GGML_UNARY_OP_CEIL", 19>;
def Ggml_UnaryKindRound :
    Ggml_EnumCase<"Round", 20, "round", "GGML_UNARY_OP_ROUND", 20>;
def Ggml_UnaryKindTrunc :
    Ggml_EnumCase<"Trunc", 21, "trunc", "GGML_UNARY_OP_TRUNC", 21>;

// XIELU is left out: its coefficients are op_params the operation does not
// hold, so a graph that uses it is refused.
def Ggml_UnaryKind : Ggml_GgmlEnum<
    "UnaryKind", "elementwise unary function",
    [Ggml_UnaryKindAbs, Ggml_UnaryKindSign, Ggml_UnaryKindNegate,
     Ggml_UnaryKindStep, Ggml_UnaryKindTanh, Ggml_UnaryKindElu,
     Ggml_UnaryKindRelu, Ggml_UnaryKindSigmoid, Ggml_UnaryKindGelu,
     Ggml_UnaryKindGeluQuick, Ggml_UnaryKindSilu, Ggml_UnaryKindHardSwish,
     Ggml_UnaryKindHardSigmoid, Ggml_UnaryKindExp, Ggml_UnaryKindExpm1,
     Ggml_UnaryKindSoftplus, Ggml_UnaryKindGeluErf, Ggml_UnaryKindFloor,
     Ggml_UnaryKindCeil, Ggml_UnaryKindRound, Ggml_UnaryKindTrunc], "unary_kind_name"> {
  let cppNamespace = "::mlir::ggml";
  let genSpecializedAttr = 0;
}

def Ggml_PoolKindMaximum :
    Ggml_EnumCase<"Maximum", 0, "maximum", "GGML_OP_POOL_MAX", 0>;
def Ggml_PoolKindAverage :
    Ggml_EnumCase<"Average", 1, "average", "GGML_OP_POOL_AVG", 1>;

def Ggml_PoolKind : Ggml_GgmlEnum<
    "PoolKind", "reduction of a pooling window",
    [Ggml_PoolKindMaximum, Ggml_PoolKindAverage], "pool_kind_name"> {
  let cppNamespace = "::mlir::ggml";
  let genSpecializedAttr = 0;
}

#endif // HIP_DIALECT_GGML_IR_GGMLENUMS_TD
