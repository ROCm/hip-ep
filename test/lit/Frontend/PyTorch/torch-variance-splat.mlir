module {
  func.func @main() -> (!torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>) {
    %input = torch.vtensor.literal(dense<3.000000e+00> : tensor<2x4xf32>) : !torch.vtensor<[2,4],f32>
    %axis = torch.constant.int 1
    %axes = torch.prim.ListConstruct %axis : (!torch.int) -> !torch.list<int>
    %correction = torch.constant.int 1
    %keep = torch.constant.bool false
    %var = torch.aten.var.correction %input, %axes, %correction, %keep : !torch.vtensor<[2,4],f32>, !torch.list<int>, !torch.int, !torch.bool -> !torch.vtensor<[2],f32>
    %var2, %mean = torch.aten.var_mean.correction %input, %axes, %correction, %keep : !torch.vtensor<[2,4],f32>, !torch.list<int>, !torch.int, !torch.bool -> !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>
    return %var, %var2, %mean : !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32>
  }
}
