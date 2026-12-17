module {
  func.func @main(%input: !torch.vtensor<[2,3],i1>) -> (!torch.vtensor<[2],i1>, !torch.vtensor<[],i1>) {
    %axis = torch.constant.int 1
    %keep = torch.constant.bool false
    %dim = torch.aten.all.dim %input, %axis, %keep : !torch.vtensor<[2,3],i1>, !torch.int, !torch.bool -> !torch.vtensor<[2],i1>
    %all = torch.aten.all %input : !torch.vtensor<[2,3],i1> -> !torch.vtensor<[],i1>
    return %dim, %all : !torch.vtensor<[2],i1>, !torch.vtensor<[],i1>
  }
}
