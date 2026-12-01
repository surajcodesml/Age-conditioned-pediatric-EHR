import torch

props = torch.cuda.get_device_properties(0)
print("Device name:", props.name)
print("gcnArchName:", getattr(props, "gcnArchName", "N/A"))
print("major.minor:", f"{props.major}.{props.minor}")
print("PyTorch HIP architectures:")
import torch.utils.cpp_extension
print("ROCm arch list:", getattr(torch.cuda, "get_arch_list", lambda: "N/A")())
