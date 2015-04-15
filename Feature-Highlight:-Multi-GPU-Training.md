# Feature Highlight: Multi-GPU Training

# Device
In Minerva, `device` is a concept for any computing resource in Minerva. Normally, `device` is CPU, GPU#0, GPU#1, etc. But in Minerva's design, `device` could beyond the limitation of single computing resource. For example, one could write a `device` for hybrid use of CPU and GPU or even on multiple machine. Although, currently, we only use `device` to represent single GPU or CPU, it is easy to be extended in the future.

Minerva exposes two kinds of interfaces for creating/switching `device`s. In `c++`:
```c++
uint64_t DeviceManager::CreateCpuDevice();
uint64_t DeviceManager::CreateGpuDevice(int);
voi
```