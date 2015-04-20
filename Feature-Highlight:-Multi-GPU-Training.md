# Feature Highlight: Multi-GPU Training

## Device
In Minerva, `device` is a concept for any computing resource in Minerva. Normally, `device` is CPU, GPU#0, GPU#1, etc. But in Minerva's design, `device` could beyond the limitation of single computing resource. For example, one could write a `device` for hybrid use of CPU and GPU or even on multiple machine. Although, currently, we only use `device` to represent single GPU or CPU, it is easy to be extended in the future.

## Create/switch Devices
Minerva exposes following interfaces for creating/switching `device`s.
In C++:
```c++
uint64_t MinervaSystem::CreateCpuDevice();
uint64_t MinervaSystem::CreateGpuDevice(int which);
void MinervaSystem::SetDevice(uint64_t devid);
```
In Python:
```python
devid = owl.create_cpu_device()
devid = owl.create_gpu_device(gpuid)
owl.set_device(devid)
```
* *Creation*: The `create_xxx_device` function will return an internal unique id to represent the device.
* *Switch*: The `set_device` function tells Minerva all following computations should be executed on the given device till another `set_device` call. For example,

    ```python
    gpu0 = owl.create_gpu_device(0)
    gpu1 = owl.create_gpu_device(1)
    owl.set_device(gpu0)
    x = owl.zeros([100, 200])
    owl.set_device(gpu1)
    y = owl.zeros([100, 200])
    ```
    , where `x` is created on GPU#0 while `y` is created on GPU#1

## Run codes on multiple GPUs
Let us look at the example again,
```python
gpu0 = owl.create_gpu_device(0)
gpu1 = owl.create_gpu_device(1)
owl.set_device(gpu0)
x = owl.zeros([100, 200])
owl.set_device(gpu1)
y = owl.zeros([100, 200])
```
We now understand that the first `zeros` and the second `zeros` will be executed on different cards, but it seems that the two cards are used one by one but not simultaneously. **How could we utilize multiple GPUs at the same time?**

The answer is *Lazy Evaluation*.

Recall in [[Feature-Highlight:-Dataflow-engine|Feature-Highlight%3A-Dataflow-engine]], we introduce how Minerva parallelizes codes using *lazy evaluation* and *dataflow engine*. In a word, if two operations are independent, they will be executed at the same time. Therefore, in the above example, not only `x` and `y` are created on two cards, but also they are created **concurrently**.

## Training Neural Network using Multiple GPUs
