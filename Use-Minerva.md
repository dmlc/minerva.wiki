# Use Minerva

## Prerequisite
Build and install Minerva and Owl (strongly recommended) as in **[[Install Minerva|Install-Minerva]]**

## First lesson
Enter `./run_owl_shell.sh` in Minerva's root directory. And enter:
```python
>>> x = owl.ones([10, 5])
>>> y = owl.ones([10, 5])
>>> z = x + y
>>> z.to_numpy()
```
The result will be a 10x5 array filled by value 2. Minerva supports many ndarray operations, please see the API [document]() for more information.

## Running apps

There are two ways to use Minerva: writing C++ code or Python code. Python binding is preferred since we provide easy interaction with NumPy.

We have implemented several applications in Minerva including ImageNet training and MNIST training. After you have built Minerva, you can run both C++ and Python codes.

The Python applications are located in `minerva/owl/apps`. After you have built Minerva, you can run the applications with `python {app}.py`.

The source code for C++ applications are located in `minerva/apps` and the compiled executables are located in `minerva/release/apps`. You can run the executables directly.

The MNIST training data can be downloaded in: http://pan.baidu.com/s/1ntsQs0x

## Writing your own app

Minerva allows you to write you own code for machine learning, using a matrix interface just like Matlab or NumPy. You can use C++ or Python, whichever you prefer. The C++ and Python interface are quite similar. With Python, you can load data with NumPy and use it in Minerva, or you can convert Minerva NArrays into NumPy array and plot/print it with the tools provided in NumPy.

The NArray interface provided by Minerva is very intuitive. If you are familiar with either one of the matrix programming tools such as Matlab or NumPy, it should be very easy to get started with Minerva. More detailed documents will be available soon.

Minerva allows you to use multiple GPUs at the same time. By using the `set_device` function, you can specify which device you want the operation to run on. Once set, all the operations/statements that follow will be performed on this device. This simple primitive will give you flexibility to parallelize on multiple devices (either CPU or GPU).

Minerva uses `lazy evaluation`, meaning that the operations are carried out only when necessary. For example, when you write `c = a + b`, the matrix addition will not be performed immediately. Instead, a dependency graph is constructed internally to track the dependency relationship. Once you try to evaluate the matrix `c`, either by printing some of its elements, or calling `c.WaitForEval()`, Minerva will lookup the dependency graph and carry out all computations specified by the graph. In this way, you can "push" multiple operations to different devices, and then trigger the evaluation on both devices at the same time. This is how multi-GPU programming is done in Minerva. Please refer to the code to get more details.

## Integrating with PS

With the help of Parameter Servers, Minerva can provide efficient distributed machine learning. Detailed instructions for using PS can be found here: **[[Integrate with PS|Integrate-with-PS]]**