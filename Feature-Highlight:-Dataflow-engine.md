# Motivation

Minerva's design goal is to offer users more flexibility and yet preserve the efficiency during runtime. Therefore, Minerva decides to provide the numpy-like `NArray` interface for user to write any kind of algorithm as they wish (hopefully). We directly map these `NArray` operators to efficient CPU and GPU kernels which meets the basic requirements of speed as many other tools outside did. But this is far from perfect. In fact, there are lots of parallelisms within the algorithm structure which a tool could utilize to further speed up the algorithm

## Example of Parallelism
Consider the back propagation of a multi-layer perception below (written in Minerva's `owl` package and the complete example is in [mnist_mlp.py](https://github.com/minerva-developers/minerva/blob/master/owl/apps/mnist/mnist_mlp.py)).

```python
# bp
s2 = self.w2.trans() * s3
# grad
gw2 = s3 * a2.trans() / num_samples
gb2 = s3.sum(1) / num_samples
```

Line `s2 = self.w2.trans() * s3` is to calculate the error of hidden layer by backpropagating from the classifier layer. Line `gw2 = s3 * a2.trans() / num_samples` and `gb2 = s3.sum(1) / num_samples` are calculating the gradient of the weight and bias respectively. 

Not that the **data dependencies** among those `NArray`s are as follows:

* `s2` -> {`w2`, `s3`}
* `gw2` -> {`s3`, `a2`}
* `gb2` -> {`s3`}

Therefore, `s2`, `gw2` and `gb2` are **independent** and thus could be executed in paralellel without any worry about data race issues.

# Dataflow representation
By this observation, Minerva tries to extract these data dependencies automatically. And we try to keep this transparent for users as much as possible so that you could write your program as usual.

The idea is to *peek into the future*. For the above example, if when `s2 = self.w2.trans() * s3` is executed, we could know in advance that there will be two independent operations in the following, then they could be executed in the same time. Such fortune-telling technology is called *lazy evaluation*.

Basically, 


_UNDER CONSTRUCTION_