# Walkthrough: Training AlexNet on ImageNet using Minerva's owl.net Package

Contents:
* [[About Minerva owl.net|Walkthrough:-AlexNet#about-minerva-owl.net]]
* [[About ImageNet|Walkthrough:-AlexNet#about-imagenet]]
* [[About AlexNet|Walkthrough:-AlexNet#about-alexnet]]
* [[Training AlexNet using Minerva|Walkthrough:-AlexNet#train-alexnet-using-minerva]]
* [[Multi-view classification using AlexNet|Walkthrough:-AlexNet#multiview-test]]
* [[Using AlexNet to extract feature|Walkthrough:-AlexNet#feature-extractor]]

***
## About Minerva owl.net
owl.net is a DNN training framework build on Minerva's python interface owl. The main purposes of this package are: 1) Providing a simple way for Minerva users to train deep neural network for computer vision problems. 2) Providing a prototype about how to build user applications utilizing the advantages of Minerva.

We borrow [Caffe's](https://github.com/BVLC/caffe) well-defined network and solver configure file format but the execution is conducted in Minerva engine. It's a showcase of Minerva's flexibile interface (building Caffe's main functionality in several hundreds of lines) and computation efficiency (Multi-GPU training). 

***
## About ImageNet
If you are not familiar with ImageNet Large Scale Visual Recognition Challenge, please see [here](http://image-net.org/challenges/LSVRC/2012/index). The classification task contains 1.28 million images belong to 1000 classes. 
### Data Preparation
To make IO efficient, we recommend transfer the original image into LMDB after you download the dataset. We could use the [tool](https://github.com/BVLC/caffe/blob/master/examples/imagenet/create_imagenet.sh) provided by Caffe to do the convertion.
After converting the images, we need to compute the mean value of each pixel among the dataset. When training, mean values are subtracted from the image to produce a zero-mean input. Mean_file for ILSVRC12 can be downloaded by the [script](https://github.com/BVLC/caffe/blob/master/data/ilsvrc12/get_ilsvrc_aux.sh) provided by Caffe. 

***
## About AlexNet
In ILSVRC2012, [AlexNet](http://www.cs.toronto.edu/~fritz/absps/imagenet.pdf) was proposed. It's the winning model of ILSVRC2012 classification task and it achieved a large accuracy margin compared with the non-DNN methods. It contains 5 convolutional layers and 3 fully-connected layers. During training, some randomness is introduced in the data augmentation process and dropout layer. Those details are defined in the [configure file](https://github.com/BVLC/caffe/blob/master/models/bvlc_alexnet/train_val.prototxt) provided by Caffe. Note that currently we don't support convolutions with more than one group, for one GPU released recently has enough RAM to hold the whole model.

***
## Training AlexNet using Minerva
We implemented the DNN training logic in [trainer.py](https://github.com/dmlc/minerva/blob/master/owl/owl/net/trainer.py), user need to define the training parameters in solver file.

### Define Solver File
The information need to be oassed through solver are:
	* network configuration file
	* snapshot saving directory
	* max iteration
	* testing interval
	* test interation
	* snapshot saving interval
	* learning rate tuning strategy
	* momentun
	* weight decay






