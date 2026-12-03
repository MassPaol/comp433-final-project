# Literature review: Ryan's part (DRAFT)

Covers: C1 small CNN from scratch, C2 fine-tuning a pretrained ViT.
Status: draft paragraphs + source list. Every source here is something the method actually used (from
the C1 and C2 source logs). Verify each reference's details (authors, title, venue, year, pages)
against the paper before it goes into the report. Reference format: the plainnat style Massimo and
Ammar use in the report.

---

## C1

A convolutional network builds two useful assumptions into its design. Nearby pixels belong together,
and an object looks the same wherever it appears in the image. This built-in knowledge is what lets a
small CNN learn from few images, while a ViT has to learn it from data (Dosovitskiy et al., 2021). We
based our networks on two classic designs, the stacks of small 3×3 convolutions used in VGG (Simonyan &
Zisserman, 2015), and the small ResNets that He et al. (2016) trained on CIFAR-10. We also compared
batch normalization (Ioffe & Szegedy, 2015) with group normalization (Wu & He, 2018), which does not
depend on the other images in the batch and so may suit our small batches of 25 images.

With only 100 images, any of these networks can memorize the training set within a few epochs, so the
main question is how to stop that. The usual answer is data augmentation, which shows the network
changed copies of each image. Beyond the standard random crop and flip, Cutout hides a random square
of the image (DeVries & Taylor, 2017), mixup trains on blends of two images and their labels (Zhang et
al., 2018), CutMix pastes a patch of one image into another and mixes the labels by area (Yun et al.,
2019), and RandAugment applies a few random image changes controlled by a single strength setting
(Cubuk et al., 2020). Label smoothing makes the network less sure of its own training labels (Szegedy
et al., 2016). On the training side, we compared a cosine learning-rate schedule (Loshchilov & Hutter,
2017) with the one-cycle schedule (Smith & Topin, 2019), and tried averaging the predictions of several
independently trained networks (Lakshminarayanan et al., 2017). We chose these because most of them
were tested on CIFAR-10, and each one fights overfitting in a different way.

## C2

Fine-tuning goes a step beyond frozen features and PEFT, because some or all of the pretrained network's own
weights are also updated on the new task. Howard and Ruder (2018) showed that the way this is done
matters. They introduced two ideas for it, unfreezing the last layers first and giving each layer its own learning rate. Bao et al. (2022) used a version of the second idea, layer-wise learning-rate decay,
where layers closer to the input change more slowly, to fine-tune vision transformers. Kumar et al.
(2022) found a problem with the simplest approach. When a new, random head is trained together with
the rest of the network, the lower layers change while the head is still poor, which distorts the
pretrained features. They recommend LP-FT, which first trains a linear head on the frozen features (a linear probe) and then fine-tunes starting from that head.

Kumar et al. studied test data that looks different from the training data, while in our setting the
training and validation images come from the same classes and there are only 100 of them. So it was
not clear whether fine-tuning would help at all or simply overfit. We tested the ideas above (how many
layers to unfreeze, separate learning rates and LP-FT) on the testbed's ViT-Tiny (Steiner et al.,
2022), together with drop-path, which randomly skips whole blocks during training (Huang et al.,
2016), and the augmentations from Challenge 1.

---

## Sources

Already in the report's reference list (other members): Dosovitskiy et al. 2021; He et al. 2016;
Steiner et al. 2022. Already in the "Ryan:" group drafted for the C2 section (`c2/finetune/REPORT.md`):
Bao et al. 2022; Cubuk et al. 2020; Howard & Ruder 2018; Huang et al. 2016; Kumar et al. 2022;
Szegedy et al. 2016; Zhang et al. 2018.

New (C1), to add to the "Ryan:" group:

Terrance DeVries and Graham W. Taylor. Improved regularization of convolutional neural networks with cutout. arXiv preprint arXiv:1708.04552, 2017.

Sergey Ioffe and Christian Szegedy. Batch normalization: Accelerating deep network training by reducing internal covariate shift. In Proceedings of the 32nd International Conference on Machine Learning (ICML), volume 37 of PMLR, pages 448–456, 2015.

Balaji Lakshminarayanan, Alexander Pritzel, and Charles Blundell. Simple and scalable predictive uncertainty estimation using deep ensembles. In Advances in Neural Information Processing Systems 30, pages 6402–6413, 2017.

Ilya Loshchilov and Frank Hutter. SGDR: Stochastic gradient descent with warm restarts. In International Conference on Learning Representations (ICLR), 2017.

Karen Simonyan and Andrew Zisserman. Very deep convolutional networks for large-scale image recognition. In International Conference on Learning Representations (ICLR), 2015.

Leslie N. Smith and Nicholay Topin. Super-convergence: Very fast training of neural networks using large learning rates. In Artificial Intelligence and Machine Learning for Multi-Domain Operations Applications, volume 11006 of Proceedings of SPIE, 2019.

Yuxin Wu and Kaiming He. Group normalization. In Proceedings of the European Conference on Computer Vision (ECCV), pages 3–19, 2018.

Sangdoo Yun, Dongyoon Han, Seong Joon Oh, Sanghyuk Chun, Junsuk Choe, and Youngjoon Yoo. CutMix: Regularization strategy to train strong classifiers with localizable features. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pages 6023–6032, 2019.
