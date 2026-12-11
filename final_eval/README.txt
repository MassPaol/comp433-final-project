COMP 433 - Final Project Evaluation Splits

These fixed splits are shared by Challenge 1 and Challenge 2.

Each of the 50 instances contains:
- Two CIFAR-10 classes.
- 50 training images per class (100 in total), from the official training set.
- All 1,000 test images per selected class (2,000 in total), from the official test set.
- A fixed mapping from the two original class IDs to labels 0 and 1.

Unzip the archive and place your evaluation notebook or script INSIDE the
extracted COMP433-Final-Project-Splits-2026 folder. Run it from that folder so
Python can import load_final_splits. The JSON files define the exact examples;
the helper loads the corresponding CIFAR-10 images using torchvision. The final_splits.npz file contains the same indices in NumPy
format (load with allow_pickle=False). Image data is not duplicated in this zip.

Example, using the transforms from your chosen method:

    from load_final_splits import make_loaders

    train_loader, test_loader, info = make_loaders(
        instance=1,
        train_transform=transform_train,
        test_transform=transform_test,
        batch_size=32,
    )
    print(info["class_names"], info["label_mapping"])

Use the supplied project testbed's train and test functions, or your own code.
Reinitialize your method for each instance. For Challenge 2, restart from the
same allowed pretrained checkpoint for each instance; do not carry fine-tuned
parameters across instances. Each task's training data is limited to its 100
provided images. Do not use the final test data to tune methods or hyperparameters.
Finalize those choices using your development evaluation before running these splits.

Report each instance's test accuracy and the mean and standard deviation across
the 50 instances, separately for the two challenges. Also report training and
inference time. For a slow Challenge 2 method, you may evaluate fewer instances, aiming for
at least 20. Use the first instances in order and state exactly which were evaluated.

The train and test indices refer to different dataset partitions. A numeric
index appearing in both lists does not identify the same image.

CIFAR-10 source:
https://www.cs.toronto.edu/~kriz/cifar.html

The existing project rules about external data and pretrained models still apply.
