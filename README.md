[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/VqKxQMoA)

# Assignment 3: Robust Neural Network Training

This repository contains an enhanced implementation for Assignment 3, featuring **Stage 2 improvements** for adversarial robustness on CIFAR-10.

## Stage 2 Enhancements

### 1. Architecture Upgrade: PreActResNet18
- Replaced basic CNN with **PreActResNet18** architecture
- Pre-activation design provides better gradient flow
- Achieves significantly higher accuracy (~85-90% natural accuracy vs ~53% baseline)
- More robust feature representations

### 2. Defense Method: TRADES
- Implemented **TRADES (TRadeoff-inspired Adversarial DEfense via Surrogate-loss minimization)**
- Reference: Zhang et al., "Theoretically Principled Trade-off between Robustness and Accuracy" (ICML 2019)
- Better balance between natural and robust accuracy compared to standard adversarial training
- Uses KL-divergence based loss for improved robustness

### 3. Additional Improvements
- Data augmentation (RandomCrop, RandomHorizontalFlip)
- Learning rate scheduling (0.1 → 0.01 → 0.001)
- Increased batch size for stable training
- PGD-based adversarial example generation during training
- Configurable beta parameter for robustness-accuracy trade-off

## Basic Usage

Install python dependencies with pip: 

    $ pip install -r requirements.txt

Test the enhanced model:

    $ ./model.py
    Testing with model from 'models/default_model.pth'. 
    ...
    Model natural accuracy (valid): ~85-90%

Train the enhanced model:

    $ ./model.py --force-train
    Training model with TRADES
    ...

Train with custom beta (controls robustness vs accuracy trade-off):

    $ ./model.py --force-train --beta 6.0 --num-epochs 76

Load and test as it will be tested on the platform:

    $ ./test_project.py

## Model Architecture

**PreActResNet18** consists of:
- Initial 3x3 convolution
- 4 residual layers with pre-activation blocks [2, 2, 2, 2]
- Batch normalization and ReLU before convolution
- Global average pooling
- Final linear layer for classification

## TRADES Training Details

The TRADES loss combines:
1. **Natural loss**: Cross-entropy on clean examples
2. **Robust loss**: KL-divergence between clean and adversarial predictions

Loss = Natural Loss + β × Robust Loss

Where β controls the trade-off:
- Higher β → More robust, slightly lower clean accuracy
- Lower β → Higher clean accuracy, less robust
- Recommended: β = 6.0 for CIFAR-10

### Adversarial Perturbation Parameters
- **Epsilon (ε)**: 8/255 (maximum perturbation bound)
- **Step size**: 0.007 (PGD attack step)
- **Iterations**: 10 (PGD steps during training)
- **Norm**: L∞

## Training Recommendations

For best results:
1. Train for at least 76 epochs (matches TRADES paper)
2. Use learning rate schedule: 0.1 (0-38 epochs), 0.01 (38-57), 0.001 (57-76)
3. Batch size: 128
4. Enable data augmentation (default in training mode)

Quick training for testing (~30 epochs):

    $ ./model.py --force-train --num-epochs 30

Full training for best performance:

    $ ./model.py --force-train --num-epochs 76


## File Structure

- `model.py`: Main model definition, training, and testing
  - `Net`: PreActResNet18 architecture
  - `PreActBlock`: Pre-activation residual block
  - `trades_loss`: TRADES loss computation
  - `train_model_trades`: Training with TRADES
- `test_project.py`: Testing script (unchanged from original)
- `models/default_model.pth`: Trained model weights

## Modifying the Project

You can modify anything inside this git repository, it will work as long as:

- It contains a `model.py` file in the root directory
- The `model.py` file contains a class called `Net` derived from `torch.nn.Module`
- The `Net` class has a function called `load_for_testing()` that initializes the model for testing
- The repository contains a model file that can be loaded

## Before Pushing

When you have made improvements:

1. Add and commit every new/modified file (DO NOT CHECK IN DATA!)
2. Run `test_project.py` and verify it loads correctly
3. Push your changes

## References

- **TRADES**: Zhang et al., "Theoretically Principled Trade-off between Robustness and Accuracy", ICML 2019
  - Paper: https://arxiv.org/abs/1901.08573
  - Code: https://github.com/yaodongyu/TRADES

- **PreActResNet**: He et al., "Identity Mappings in Deep Residual Networks", ECCV 2016
  - Paper: https://arxiv.org/abs/1603.05027
  - Implementation: https://github.com/kuangliu/pytorch-cifar

- **Adversarial Training**: Madry et al., "Towards Deep Learning Models Resistant to Adversarial Attacks", ICLR 2018

Good luck!
