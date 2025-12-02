#!/usr/bin/env python3 
import os
import argparse
import torch
import torchvision
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data
import torchvision.transforms as transforms

use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")

valid_size = 1024
batch_size = 128  # Increased for better training


# PreActResNet architecture for CIFAR-10
# Based on: https://github.com/kuangliu/pytorch-cifar
# This architecture is much more robust and achieves higher accuracy than basic CNN


class PreActBlock(nn.Module):
    '''Pre-activation version of the BasicBlock.'''
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(PreActBlock, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)

        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False)
            )

    def forward(self, x):
        out = F.relu(self.bn1(x))
        shortcut = self.shortcut(out) if hasattr(self, 'shortcut') else x
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        out += shortcut
        return out


class Net(nn.Module):
    '''
    PreActResNet18 architecture for CIFAR-10
    This architecture is significantly more robust and accurate than the basic CNN.
    '''
    model_file = "models/default_model.pth"

    def __init__(self, block=PreActBlock, num_blocks=[2, 2, 2, 2], num_classes=10):
        super(Net, self).__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.bn = nn.BatchNorm2d(512 * block.expansion)
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.relu(self.bn(out))
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

    def save(self, model_file):
        '''Helper function, use it to save the model weights after training.'''
        torch.save(self.state_dict(), model_file)

    def load(self, model_file):
        self.load_state_dict(torch.load(model_file, map_location=torch.device(device)))

    def load_for_testing(self, project_dir='./'):
        '''
        This function will be called automatically before testing your
        project, and will load the model weights from the file
        specified in Net.model_file.
        '''
        self.load(os.path.join(project_dir, Net.model_file))


def trades_loss(model, x_natural, y, optimizer, step_size=0.003, epsilon=0.031, perturb_steps=10, beta=6.0):
    '''
    TRADES training (TRadeoff-inspired Adversarial DEfense via Surrogate-loss minimization)
    Reference: https://arxiv.org/abs/1901.08573
    Official implementation: https://github.com/yaodongyu/TRADES

    Args:
        model: Neural network model
        x_natural: Clean input images
        y: True labels
        optimizer: Optimizer
        step_size: Step size for PGD attack (alpha)
        epsilon: Maximum perturbation bound
        perturb_steps: Number of PGD iterations
        beta: Trade-off parameter between natural and robust accuracy
    '''
    # Define KL-divergence loss
    criterion_kl = nn.KLDivLoss(reduction='sum')
    model.eval()
    batch_size = len(x_natural)

    # Generate adversarial examples
    x_adv = x_natural.detach() + 0.001 * torch.randn(x_natural.shape).to(device).detach()

    for _ in range(perturb_steps):
        x_adv.requires_grad_()
        with torch.enable_grad():
            loss_kl = criterion_kl(F.log_softmax(model(x_adv), dim=1),
                                   F.softmax(model(x_natural), dim=1))
        grad = torch.autograd.grad(loss_kl, [x_adv])[0]
        x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
        x_adv = torch.min(torch.max(x_adv, x_natural - epsilon), x_natural + epsilon)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)

    model.train()

    x_adv = x_adv.detach()
    optimizer.zero_grad()

    # Calculate robust loss
    logits_natural = model(x_natural)
    logits_adv = model(x_adv)

    loss_natural = F.cross_entropy(logits_natural, y)
    loss_robust = (1.0 / batch_size) * criterion_kl(F.log_softmax(logits_adv, dim=1),
                                                      F.softmax(logits_natural, dim=1))
    loss = loss_natural + beta * loss_robust

    return loss


def train_model_trades(net, train_loader, pth_filename, num_epochs=76, lr=0.1, beta=6.0):
    '''
    Train model using TRADES with learning rate schedule
    This provides much better robustness than standard training
    '''
    print("Starting TRADES adversarial training")
    print(f"Training for {num_epochs} epochs with beta={beta}")

    optimizer = optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=2e-4)

    for epoch in range(num_epochs):
        # Learning rate schedule
        if epoch >= 0.5 * num_epochs:
            lr = 0.01
        if epoch >= 0.75 * num_epochs:
            lr = 0.001
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        net.train()
        running_loss = 0.0

        for i, data in enumerate(train_loader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)

            # TRADES loss computation
            loss = trades_loss(net, inputs, labels, optimizer, 
                             step_size=0.007, epsilon=8/255, perturb_steps=10, beta=beta)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if i % 100 == 99:
                print(f'[Epoch {epoch + 1}, Batch {i + 1}] loss: {running_loss / 100:.3f}')
                running_loss = 0.0

        # Save checkpoint
        if (epoch + 1) % 10 == 0 or epoch == num_epochs - 1:
            net.save(pth_filename)
            print(f'Model saved to {pth_filename}')

    print('Finished Training')


def train_model(net, train_loader, pth_filename, num_epochs):
    '''Basic training function (kept for compatibility)'''
    train_model_trades(net, train_loader, pth_filename, num_epochs)


def test_natural(net, test_loader):
    '''Basic testing function.'''
    correct = 0
    total = 0
    net.eval()

    with torch.no_grad():
        for i, data in enumerate(test_loader, 0):
            images, labels = data[0].to(device), data[1].to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100 * correct / total


def get_train_loader(dataset, valid_size=1024, batch_size=128):
    '''Split dataset into [train:valid] and return a DataLoader for the training part.'''
    indices = list(range(len(dataset)))
    train_sampler = torch.utils.data.SubsetRandomSampler(indices[valid_size:])
    train = torch.utils.data.DataLoader(dataset, sampler=train_sampler, batch_size=batch_size)
    return train


def get_validation_loader(dataset, valid_size=1024, batch_size=32):
    '''Split dataset into [train:valid] and return a DataLoader for the validation part.'''
    indices = list(range(len(dataset)))
    valid_sampler = torch.utils.data.SubsetRandomSampler(indices[:valid_size])
    valid = torch.utils.data.DataLoader(dataset, sampler=valid_sampler, batch_size=batch_size)
    return valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-file", default=Net.model_file,
                        help="Name of the file used to load or to store the model weights.")
    parser.add_argument('-f', '--force-train', action="store_true",
                        help="Force training even if model file already exists")
    parser.add_argument('-e', '--num-epochs', type=int, default=76,
                        help="Set the number of epochs during training")
    parser.add_argument('--beta', type=float, default=6.0,
                        help="Beta parameter for TRADES (trade-off between accuracy and robustness)")
    args = parser.parse_args()

    net = Net()
    net.to(device)

    #Model training
    if not os.path.exists(args.model_file) or args.force_train:
        print("Training model with TRADES")
        print(args.model_file)

        # Data augmentation for better robustness
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])

        cifar = torchvision.datasets.CIFAR10('./data/', download=True, transform=train_transform)
        train_loader = get_train_loader(cifar, valid_size, batch_size=batch_size)
        train_model_trades(net, train_loader, args.model_file, args.num_epochs, beta=args.beta)
        print(f"Model saved to '{args.model_file}'.")

    # Model testing
    print(f"Testing with model from '{args.model_file}'.")

    cifar = torchvision.datasets.CIFAR10('./data/', download=True, transform=transforms.ToTensor())
    valid_loader = get_validation_loader(cifar, valid_size)
    net.load(args.model_file)

    acc = test_natural(net, valid_loader)
    print(f"Model natural accuracy (valid): {acc:.2f}%")

    if args.model_file != Net.model_file:
        print("Warning: '{0}' is not the default model file, "\
              "it will not be the one used for testing your project. "\
              "If this is your best model, "\
              "you should rename/link '{0}' to '{1}'.".format(args.model_file, Net.model_file))

if __name__ == "__main__":
    main()

