#!/usr/bin/env python3

import os, os.path, sys
import argparse
import importlib
import importlib.abc
import torch, torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F

torch.seed()

use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")

def load_project(project_dir):
    module_filename = os.path.join(project_dir, 'model.py')
    if os.path.exists(project_dir) and os.path.isdir(project_dir) and os.path.isfile(module_filename):
        print("Found valid project in '{}'.".format(project_dir))
    else:
        print("Fatal: '{}' is not a valid project directory.".format(project_dir))
        raise FileNotFoundError

    sys.path = [project_dir] + sys.path
    spec = importlib.util.spec_from_file_location("model", module_filename)
    project_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(project_module)

    return project_module

def test_natural(net, test_loader, num_samples):
    correct = 0
    total = 0
    # Ensure net is in eval mode
    net.eval()

    with torch.no_grad():
        for i, data in enumerate(test_loader, 0):
            images, labels = data[0].to(device), data[1].to(device)
            total_batch = 0
            correct_batch = 0

            for _ in range(num_samples):
                outputs = net(images)
                _, predicted = torch.max(outputs.data, 1)
                total_batch = labels.size(0)
                correct_batch += (predicted == labels).sum().item()

            # Average over samples if needed, but standard eval just sums
            total += total_batch
            correct += correct_batch

    return 100 * correct / total

def pgd_attack(model, images, labels, epsilon, alpha, num_iter):
    '''
    Internal PGD attack implementation for testing.
    Since the TRADES model.py doesn't export an attacks module,
    we implement the standard PGD attack here for evaluation.
    '''
    if epsilon == 0:
        return images

    images = images.to(device)
    labels = labels.to(device)
    criterion = nn.CrossEntropyLoss()

    delta = torch.zeros_like(images).uniform_(-epsilon, epsilon)
    delta = torch.clamp(images + delta, 0, 1) - images
    delta.requires_grad = True

    for _ in range(num_iter):
        outputs = model(images + delta)
        loss = criterion(outputs, labels)

        loss.backward()
        grad = delta.grad.detach()

        delta.data = delta.data + alpha * grad.sign()
        delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        delta.data = torch.clamp(images.data + delta.data, 0, 1) - images.data
        delta.grad.zero_()

    return (images + delta).detach()

def test_adversarial(net, test_loader, epsilon, num_iter, num_samples=1):
    '''
    Evaluates the model on PGD adversarial examples.
    '''
    print(f"Running PGD Attack evaluation (eps={epsilon}, iter={num_iter})...")
    correct = 0
    total = 0

    # Ensure net is in eval mode for testing
    net.eval()

    for i, data in enumerate(test_loader, 0):
        images, labels = data[0].to(device), data[1].to(device)

        # Generate adversarial examples using our local PGD implementation
        # Standard evaluation parameters: step size alpha = epsilon/4 or 2.5*epsilon/num_iter
        alpha = 2.5 * epsilon / num_iter

        adv_images = pgd_attack(
            net, images, labels,
            epsilon=epsilon,
            alpha=alpha,
            num_iter=num_iter
        )

        # Evaluate on adversarial examples
        outputs = net(adv_images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    return 100 * correct / total

def get_validation_loader(dataset, valid_size=1024, batch_size=32):
    '''Split dataset into [train:valid] and return a DataLoader for the validation part.'''
    indices = list(range(len(dataset)))
    valid_sampler = torch.utils.data.SubsetRandomSampler(indices[:valid_size])
    valid = torch.utils.data.DataLoader(dataset, sampler=valid_sampler, batch_size=batch_size)
    return valid

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project_dir", metavar="project-dir", nargs="?", default=os.getcwd(),
                        help="Path to the project directory to test.")
    parser.add_argument("-b", "--batch-size", type=int, default=256,
                        help="Set batch size.")
    parser.add_argument("-s", "--num-samples", type=int, default=1,
                        help="Num samples for testing (required to test randomized networks).")

    # New arguments for adversarial evaluation
    parser.add_argument("--epsilon", type=float, default=0.031, # 8/255 approx 0.031
                        help="Epsilon for attack evaluation (default: 8/255).")
    parser.add_argument("--num-iter", type=int, default=20,
                        help="Number of iterations for PGD evaluation.")

    args = parser.parse_args()

    # Load the project module
    project_module = load_project(args.project_dir)

    # Initialize model
    net = project_module.Net()
    net.to(device)

    # Load weights
    print(f"Loading model weights from {project_module.Net.model_file}...")
    net.load_for_testing(project_dir=args.project_dir)

    transform = transforms.Compose([transforms.ToTensor()])
    cifar = torchvision.datasets.CIFAR10('./data/', download=True, transform=transform)
    valid_loader = get_validation_loader(cifar, batch_size=args.batch_size)

    # Test Natural Accuracy
    print("-" * 50)
    print("Starting Natural Accuracy Test...")
    acc_nat = test_natural(net, valid_loader, num_samples = args.num_samples)
    print("Model natural accuracy (valid): {:.2f}%".format(acc_nat))

    # Test Adversarial Accuracy
    print("-" * 50)
    print("Starting Adversarial Robustness Test...")
    acc_adv = test_adversarial(
        net,
        valid_loader,
        epsilon=args.epsilon,
        num_iter=args.num_iter,
        num_samples=args.num_samples
    )
    print("Model robust accuracy (PGD): {:.2f}%".format(acc_adv))
    print("-" * 50)

if __name__ == "__main__":
    main()