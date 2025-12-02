#!/usr/bin/env python3
import os
import argparse
import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data
import torchvision.transforms as transforms

import attacks  # our attack file

use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")

valid_size = 1024
batch_size = 128  # bigger batch is fine on CIFAR10


class Net(nn.Module):
    """
    Stronger VGG-ish CNN with BatchNorm + Dropout.
    """
    model_file = "models/default_model.pth"

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            # 32x32
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8

            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 4x4
        )

        self.classifier = nn.Sequential(
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return F.log_softmax(x, dim=1)

    def save(self, model_file):
        torch.save(self.state_dict(), model_file)

    def load(self, model_file):
        self.load_state_dict(torch.load(model_file, map_location=device))

    def load_for_testing(self, project_dir="./"):
        self.load(os.path.join(project_dir, Net.model_file))


def train_model(
    net,
    train_loader,
    pth_filename,
    num_epochs,
    adversarial=False,
    attack_params=None,
    mix_clean_adv=True,
    adv_start_epoch=10,
):
    """
    Training with optional adversarial phase.
    - Epoch < adv_start_epoch  -> PURE CLEAN TRAINING
    - Epoch >= adv_start_epoch -> ADV TRAINING (FGSM/PGD)
    """

    print("Starting training on device:", device)
    if adversarial:
        print(
            f"[Adversarial training] method={attack_params['method']}, "
            f"eps={attack_params['epsilon']}, alpha={attack_params['alpha']}, "
            f"iters={attack_params['num_iter']}, start_epoch={adv_start_epoch}"
        )

    criterion = nn.NLLLoss()
    optimizer = optim.SGD(
        net.parameters(),
        lr=0.1,
        momentum=0.9,
        weight_decay=5e-4,
    )
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[30, 45], gamma=0.1
    )

    net.to(device)

    for epoch in range(num_epochs):
        net.train()
        running_loss = 0.0

        use_adv = adversarial and (epoch + 1) >= adv_start_epoch

        for i, data in enumerate(train_loader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)

            if use_adv:
                # generate adversarial examples
                net.eval()
                if attack_params["method"] == "pgd":
                    adv_inputs = attacks.pgd_attack(
                        net,
                        inputs,
                        labels,
                        epsilon=attack_params["epsilon"],
                        alpha=attack_params["alpha"],
                        num_iter=attack_params["num_iter"],
                        criterion=criterion,
                    )
                elif attack_params["method"] == "fgsm":
                    adv_inputs = attacks.fgsm_attack(
                        net,
                        inputs,
                        labels,
                        epsilon=attack_params["epsilon"],
                        criterion=criterion,
                    )
                else:
                    raise ValueError(
                        "Unknown attack method: {}".format(attack_params["method"])
                    )

                net.train()

                if mix_clean_adv:
                    # concat clean + adv
                    inputs_train = torch.cat([inputs, adv_inputs], dim=0)
                    labels_train = torch.cat([labels, labels], dim=0)
                else:
                    inputs_train = adv_inputs
                    labels_train = labels
            else:
                # warm-up: only clean images
                inputs_train = inputs
                labels_train = labels

            optimizer.zero_grad()
            outputs = net(inputs_train)
            loss = criterion(outputs, labels_train)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if (i + 1) % 200 == 0:
                print(
                    f"[Epoch {epoch+1:03d}, iter {i+1:04d}] "
                    f"loss: {running_loss / 200:.4f}, lr: {scheduler.get_last_lr()[0]:.5f}, "
                    f"adv: {use_adv}"
                )
                running_loss = 0.0

        scheduler.step()

    os.makedirs(os.path.dirname(pth_filename), exist_ok=True)
    net.save(pth_filename)
    print("Model saved in {}".format(pth_filename))


def test_natural(net, test_loader):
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
    return 100.0 * correct / total


def get_train_loader(dataset, valid_size=1024, batch_size=128):
    indices = list(range(len(dataset)))
    train_sampler = torch.utils.data.SubsetRandomSampler(indices[valid_size:])
    train = torch.utils.data.DataLoader(
        dataset, sampler=train_sampler, batch_size=batch_size, shuffle=False
    )
    return train


def get_validation_loader(dataset, valid_size=1024, batch_size=128):
    indices = list(range(len(dataset)))
    valid_sampler = torch.utils.data.SubsetRandomSampler(indices[:valid_size])
    valid = torch.utils.data.DataLoader(
        dataset, sampler=valid_sampler, batch_size=batch_size, shuffle=False
    )
    return valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-file",
        default=Net.model_file,
        help="File to load/store model weights.",
    )
    parser.add_argument(
        "-f",
        "--force-train",
        action="store_true",
        help="Force training even if model file already exists.",
    )
    parser.add_argument(
        "-e",
        "--num-epochs",
        type=int,
        default=50,
        help="Number of training epochs.",
    )

    # adversarial training options
    parser.add_argument(
        "--adv-train",
        action="store_true",
        help="Enable adversarial training.",
    )
    parser.add_argument(
        "--attack-method",
        type=str,
        default="pgd",
        choices=["fgsm", "pgd"],
        help="Attack method for adversarial training.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.03,
        help="Epsilon (L_inf radius) for adversarial training.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.007,  # ~2/255
        help="Step size alpha for PGD.",
    )
    parser.add_argument(
        "--num-iter",
        type=int,
        default=7,
        help="Number of PGD iterations.",
    )
    parser.add_argument(
        "--adv-start-epoch",
        type=int,
        default=10,
        help="Epoch at which to start adversarial training.",
    )

    args = parser.parse_args()

    net = Net().to(device)

    # ---------- Training ----------
    if not os.path.exists(args.model_file) or args.force_train:
        print("Training model, saving to '{}'".format(args.model_file))

        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
            ]
        )
        cifar_train = torchvision.datasets.CIFAR10(
            "./data/", download=True, train=True, transform=train_transform
        )
        train_loader = get_train_loader(
            cifar_train, valid_size=valid_size, batch_size=batch_size
        )

        attack_params = {
            "method": args.attack_method,
            "epsilon": args.epsilon,
            "alpha": args.alpha,
            "num_iter": args.num_iter,
        }

        train_model(
            net,
            train_loader,
            args.model_file,
            args.num_epochs,
            adversarial=args.adv_train,
            attack_params=attack_params,
            mix_clean_adv=True,
            adv_start_epoch=args.adv_start_epoch,
        )
        print("Model saved to '{}'.".format(args.model_file))

    # ---------- Testing (natural) ----------
    print("Testing with model from '{}'.".format(args.model_file))

    test_transform = transforms.Compose([transforms.ToTensor()])
    cifar_valid = torchvision.datasets.CIFAR10(
        "./data/", download=True, train=True, transform=test_transform
    )
    valid_loader = get_validation_loader(
        cifar_valid, valid_size=valid_size, batch_size=batch_size
    )

    net.load(args.model_file)
    net.to(device)

    acc = test_natural(net, valid_loader)
    print("Model natural accuracy (valid): {:.2f}%".format(acc))

    if args.model_file != Net.model_file:
        print(
            "Warning: '{0}' is not the default model file, "
            "it will not be the one used for testing your project. "
            "If this is your best model, "
            "rename/link '{0}' to '{1}'.".format(args.model_file, Net.model_file)
        )


if __name__ == "__main__":
    main()
