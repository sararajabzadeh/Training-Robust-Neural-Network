# attacks.py
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fgsm_attack(model, images, labels, epsilon, criterion=None):
    """
    Fast Gradient Sign Method (FGSM) attack:
        x_adv = x + epsilon * sign(∂L/∂x)
    Assumes model outputs log-probabilities if using NLLLoss.
    """
    if epsilon == 0:
        return images

    if criterion is None:
        criterion = nn.NLLLoss()

    model.eval()

    images = images.clone().detach().to(device)
    labels = labels.to(device)

    images.requires_grad = True

    outputs = model(images)
    loss = criterion(outputs, labels)

    model.zero_grad()
    loss.backward()

    data_grad = images.grad.detach()
    perturbed_images = images + epsilon * data_grad.sign()
    perturbed_images = torch.clamp(perturbed_images, 0.0, 1.0)

    return perturbed_images.detach()


def pgd_attack(model, images, labels, epsilon, alpha, num_iter, criterion=None, random_start=True):
    """
    Projected Gradient Descent (PGD) attack on l_infinity ball.

    - random_start: start from a random point within the eps-ball
    - epsilon: attack budget
    - alpha: step size
    - num_iter: number of iterations
    """
    if epsilon == 0:
        return images

    if criterion is None:
        criterion = nn.NLLLoss()

    model.eval()

    images = images.clone().detach().to(device)
    labels = labels.to(device)

    if random_start:
        delta = torch.empty_like(images).uniform_(-epsilon, epsilon)
        delta = torch.clamp(images + delta, 0.0, 1.0) - images
    else:
        delta = torch.zeros_like(images)

    delta.requires_grad = True

    for _ in range(num_iter):
        outputs = model(images + delta)
        loss = criterion(outputs, labels)

        model.zero_grad()
        if delta.grad is not None:
            delta.grad.zero_()
        loss.backward()

        # gradient ascent on loss
        grad = delta.grad.detach()
        delta.data = delta.data + alpha * grad.sign()

        # project back to l_inf ball and valid image range
        delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        delta.data = torch.clamp(images + delta.data, 0.0, 1.0) - images

    return (images + delta).detach()
