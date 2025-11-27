import torch
import torch.nn as nn

def fgsm_attack(model, images, labels, epsilon, criterion=nn.NLLLoss()):
    """
    Generates adversarial examples using Fast Gradient Sign Method (FGSM).
    Formula: x_adv = x + epsilon * sign(grad_x(J(theta, x, y)))
    """
    if epsilon == 0:
        return images
    
    images = images.clone().detach()
    images.requires_grad = True
    
    outputs = model(images)
    loss = criterion(outputs, labels)
    
    model.zero_grad()
    loss.backward()
    
    data_grad = images.grad.data
    sign_data_grad = data_grad.sign()
    
    perturbed_images = images + epsilon * sign_data_grad
    # Clamp to ensure valid pixel range [0,1]
    perturbed_images = torch.clamp(perturbed_images, 0, 1)
    
    return perturbed_images

def pgd_attack(model, images, labels, epsilon, alpha, num_iter, criterion=nn.NLLLoss()):
    """
    Generates adversarial examples using Projected Gradient Descent (PGD).
    Iterative version of FGSM with random start and projection.
    """
    if epsilon == 0:
        return images
        
    # Random start (uniform noise within epsilon ball)
    delta = torch.zeros_like(images).uniform_(-epsilon, epsilon)
    delta = torch.clamp(images + delta, 0, 1) - images
    delta.requires_grad = True

    for _ in range(num_iter):
        outputs = model(images + delta)
        loss = criterion(outputs, labels)
        
        model.zero_grad()
        loss.backward()
        
        grad = delta.grad.detach()
        # Gradient ascent step
        delta.data = delta.data + alpha * grad.sign()
        
        # Projection step: clip noise to epsilon ball
        delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        
        # Clipping to valid image range [0, 1]
        delta.data = torch.clamp(images.data + delta.data, 0, 1) - images.data
        
        delta.grad.zero_()

    return (images + delta).detach()