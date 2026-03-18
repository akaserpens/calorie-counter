import re, os

import torch
import torch.nn as nn
import torch.optim as optim
from torchmetrics.regression import MeanAbsoluteError
from tqdm.auto import tqdm


def freeze_model(model, unfreeze_pattern='', verbose=False):
    for _, param in model.named_parameters():
        param.requires_grad = False

    if len(unfreeze_pattern) == 0:
        return

    pattern = re.compile(unfreeze_pattern)

    for name, param in model.named_parameters():
        if pattern.search(name):
            param.requires_grad = True
            if verbose:
                print(f'Разморожен слой: {name}')
        else:
            param.requires_grad = False

def prepare_batch(batch, config):
    inputs = {
        'input_ids': batch['input_ids'].to(config.DEVICE),
        'attention_mask': batch['attention_mask'].to(config.DEVICE),
        'image': batch['image'].to(config.DEVICE)
    }

    targets = batch['target'].to(config.DEVICE)

    return inputs, targets

def train_step(model, inputs, targets, criterion, optimizer):
    # Forward
    optimizer.zero_grad()
    logits = model(**inputs)
    loss = criterion(logits, targets)
    
    # Backward
    loss.backward()
    optimizer.step()

    return loss.item()

def val_step(model, inputs, targets, criterion, mae_metric):
    logits = model(**inputs)
    loss = criterion(logits, targets)

    mae_metric(logits, targets)

    return loss.item()
            

def train(model, train_loader, val_loader, config, optimizer_params = None, model_name='model'):
    if optimizer_params is None:
        optimizer = optim.Adam(model.parameters())
    else:
        optimizer = optim.Adam(optimizer_params)
        
    criterion = nn.MSELoss()

    train_loss_by_epoch = []
    val_loss_by_epoch = []
    val_mae_by_epoch = []

    best_mae = 1000000

    for epoch in range(config.EPOCHS):
        model.train()
        total_loss = 0.0

        mae_metric = MeanAbsoluteError()
        mae_metric.to(config.DEVICE)
        
        for batch in tqdm(train_loader, desc=f'Epoch {epoch+1} train', leave=False):
            inputs, targets = prepare_batch(batch, config)
            loss = train_step(model, inputs, targets, criterion, optimizer)
            total_loss += loss

        epoch_loss = total_loss / len(train_loader)
        train_loss_by_epoch.append(epoch_loss)

        model.eval()
        total_vloss = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f'Epoch {epoch+1} val', leave=False):
                inputs, targets = prepare_batch(batch, config)
                vloss = val_step(model, inputs, targets, criterion, mae_metric)
                total_vloss += vloss
        epoch_vloss = total_vloss / len(val_loader)
        val_loss_by_epoch.append(epoch_vloss)

        epoch_mae = mae_metric.compute().cpu().numpy()
        val_mae_by_epoch.append(epoch_mae)

        if epoch_mae < best_mae:
            best_mae = epoch_mae
            torch.save(model.state_dict(), os.path.join(config.OUTPUT_DIR, f'{model_name}_{epoch+1}.pt'))

        print(f"Epoch {epoch+1}: train loss: {epoch_loss:.4f}, val loss: {epoch_vloss:.4f}, MAE: {epoch_mae:.4f}")

    return train_loss_by_epoch, val_loss_by_epoch, val_mae_by_epoch


