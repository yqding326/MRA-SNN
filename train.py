# -*- coding: UTF-8 -*-
import torch
from torch import nn
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import torchvision
import torch.nn.functional as F
import numpy as np
from networks import *
from make_dataset import *


def get_parameter_number(net):
    total_num = sum(p.numel() for p in net.parameters())
    trainable_num = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return total_num, trainable_num

device = 'cuda'
epochs = 100
batch_size = 64
checkpoint = 'trained_models/latest.pth'
out_dir = './trained_models'
MFPT_dataset = MFPT15C(transform=transforms.Compose([ToTensor()]))
train_dataset, test_dataset = split_to_train_test_set(0.7, MFPT_dataset, 15, random_split=True)

net = MRASNN().to(device)
print(net)

total = sum([param.nelement() for param in net.parameters()])
print("Number of parameter: %.2fM" % (total / 1e6))
total_param, trainable_papram = get_parameter_number(net)
print(f'total_param:{total_param}, trainable param:{trainable_papram}')

optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 30, 0.1)

train_dataloader = DataLoader(dataset=train_dataset,
                                batch_size=batch_size,
                                shuffle=True,
                                num_workers=4,
                                drop_last=False)
test_dataloader = DataLoader(dataset=test_dataset,
                                batch_size=batch_size,
                                shuffle=False,
                                num_workers=4,
                                drop_last=False)

start_epoch = 1
max_test_acc = 0
train_accs = []
test_accs = []
for epoch in range(start_epoch, epochs+1):

    net.train()
    train_loss = 0
    train_acc = 0
    train_samples = 0
    
    # train
    for (index, i) in enumerate(train_dataloader):
        ori_data = i['data'].float().to(device)
        label = i['label'].to(device)
        bs = ori_data.shape[0]
        data = torch.zeros((TimeStep * bs, ori_data.shape[-1]), device=ori_data.device)
        for t in range(TimeStep):
            data[t * bs:(t + 1) * bs, :] = ori_data
        out_fr = net(data)
        loss = F.cross_entropy(out_fr,label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_samples += label.numel()
        train_loss += loss.item() * label.numel()
        train_acc += (out_fr.argmax(1) == label).float().sum().item()

    train_loss /= train_samples
    train_acc /= train_samples
    train_accs.append(train_acc)

    #test
    net.eval()
    test_accnum = 0
    test_loss = 0
    test_samples = 0
    with torch.no_grad():
        for (index, i) in enumerate(test_dataloader):
            ori_data = i['data'].float().to(device)
            label = i['label'].to(device)

            bs = ori_data.shape[0]
            data = torch.zeros((TimeStep * bs, ori_data.shape[-1]), device=ori_data.device)
            for t in range(TimeStep):
                data[t * bs:(t + 1) * bs, :] = ori_data
            out_fr = net(data)
            loss = F.cross_entropy(out_fr, label)
            test_samples += label.numel()
            test_loss += loss.item() * label.numel()
            test_accnum += (out_fr.argmax(1) == label).float().sum().item()

    test_loss /= test_samples
    test_acc = test_accnum / test_samples

    test_accs.append(test_acc)
    lr_scheduler.step()

    if test_acc > max_test_acc:
        max_test_acc = test_acc
        state = {'model': net.state_dict(), 'epoch': epoch}
        torch.save(state, checkpoint)
    print('[{}]train_loss={},train_acc={},test_loss={},test_acc={},max_test_acc={},{}/{},lr={}'
          .format(epoch,"%.6f" % train_loss,"%.6f" % train_acc,"%.6f" % test_loss,"%.6f" % test_acc,"%.6f" % max_test_acc,int(test_accnum),test_samples, optimizer.state_dict()['param_groups'][0]['lr']))
print("test:",test_accs)