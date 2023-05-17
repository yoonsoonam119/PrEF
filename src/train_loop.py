import torch
import torch.nn as nn
import numpy as np
from datetime import datetime
import copy

class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, patience=7, verbose=False, delta=0, path='checkpoint.pt', trace_func=print):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 7
            verbose (bool): If True, prints a message for each validation loss improvement.
                            Default: False
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                            Default: 0
            path (str): Path for the checkpoint to be saved to.
                            Default: 'checkpoint.pt'
            trace_func (function): trace print function.
                            Default: print
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func
        self.model_temp = None

    def __call__(self, val_loss, model):

        #if val_loss > 0:
        score = -val_loss
        #else:
        #    score = val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            if self.model_temp is None:
                self.model_temp = model
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}. Loss: {val_loss}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0
            self.model_temp = copy.deepcopy(model)

    def save_checkpoint(self, val_loss, model):
        '''Saves model when validation loss decrease.'''
        if self.verbose:
            self.trace_func(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        #torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

class Stat():
    def __init__(self, name, epoch=None, criterion=nn.NLLLoss()):
        self.name = name
        self.acc = 0.0
        self.loss = 0.0
        self.cnt = 0
        self.epoch = epoch
        self.criterion = criterion

    def add(self, logit, loss, y):
        if isinstance(self.criterion, nn.NLLLoss):
            self.acc += (torch.topk(logit, 1)[1].flatten() == y.flatten()).sum().item()
            self.cnt += y.size()[0]
            self.loss += loss.item() * y.size()[0]
        elif isinstance(self.criterion, nn.MSELoss):
            self.acc += (torch.topk(logit, 1)[1].flatten() == torch.topk(y,1)[1].flatten()).sum().item()
            self.cnt += y.size()[0]
            self.loss += loss.item() * y.size()[0]
        else:
            corrects = (y.flatten()*logit.flatten() > 0).int()
            self.acc += torch.sum(corrects).detach().item()
            self.cnt += y.size()[0]
            self.loss += loss.item() * y.size()[0]

    def get(self):
        return self.loss / self.cnt, self.acc * 100 / self.cnt

    def print_(self, epoch=None):
        now = datetime.now()
        now = now.strftime("%H:%M:%S")
        loss, acc = self.get()
        if epoch is not None:
            print("{} || {} epoch: {} Loss: {}, Accuracy: {}%".format(now, self.name, epoch, loss, acc), flush=True)
        elif self.epoch is not None:
            print("{} || {} epoch: {} Loss: {}, Accuracy: {}%".format(now, self.name, self.epoch, loss, acc), flush=True)
        else:
            print("{} || {} Loss: {}, Accuracy: {}%".format(now, self.name, loss, acc), flush=True)


def train(model, train_loader, optimizer, criterion, m, train_stat):
    device = next(model.parameters()).device

    model.train()
    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)
        logit = m(model(x))
        loss = criterion(logit, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_stat.add(logit, loss, y)
    return train_stat.get()

def test(model, test_loader, criterion, m, test_stat):
    device = next(model.parameters()).device

    model.eval()

    for x, y in test_loader:
        x = x.to(device)
        y = y.to(device)
        logit = m(model(x))
        loss = criterion(logit, y)
        test_stat.add(logit, loss, y)
    model.train()

    return test_stat.get()

def train_loop(model, train_loader, test_loader, optimizer, epochs, criterion = nn.NLLLoss(), m=nn.LogSoftmax(dim=1), thres=0, lr_decay=1,
               return_epochs=False, rescale=None, report=False, grad=False, saver=None, scheduler=None, save_epochs=[], fix_last=False,
               max_epoch=100000):
    report_arr = []
    if scheduler is not None:
        scheduler = scheduler(optimizer)

    print(scheduler)
    if epochs == 0:
        train_stat = Stat('Train', epoch=0, criterion=criterion)
        loss_tr, acc_tr = test(model, train_loader, criterion, m, train_stat)
        train_stat.print_()
        test_stat = Stat('Test', epoch=0, criterion=criterion)
        loss_te, acc_te = test(model, test_loader, criterion, m, test_stat)
        test_stat.print_()
        if saver is not None and 0 in save_epochs:
            train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': acc_tr, 'te_acc': acc_te, 'tr_loss': loss_tr,
                          'te_loss': loss_te}
            device = next(model.parameters()).device
            model = model.to('cpu')
            saver.save(model, device, train_info, the_base=False, name='init')
            print(f'init saved!')
        return acc_tr, acc_te, loss_tr, loss_te

    elif epochs < 0:
        cur_epoch = 0
        acc_tr = 0
        acc_te = 0
        loss_te = 1000000000
        loss_tr = 1000000000
        while threshold(thres, acc_tr, loss_tr) and cur_epoch < max_epoch:
            if saver is not None and cur_epoch in save_epochs:
                train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': acc_tr, 'te_acc': acc_te, 'tr_loss': loss_tr,
                              'te_loss': loss_te}
                device = next(model.parameters()).device
                model = model.to('cpu')
                saver.save(model, device, train_info, the_base=False, name=f'epoch_{cur_epoch}')
                print(f'{cur_epoch} saved!')
                model = model.to(device)
            cur_epoch +=1

            train_stat = Stat('Train', epoch=cur_epoch, criterion=criterion)
            grad_stat = GradStat('Grad', epoch=cur_epoch) if grad else None
            loss_tr, acc_tr = train(model, train_loader, optimizer, criterion, m, train_stat, grad_stat, rescale, fix_last)
            train_stat.print_()

            test_stat = Stat('Test', epoch=cur_epoch, criterion=criterion)
            loss_te, acc_te = test(model, test_loader, criterion, m, test_stat)
            test_stat.print_()

            optimizer.param_groups[0]['lr'] *= lr_decay
            report_arr.append([acc_tr, acc_te, loss_tr, loss_te])
            if scheduler is not None:
                scheduler.step()

        for _ in range(-epochs):
            if saver is not None and cur_epoch in save_epochs:
                train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': acc_tr, 'te_acc': acc_te, 'tr_loss': loss_tr,
                              'te_loss': loss_te}
                device = next(model.parameters()).device
                model = model.to('cpu')
                saver.save(model, device, train_info, the_base=False, name=f'epoch_{cur_epoch}')
                print(f'{cur_epoch} saved!')
                model = model.to(device)
            cur_epoch +=1

            train_stat = Stat('Train', epoch=cur_epoch, criterion=criterion)
            grad_stat = GradStat('Grad', epoch=cur_epoch) if grad else None
            loss_tr, acc_tr = train(model, train_loader, optimizer, criterion, m, train_stat, grad_stat, rescale, fix_last)
            train_stat.print_()

            test_stat = Stat('Test', epoch=cur_epoch, criterion=criterion)
            loss_te, acc_te = test(model, test_loader, criterion, m, test_stat)
            test_stat.print_()

            optimizer.param_groups[0]['lr'] *= lr_decay
            report_arr.append([acc_tr, acc_te, loss_tr, loss_te])
            if scheduler is not None:
                scheduler.step()
        if return_epochs:
            return acc_tr, acc_te, loss_tr, loss_te, cur_epoch
        elif report:
            return report_arr

        return acc_tr, acc_te, loss_tr, loss_te

    else:
        acc_tr = 0
        acc_te = 0
        loss_te = 1000000000
        loss_tr = 1000000000
        for cur_epoch in range(epochs):
            if saver is not None and cur_epoch in save_epochs:
                train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': acc_tr, 'te_acc': acc_te, 'tr_loss': loss_tr,
                              'te_loss': loss_te}
                device = next(model.parameters()).device
                model = model.to('cpu')
                saver.save(model, device, train_info, the_base=False, name=f'epoch_{cur_epoch}')
                print(f'{cur_epoch} saved!')
                model = model.to(device)
            train_stat = Stat('Train', epoch=cur_epoch, criterion=criterion)
            grad_stat = GradStat('Grad', epoch=cur_epoch) if grad else None
            loss_tr, acc_tr = train(model, train_loader, optimizer, criterion, m, train_stat, grad_stat, rescale, fix_last=fix_last)
            train_stat.print_()
            if grad_stat is not None:
                grad_stat.print_()

            test_stat = Stat('Test', epoch=cur_epoch, criterion=criterion)
            loss_te, acc_te = test(model, test_loader, criterion, m, test_stat)
            test_stat.print_()

            optimizer.param_groups[0]['lr'] *= lr_decay
            if grad_stat is not None:
                report_arr.append([acc_tr, acc_te, loss_tr, loss_te, *grad_stat.get()])
            else:
                report_arr.append([acc_tr, acc_te, loss_tr, loss_te])
            if scheduler is not None:
                scheduler.step()

    if report:
        return report_arr
    else:
        return acc_tr, acc_te, loss_tr, loss_te

def init_batch_norm(model, train_loader, cnt=1):
    acc_tr = 0
    cur_epoch = 0
    model.train()
    device = next(model.parameters()).device
    for _ in range(cnt):
        for x, y in train_loader:
            model(x.to(device))
    model.zero_grad()
    model.eval()
    return

